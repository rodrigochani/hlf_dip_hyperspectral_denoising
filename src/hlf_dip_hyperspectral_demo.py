#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HLF-DIP hyperspectral denoising demo (generalized & robust MAT loader).

This script supports:
  - Noisy cube stored in .mat as (H,W,B) or (B,H,W) or flattened.
  - Noise descriptor stored as a per-band vector (B,) or (1,B) or (B,1):
      * interpreted as SNR in dB (default auto when GT in [0,1] and values look like dB)
      * or as sigma (std) per band
      * or as variance per band

If --noisy-var / --gt-var is not found, it auto-selects the most likely variable.

Output .mat stores:
  - X_denoised : denoised cube in original range (same scaling as noisy input cube)

Dependencies:
  - numpy, scipy, torch
"""

import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.io as sio

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# ---------------------------------------------------------------------
# MAT loading utilities
# ---------------------------------------------------------------------

def _mat_public_keys(d: Dict) -> List[str]:
    return [k for k in d.keys() if not k.startswith("__")]


def _score_candidate(arr: np.ndarray) -> Tuple[int, int]:
    """Higher is better: prefer higher ndim, then larger size."""
    if not hasattr(arr, "ndim"):
        return (-1, -1)
    return (int(arr.ndim), int(arr.size))


def load_mat_variable(
    mat_path: str,
    requested_var: Optional[str] = None,
    *,
    allow_auto: bool = True,
    what: str = "variable",
) -> Tuple[np.ndarray, str, List[str]]:
    """
    Load a variable from a .mat file.
    If requested_var is missing and allow_auto=True, auto-pick the best candidate.

    Returns: (array, used_var_name, available_public_keys)
    """
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"{what} .mat file not found: {mat_path}")

    d = sio.loadmat(mat_path)
    keys = _mat_public_keys(d)

    if requested_var is not None and requested_var in d:
        return np.asarray(d[requested_var]), requested_var, keys

    if requested_var is not None and requested_var not in d:
        msg = (
            f"Variable '{requested_var}' not found in {mat_path}. "
            f"Available keys: {keys}"
        )
        if not allow_auto:
            raise KeyError(msg)
        print(f"[WARN] {msg}")
        print("[WARN] Falling back to auto-detection of the most likely variable...")

    if not allow_auto:
        raise KeyError(
            f"No variable selected for {mat_path}. Available keys: {keys}"
        )

    if len(keys) == 0:
        raise KeyError(f"No public variables found in {mat_path}.")

    # Pick best candidate by (ndim, size)
    best_key = None
    best_score = (-1, -1)
    for k in keys:
        arr = d[k]
        score = _score_candidate(arr)
        if score > best_score:
            best_score = score
            best_key = k

    assert best_key is not None
    print(f"[IO] Auto-selected variable '{best_key}' from {mat_path} (score={best_score}).")
    return np.asarray(d[best_key]), best_key, keys


# ---------------------------------------------------------------------
# Cube shape utilities
# ---------------------------------------------------------------------

def ensure_hwb(cube: np.ndarray, ref_shape: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    """
    Force cube to shape (H, W, B).

    Supports:
      - (H, W, B)
      - (B, H, W)  -> transpose to (H, W, B)
      - (H*W, B) or (B, H*W) -> reshape if ref_shape given; else infer square
    """
    cube = np.asarray(cube)

    # Remove singleton dims sometimes introduced by MATLAB
    cube = np.squeeze(cube)

    if cube.ndim == 3:
        # Heuristic: if first dim is "bands-like" (small) compared to H,W, assume (B,H,W)
        if cube.shape[0] <= 512 and cube.shape[0] < cube.shape[1] and cube.shape[0] < cube.shape[2]:
            cube = np.transpose(cube, (1, 2, 0))
        return cube

    if cube.ndim == 2:
        if ref_shape is not None:
            H, W, B = ref_shape
            if cube.shape == (H * W, B):
                return cube.reshape(H, W, B, order="F")
            if cube.shape == (B, H * W):
                return cube.T.reshape(H, W, B, order="F")

        n0, n1 = cube.shape

        # Infer square patch from n0 (assume (H*W, B))
        r0 = int(round(math.sqrt(n0)))
        if r0 * r0 == n0 and 2 <= n1 <= 4096:
            return cube.reshape(r0, r0, n1, order="F")

        # Infer square patch from n1 (assume (B, H*W))
        r1 = int(round(math.sqrt(n1)))
        if r1 * r1 == n1 and 2 <= n0 <= 4096:
            return cube.T.reshape(r1, r1, n0, order="F")

    raise ValueError(
        f"Cannot convert array with shape {cube.shape} (ndim={cube.ndim}) to (H, W, B)."
    )


def normalize_cube(cube: np.ndarray) -> Tuple[np.ndarray, float, float]:
    c_min = float(np.min(cube))
    c_max = float(np.max(cube))
    if c_max == c_min:
        raise ValueError("Cube has constant value; cannot normalize.")
    cube_norm = (cube - c_min) / (c_max - c_min)
    return cube_norm.astype(np.float32), c_min, c_max


def denormalize_cube(cube_norm: np.ndarray, c_min: float, c_max: float) -> np.ndarray:
    return (cube_norm * (c_max - c_min) + c_min).astype(np.float32)


def psnr(gt: np.ndarray, est: np.ndarray, data_range: float = 1.0) -> float:
    mse = np.mean((gt - est) ** 2, axis=(0, 1))
    mse = np.maximum(mse, 1e-12)
    ps = 10.0 * np.log10((data_range ** 2) / mse)
    return float(np.mean(ps))


# ---------------------------------------------------------------------
# Noise vector -> noisy cube synthesis
# ---------------------------------------------------------------------

def _as_1d_vector(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    x = np.squeeze(x)
    if x.ndim != 1:
        raise ValueError(f"Expected 1D vector after squeeze; got shape {x.shape}")
    return x.astype(np.float32)


def synthesize_noisy_from_gt(
    gt_cube: np.ndarray,
    noise_vec: np.ndarray,
    mode: str = "auto",
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Create a noisy cube from GT using per-band noise descriptor.

    mode:
      - "auto": if GT in ~[0,1] and noise values look like dB (0..100), treat as SNR(dB)
      - "snr_db": noise_vec is SNR in dB per band
      - "sigma":  noise_vec is std dev per band (same units as GT)
      - "variance": noise_vec is variance per band (same units^2 as GT)
    """
    rng = np.random.default_rng(seed)

    H, W, B = gt_cube.shape
    v = _as_1d_vector(noise_vec)
    if v.size != B:
        raise ValueError(f"Noise vector length {v.size} does not match bands B={B}.")

    gt = gt_cube.astype(np.float32)

    if mode == "auto":
        gt_max = float(np.max(gt))
        gt_min = float(np.min(gt))
        looks_like_01 = (gt_min >= -1e-3) and (gt_max <= 1.5)  # loose
        looks_like_db = (float(np.min(v)) >= 0.0) and (float(np.max(v)) <= 100.0)
        if looks_like_01 and looks_like_db:
            mode = "snr_db"
            print("[IO] Interpreting noisy input as per-band SNR in dB (auto).")
        else:
            # fallback heuristic: if values are small relative to signal range -> sigma
            if (gt_max - gt_min) > 0 and float(np.max(v)) <= 0.5 * (gt_max - gt_min):
                mode = "sigma"
                print("[IO] Interpreting noisy input as per-band sigma/std (auto).")
            else:
                # if we cannot guess reliably, default to snr_db if values look like dB
                if looks_like_db:
                    mode = "snr_db"
                    print("[IO] Interpreting noisy input as per-band SNR in dB (auto fallback).")
                else:
                    mode = "sigma"
                    print("[IO] Interpreting noisy input as per-band sigma/std (auto fallback).")

    if mode == "snr_db":
        # noise_var[b] = signal_power[b] / 10^(SNR/10)
        signal_power = np.mean(gt ** 2, axis=(0, 1))  # (B,)
        noise_var = signal_power / (10.0 ** (v / 10.0))
        noise_std = np.sqrt(np.maximum(noise_var, 1e-12)).astype(np.float32)
        noise = rng.normal(0.0, 1.0, size=gt.shape).astype(np.float32) * noise_std.reshape(1, 1, B)
        noisy = gt + noise
        return noisy

    if mode == "variance":
        noise_std = np.sqrt(np.maximum(v, 1e-12)).astype(np.float32)
        noise = rng.normal(0.0, 1.0, size=gt.shape).astype(np.float32) * noise_std.reshape(1, 1, B)
        return gt + noise

    if mode == "sigma":
        noise_std = np.maximum(v, 0.0).astype(np.float32)
        noise = rng.normal(0.0, 1.0, size=gt.shape).astype(np.float32) * noise_std.reshape(1, 1, B)
        return gt + noise

    raise ValueError(f"Unknown noise mode: {mode}")


# ---------------------------------------------------------------------
# DIP network
# ---------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SimpleDIPNet(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()
        base = 32
        self.conv1 = ConvBlock(n_channels, base)
        self.conv2 = ConvBlock(base, base * 2)
        self.conv3 = ConvBlock(base * 2, base * 4)

        self.deconv2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.deconv1 = ConvBlock(base * 2 + base, base)

        self.final = nn.Conv2d(base, n_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(F.avg_pool2d(x1, 2))
        x3 = self.conv3(F.avg_pool2d(x2, 2))

        u2 = F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False)
        u2 = torch.cat([u2, x2], dim=1)
        u2 = self.deconv2(u2)

        u1 = F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False)
        u1 = torch.cat([u1, x1], dim=1)
        u1 = self.deconv1(u1)

        out = torch.sigmoid(self.final(u1))
        return out


class HuberLoss(nn.Module):
    def __init__(self, delta: float = 1e-3):
        super().__init__()
        self.delta = float(delta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        abs_diff = diff.abs()
        mask = abs_diff <= self.delta
        loss = torch.where(
            mask,
            0.5 * diff ** 2,
            self.delta * abs_diff - 0.5 * (self.delta ** 2),
        )
        return loss.mean()


def to_torch_image(cube_hwb_01: np.ndarray) -> torch.Tensor:
    if cube_hwb_01.ndim != 3:
        raise ValueError(f"Expected (H,W,B), got {cube_hwb_01.shape}")
    chw = np.transpose(cube_hwb_01, (2, 0, 1))  # (B,H,W)
    t = torch.from_numpy(chw).unsqueeze(0)      # (1,B,H,W)
    return t


def from_torch_image(t: torch.Tensor) -> np.ndarray:
    if t.ndim != 4 or t.size(0) != 1:
        raise ValueError(f"Expected (1,B,H,W), got {tuple(t.shape)}")
    chw = t.squeeze(0).detach().cpu().numpy()
    hwb = np.transpose(chw, (1, 2, 0))
    return hwb


def run_hlf_dip(
    noisy_cube_01: np.ndarray,
    n_iters: int,
    delta: float,
    lr: float,
    device: str,
    input_noise_std: float = 0.1,
    seed: Optional[int] = None,
) -> np.ndarray:
    H, W, B = noisy_cube_01.shape
    print(f"[HLF-DIP] Cube shape: (H,W,B)=({H},{W},{B})")

    if device == "cuda" and torch.cuda.is_available():
        torch_device = torch.device("cuda")
    else:
        torch_device = torch.device("cpu")
    print(f"[HLF-DIP] Using device: {torch_device}")

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    y = to_torch_image(noisy_cube_01.astype(np.float32)).to(torch_device)  # (1,B,H,W)

    net = SimpleDIPNet(n_channels=B).to(torch_device)
    criterion = HuberLoss(delta=delta)
    optimizer = optim.Adam(net.parameters(), lr=lr)

    # DIP input
    z = torch.rand_like(y) * input_noise_std

    net.train()
    for it in range(1, n_iters + 1):
        optimizer.zero_grad()
        z_it = z + 0.01 * torch.randn_like(z)  # jitter
        out = net(z_it)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        if it == 1 or it % 100 == 0 or it == n_iters:
            print(f"[HLF-DIP] Iter {it:4d}/{n_iters} | loss={loss.item():.6f}")

    net.eval()
    with torch.no_grad():
        out = net(z)

    den = from_torch_image(out)  # (H,W,B) in [0,1]
    return den.astype(np.float32)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="HLF-DIP hyperspectral denoising (robust MAT I/O).")

    p.add_argument("--noisy-mat", type=str, required=True,
                   help="Path to .mat containing either a noisy cube OR a per-band noise vector.")
    p.add_argument("--noisy-var", type=str, default=None,
                   help="Variable name for noisy input in noisy-mat. If missing or not found, auto-select.")
    p.add_argument("--gt-mat", type=str, default=None,
                   help="Optional GT .mat (for metrics and for synthesizing noisy cube if noisy input is a vector).")
    p.add_argument("--gt-var", type=str, default=None,
                   help="Variable name for GT in gt-mat. If missing or not found, auto-select.")

    p.add_argument("--noise-mode", type=str, default="auto",
                   choices=["auto", "snr_db", "sigma", "variance"],
                   help="If noisy input is a vector: how to interpret it. Default: auto.")

    p.add_argument("--seed", type=int, default=None,
                   help="Random seed (affects synthesized noise if noisy input is vector, and DIP init).")

    p.add_argument("--output-mat", type=str, default="denoised.mat",
                   help="Output .mat file.")
    p.add_argument("--output-var", type=str, default="X_denoised",
                   help="Variable name to store in output .mat (default: X_denoised).")

    p.add_argument("--n-iters", type=int, default=1500)
    p.add_argument("--delta", type=float, default=1e-3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    return p.parse_args()


def main():
    args = parse_args()

    # ----------------------------
    # Load GT (optional, but recommended)
    # ----------------------------
    gt_cube = None
    gt_shape = None
    if args.gt_mat is not None:
        gt_raw, gt_used, gt_keys = load_mat_variable(
            args.gt_mat, args.gt_var, allow_auto=True, what="GT"
        )
        gt_cube = ensure_hwb(gt_raw)
        gt_shape = gt_cube.shape
        print(f"[IO] GT loaded: file={args.gt_mat} var={gt_used} shape(H,W,B)={gt_cube.shape}")

    # ----------------------------
    # Load noisy input (cube OR vector)
    # ----------------------------
    noisy_raw, noisy_used, noisy_keys = load_mat_variable(
        args.noisy_mat, args.noisy_var, allow_auto=True, what="noisy"
    )

    noisy_raw = np.asarray(noisy_raw)
    noisy_raw = np.squeeze(noisy_raw)

    if noisy_raw.ndim == 3 or noisy_raw.ndim == 2:
        # Try interpreting as a cube first
        try:
            noisy_cube = ensure_hwb(noisy_raw, ref_shape=gt_shape)
            print(f"[IO] Noisy cube loaded: file={args.noisy_mat} var={noisy_used} shape(H,W,B)={noisy_cube.shape}")
        except Exception as e_cube:
            # If it's 2D but not reshappable, we may still be in "vector" mode
            if gt_cube is None:
                raise ValueError(
                    f"Noisy input in {args.noisy_mat}:{noisy_used} is not a valid cube and GT is not provided. "
                    f"Original error: {e_cube}"
                )
            # Fall through to vector mode check below
            noisy_cube = None
    else:
        noisy_cube = None

    # If not cube, interpret as per-band vector and synthesize noisy cube from GT
    if noisy_cube is None:
        if gt_cube is None:
            raise ValueError(
                f"Noisy input in {args.noisy_mat}:{noisy_used} is not a cube (ndim={noisy_raw.ndim}). "
                f"Provide --gt-mat to synthesize noisy cube from a per-band vector."
            )
        vec = _as_1d_vector(noisy_raw)
        if vec.size != gt_cube.shape[2]:
            raise ValueError(
                f"Noisy input looks like a vector, but length {vec.size} != bands {gt_cube.shape[2]}."
            )
        print(f"[IO] Noisy input is a per-band vector: file={args.noisy_mat} var={noisy_used} length={vec.size}")
        noisy_cube = synthesize_noisy_from_gt(
            gt_cube, vec, mode=args.noise_mode, seed=args.seed
        )
        print(f"[IO] Synthesized noisy cube from GT: shape(H,W,B)={noisy_cube.shape}")

    # ----------------------------
    # Normalize noisy cube to [0,1] for DIP
    # ----------------------------
    noisy_norm, cmin, cmax = normalize_cube(noisy_cube)
    print(f"[IO] Noisy cube range: [{cmin:.4f}, {cmax:.4f}] (normalized to [0,1])")

    # ----------------------------
    # Run HLF-DIP
    # ----------------------------
    denoised_norm = run_hlf_dip(
        noisy_norm,
        n_iters=args.n_iters,
        delta=args.delta,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
    )

    denoised = denormalize_cube(denoised_norm, cmin, cmax)

    # ----------------------------
    # Metrics if GT is available
    # ----------------------------
    if gt_cube is not None:
        if gt_cube.shape == denoised.shape:
            # Compare in the original units, with the ground truth's dynamic range as peak value.
            data_range = float(np.max(gt_cube) - np.min(gt_cube))
            psnr_noisy = psnr(gt_cube, noisy_cube, data_range=data_range)
            mpsnr = psnr(gt_cube, denoised, data_range=data_range)
            print(f"[METRICS] Mean PSNR (bands): noisy {psnr_noisy:.2f} dB -> denoised {mpsnr:.2f} dB")
        else:
            print(f"[WARN] GT shape {gt_cube.shape} != denoised shape {denoised.shape}; skipping PSNR.")

    # ----------------------------
    # Save output
    # ----------------------------
    sio.savemat(args.output_mat, {args.output_var: denoised})
    print(f"[IO] Saved: {args.output_mat} (var='{args.output_var}')")


if __name__ == "__main__":
    main()
