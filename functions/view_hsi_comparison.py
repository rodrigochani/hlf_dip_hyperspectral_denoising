#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
View HSI denoising results: GT vs Noisy vs Denoised.

- Robust MAT variable auto-detection
- Accepts cubes as (H,W,B) or (B,H,W) or flattened
- If noisy MAT is a per-band vector, synthesize noisy cube from GT (set --seed to match)
- Plots: spectral signature, band images, PSNR/RMSE per band, optional false-color RGB, error maps
"""
import argparse, math
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

def _mat_public_keys(d: Dict) -> List[str]:
    return [k for k in d.keys() if not k.startswith("__")]

def _score_candidate(arr: np.ndarray) -> Tuple[int, int]:
    return (int(getattr(arr, "ndim", -1)), int(getattr(arr, "size", -1)))

def load_mat_variable(mat_path: str, requested_var: Optional[str]=None, allow_auto: bool=True):
    d = sio.loadmat(mat_path)
    keys = _mat_public_keys(d)
    if requested_var and requested_var in d:
        return np.asarray(d[requested_var]), requested_var, keys
    if requested_var and requested_var not in d:
        print(f"[WARN] '{requested_var}' not found in {mat_path}. Keys: {keys}")
        if not allow_auto:
            raise KeyError(f"Variable '{requested_var}' not found in {mat_path}")
    if not allow_auto:
        raise KeyError(f"No variable selected for {mat_path}")
    if not keys:
        raise KeyError(f"No public variables found in {mat_path}")
    best_key, best_score = None, (-1, -1)
    for k in keys:
        score = _score_candidate(d[k])
        if score > best_score:
            best_score, best_key = score, k
    print(f"[IO] Auto-selected '{best_key}' from {mat_path}")
    return np.asarray(d[best_key]), best_key, keys

def ensure_hwb(x: np.ndarray, ref_shape: Optional[Tuple[int,int,int]]=None) -> np.ndarray:
    x = np.squeeze(np.asarray(x))
    if x.ndim == 3:
        if x.shape[0] <= 512 and x.shape[0] < x.shape[1] and x.shape[0] < x.shape[2]:
            x = np.transpose(x, (1,2,0))
        return x
    if x.ndim == 2:
        if ref_shape is not None:
            H,W,B = ref_shape
            if x.shape == (H*W, B):
                return x.reshape(H,W,B, order="F")
            if x.shape == (B, H*W):
                return x.T.reshape(H,W,B, order="F")
        n0,n1 = x.shape
        r0 = int(round(math.sqrt(n0)))
        if r0*r0 == n0 and 2 <= n1 <= 4096:
            return x.reshape(r0,r0,n1, order="F")
        r1 = int(round(math.sqrt(n1)))
        if r1*r1 == n1 and 2 <= n0 <= 4096:
            return x.T.reshape(r1,r1,n0, order="F")
    raise ValueError(f"Cannot convert shape {x.shape} to (H,W,B)")

def _as_1d_vector(x: np.ndarray) -> np.ndarray:
    x = np.squeeze(np.asarray(x))
    if x.ndim != 1:
        raise ValueError(f"Expected 1D vector; got {x.shape}")
    return x.astype(np.float32)

def synthesize_noisy_from_gt(gt: np.ndarray, noise_vec: np.ndarray, mode: str="auto", seed: Optional[int]=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gt = gt.astype(np.float32)
    H,W,B = gt.shape
    v = _as_1d_vector(noise_vec)
    if v.size != B:
        raise ValueError(f"Noise vector length {v.size} != bands {B}")
    gt_min, gt_max = float(gt.min()), float(gt.max())
    if mode == "auto":
        looks_like_01 = (gt_min >= -1e-3) and (gt_max <= 1.5)
        looks_like_db = (float(v.min()) >= 0.0) and (float(v.max()) <= 100.0)
        mode = "snr_db" if (looks_like_01 and looks_like_db) else "sigma"
        print(f"[IO] noise-mode auto -> {mode}")
    if mode == "snr_db":
        signal_power = np.mean(gt**2, axis=(0,1))
        noise_var = signal_power / (10.0 ** (v/10.0))
        noise_std = np.sqrt(np.maximum(noise_var, 1e-12)).astype(np.float32)
    elif mode == "variance":
        noise_std = np.sqrt(np.maximum(v, 1e-12)).astype(np.float32)
    elif mode == "sigma":
        noise_std = np.maximum(v, 0.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown noise-mode: {mode}")
    noise = rng.normal(0.0, 1.0, size=gt.shape).astype(np.float32) * noise_std.reshape(1,1,B)
    return gt + noise

def normalize_cube(cube: np.ndarray):
    cmin, cmax = float(cube.min()), float(cube.max())
    if cmax == cmin:
        raise ValueError("Constant cube.")
    return ((cube - cmin) / (cmax - cmin)).astype(np.float32), cmin, cmax

def psnr_per_band(gt01: np.ndarray, est01: np.ndarray, data_range: float=1.0) -> np.ndarray:
    mse = np.mean((gt01-est01)**2, axis=(0,1))
    mse = np.maximum(mse, 1e-12)
    return 10.0*np.log10((data_range**2)/mse)

def rmse_per_band(gt01: np.ndarray, est01: np.ndarray) -> np.ndarray:
    mse = np.mean((gt01-est01)**2, axis=(0,1))
    return np.sqrt(np.maximum(mse, 1e-12))

def _stretch01(ch: np.ndarray, p_low: float=2.0, p_high: float=98.0) -> np.ndarray:
    lo = float(np.percentile(ch, p_low))
    hi = float(np.percentile(ch, p_high))
    if hi <= lo:
        lo, hi = float(ch.min()), float(ch.max())
    if hi <= lo:
        return np.zeros_like(ch, dtype=np.float32)
    out = (ch - lo)/(hi-lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)

def make_rgb(cube: np.ndarray, bands: Tuple[int,int,int]) -> np.ndarray:
    H,W,B = cube.shape
    r,g,b = bands
    if not (0 <= r < B and 0 <= g < B and 0 <= b < B):
        raise ValueError(f"RGB bands {bands} out of range for B={B}")
    R = _stretch01(cube[:,:,r])
    G = _stretch01(cube[:,:,g])
    Bc = _stretch01(cube[:,:,b])
    return np.stack([R,G,Bc], axis=-1)

def maybe_save(fig, save_prefix: Optional[str], name: str):
    if save_prefix:
        out = f"{save_prefix}_{name}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"[IO] Saved {out}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt-mat", required=True); p.add_argument("--gt-var", default=None)
    p.add_argument("--den-mat", required=True); p.add_argument("--den-var", default=None)
    p.add_argument("--noisy-mat", default=None); p.add_argument("--noisy-var", default=None)
    p.add_argument("--noise-mode", default="auto", choices=["auto","snr_db","sigma","variance"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--band", type=int, default=None)
    p.add_argument("--x", type=int, default=None); p.add_argument("--y", type=int, default=None)
    p.add_argument("--rgb-bands", nargs=3, type=int, default=None, metavar=("R","G","B"))
    p.add_argument("--err-band", type=int, default=None)
    p.add_argument("--save-prefix", default=None)
    return p.parse_args()

def main():
    args = parse_args()
    gt_raw, gt_used, _ = load_mat_variable(args.gt_mat, args.gt_var, allow_auto=True)
    gt = ensure_hwb(gt_raw).astype(np.float32)
    H,W,B = gt.shape
    print(f"[IO] GT: {args.gt_mat}:{gt_used} -> {gt.shape}")

    den_raw, den_used, _ = load_mat_variable(args.den_mat, args.den_var, allow_auto=True)
    den = ensure_hwb(den_raw, ref_shape=gt.shape).astype(np.float32)
    print(f"[IO] Denoised: {args.den_mat}:{den_used} -> {den.shape}")
    if den.shape != gt.shape:
        raise ValueError(f"GT shape {gt.shape} != denoised shape {den.shape}")

    noisy = None
    if args.noisy_mat:
        n_raw, n_used, _ = load_mat_variable(args.noisy_mat, args.noisy_var, allow_auto=True)
        n_raw = np.squeeze(np.asarray(n_raw))
        try:
            noisy = ensure_hwb(n_raw, ref_shape=gt.shape).astype(np.float32)
            print(f"[IO] Noisy cube: {args.noisy_mat}:{n_used} -> {noisy.shape}")
        except Exception:
            vec = _as_1d_vector(n_raw)
            print(f"[IO] Noisy vector: {args.noisy_mat}:{n_used} -> len={vec.size}")
            noisy = synthesize_noisy_from_gt(gt, vec, mode=args.noise_mode, seed=args.seed)
            print(f"[IO] Synthesized noisy cube -> {noisy.shape}")

    band = int(np.clip(args.band if args.band is not None else (B//2), 0, B-1))
    x = int(np.clip(args.x if args.x is not None else (W//2), 0, W-1))
    y = int(np.clip(args.y if args.y is not None else (H//2), 0, H-1))

    # Scale both cubes with the ground truth's range so that the metrics compare like with like.
    gt01, gmin, gmax = normalize_cube(gt)
    den01 = ((den - gmin) / (gmax - gmin)).astype(np.float32)

    # 1) Spectral signature
    fig1 = plt.figure()
    plt.plot(gt[y,x,:], label="GT")
    plt.plot(den[y,x,:], label="Denoised")
    if noisy is not None: plt.plot(noisy[y,x,:], label="Noisy")
    plt.title(f"Spectral signature at pixel (x={x}, y={y})")
    plt.xlabel("Band index"); plt.ylabel("Value")
    plt.legend(); plt.grid(True, alpha=0.25)
    maybe_save(fig1, args.save_prefix, "spectral_signature")

    # 2) Band images
    fig2 = plt.figure()
    plt.imshow(gt[:,:,band], aspect="auto"); plt.title(f"GT - band {band}"); plt.colorbar()
    maybe_save(fig2, args.save_prefix, f"gt_band{band}")

    fig3 = plt.figure()
    plt.imshow(den[:,:,band], aspect="auto"); plt.title(f"Denoised - band {band}"); plt.colorbar()
    maybe_save(fig3, args.save_prefix, f"den_band{band}")

    if noisy is not None:
        fig4 = plt.figure()
        plt.imshow(noisy[:,:,band], aspect="auto"); plt.title(f"Noisy - band {band}"); plt.colorbar()
        maybe_save(fig4, args.save_prefix, f"noisy_band{band}")

    # 3) Per-band metrics
    fig5 = plt.figure()
    plt.plot(psnr_per_band(gt01, den01), label="PSNR per band (GT vs Denoised)")
    plt.plot(rmse_per_band(gt01, den01), label="RMSE per band (GT vs Denoised)")
    plt.title("Per-band metrics (normalized to [0,1])")
    plt.xlabel("Band index"); plt.ylabel("Metric value")
    plt.legend(); plt.grid(True, alpha=0.25)
    maybe_save(fig5, args.save_prefix, "per_band_metrics")

    # 4) False-color RGB composites (optional)
    if args.rgb_bands is not None:
        rgb_bands = tuple(int(v) for v in args.rgb_bands)
        fig6 = plt.figure()
        plt.imshow(make_rgb(gt, rgb_bands)); plt.title(f"False-color RGB (GT) bands={rgb_bands}"); plt.axis("off")
        maybe_save(fig6, args.save_prefix, f"rgb_gt_{rgb_bands[0]}_{rgb_bands[1]}_{rgb_bands[2]}")

        fig7 = plt.figure()
        plt.imshow(make_rgb(den, rgb_bands)); plt.title(f"False-color RGB (Denoised) bands={rgb_bands}"); plt.axis("off")
        maybe_save(fig7, args.save_prefix, f"rgb_den_{rgb_bands[0]}_{rgb_bands[1]}_{rgb_bands[2]}")

        if noisy is not None:
            fig8 = plt.figure()
            plt.imshow(make_rgb(noisy, rgb_bands)); plt.title(f"False-color RGB (Noisy) bands={rgb_bands}"); plt.axis("off")
            maybe_save(fig8, args.save_prefix, f"rgb_noisy_{rgb_bands[0]}_{rgb_bands[1]}_{rgb_bands[2]}")

    # 5) Error maps
    err_band = int(np.clip(args.err_band if args.err_band is not None else band, 0, B-1))
    abs_err_band = np.abs(gt[:,:,err_band] - den[:,:,err_band]).astype(np.float32)
    abs_err_mean = np.mean(np.abs(gt - den), axis=2).astype(np.float32)

    fig9 = plt.figure()
    plt.imshow(abs_err_band, aspect="auto"); plt.title(f"|GT - Denoised| error map (band {err_band})"); plt.colorbar()
    maybe_save(fig9, args.save_prefix, f"abs_error_band{err_band}")

    fig10 = plt.figure()
    plt.imshow(abs_err_mean, aspect="auto"); plt.title("Mean |GT - Denoised| across bands"); plt.colorbar()
    maybe_save(fig10, args.save_prefix, "abs_error_mean")

    plt.show()

if __name__ == "__main__":
    main()
