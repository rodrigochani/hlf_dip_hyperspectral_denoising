# HLF-DIP Hyperspectral Denoising

Minimal PyTorch re-implementation of **HLF-DIP**: unsupervised hyperspectral denoising with a Deep Image Prior (DIP) network trained under a Huber loss, which robust statistics derives from a least favorable distribution (Faghih Niresi & Chi, 2022).

The script takes a noisy hyperspectral cube stored in a `.mat` file, fits a DIP encoder–decoder to it with the Huber loss, and writes the denoised cube. If a clean ground-truth cube is provided, it also reports the mean PSNR across spectral bands. Developed during the **[Machine Learning for Earth Observation and Data Fusion](https://en.unipv.it/en/node/1412)** programme (University of Pavia, 2025) for experiments on standard benchmarks such as Pavia University and Washington DC Mall.

## Features

- Unsupervised: no clean images or pretraining are needed. The network is fitted to the noisy cube itself.
- DIP-style CNN (encoder–decoder with skip connections) that processes the full cube `(H, W, B)` at once instead of band by band.
- Huber loss (parameter `delta`), which is robust to mixed Gaussian and sparse noise.
- Robust `.mat` loading: cubes as `(H, W, B)`, `(B, H, W)` or flattened, with automatic variable detection.
- If the noisy input is a per-band noise descriptor (SNR in dB, sigma or variance), a noisy cube is synthesised from the ground truth.
- Optional PSNR evaluation and a viewer for ground-truth, noisy and denoised comparisons.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p output

python src/hlf_dip_hyperspectral_demo.py \
    --noisy-mat data/PaviaU_noisy.mat \
    --gt-mat data/PaviaU_gt.mat \
    --n-iters 1500 --lr 1e-3 --delta 1e-3 --seed 0 \
    --output-mat output/PaviaU_denoised.mat --device cuda   # or --device cpu
```

| Option | Default | Meaning |
|---|---|---|
| `--noisy-mat`, `--noisy-var` | required, auto | Noisy cube (or per-band noise descriptor) and its variable name |
| `--gt-mat`, `--gt-var` | none, auto | Optional clean cube, used for PSNR and for noise synthesis |
| `--noise-mode` | `auto` | How to read a per-band descriptor: `snr_db`, `sigma` or `variance` |
| `--n-iters`, `--lr`, `--delta` | 1500, 1e-3, 1e-3 | DIP iterations, Adam learning rate, Huber threshold |
| `--seed` | none | Seed for noise synthesis and network initialisation |
| `--output-mat`, `--output-var` | `denoised.mat`, `X_denoised` | Output file and variable |

Compare the results visually (spectral signatures, band images, per-band PSNR/RMSE, error maps):

```bash
python functions/view_hsi_comparison.py \
    --gt-mat data/PaviaU_gt.mat --den-mat output/PaviaU_denoised.mat \
    --noisy-mat data/PaviaU_noisy.mat --rgb-bands 60 30 10 --save-prefix output/paviaU
```

File names above are examples. The `.mat` cubes are not included in the repository.

## Repository structure

```text
.
├── src/
│   └── hlf_dip_hyperspectral_demo.py   # HLF-DIP denoising (CLI)
├── functions/
│   └── view_hsi_comparison.py          # GT / noisy / denoised visual comparison (CLI)
├── data/                               # local .mat cubes (not tracked)
├── requirements.txt
└── .gitignore
```

## Limitations

- DIP needs a stopping criterion. The number of iterations (`--n-iters`) controls the trade-off between denoising and over-fitting the noise, and is not tuned automatically.
- This is a compact re-implementation for learning and research, not the authors' code. Results may differ from those in the paper.

## Reference

- Faghih Niresi, K., & Chi, C.-Y. (2022). Unsupervised hyperspectral denoising based on deep image prior and least favorable distribution. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 15, 5967–5983. https://doi.org/10.1109/JSTARS.2022.3187722. Official implementation: https://github.com/Keiv4n/HLF-DIP

Re-implemented and adapted by Rodrigo José Chani.
