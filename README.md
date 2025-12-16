# HLF-DIP Hyperspectral Denoising

Minimal PyTorch implementation of **HLF-DIP** (Unsupervised Hyperspectral Denoising based on Deep Image Prior and Least Favorable Distribution).

The script takes a noisy hyperspectral cube stored in a `.mat` file, runs a Deep Image Prior (DIP) CNN with a Huber (least-favorable) loss, and outputs a denoised cube. If a clean ground-truth cube is provided, it also reports the mean PSNR across spectral bands.

This repo is intended as a **reproducible, lightweight demo** for experiments on standard hyperspectral benchmarks (e.g. Pavia, Washington DC Mall) and as part of my portfolio.

## Features

- Unsupervised denoising: no clean images are needed during optimization.
- Deep Image Prior (DIP) style CNN (encoder–decoder with skip connections).
- Huber loss (least favorable distribution) between network output and noisy cube.
- Works on full cubes `(H, W, B)` instead of band-by-band processing.
- Optional PSNR computation if ground-truth is available.

## Repository structure

```text
.
├── src/
│   └── hlf_dip_hyperspectral_demo.py   # main script
├── functions/                          # visualization functions
├── data/                               # local .mat cubes (ignored by git)
├── requirements.txt
└── .gitignore

## Reference and attribution

This implementation is inspired by:

- Borsoi et al., "Fast Hyperspectral Image Denoising Based on ...", 2018.
- S. Author et al., "Unsupervised Hyperspectral Denoising Based on Deep Image Prior and Least Favorable Distribution", 20XX.
- The open-source package *HySupp* (https://github.com/...).

The code was re-implemented and adapted by Rodrigo José Chani for learning and research purposes.

