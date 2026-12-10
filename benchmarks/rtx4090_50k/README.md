# Reference benchmark: RTX 4090, 50K updates

All 30 new conditions completed 50,000 CUDA updates, batch 64, on CIFAR-10 and Fashion-MNIST. Seeds are 0/1/2. This adds 120 FID measurements to the 96 archived image measurements; archived controls were reused, not retrained.

These are small-backbone method-recipe comparisons, not reproductions of the papers' final results. In particular, iMF means the published boundary variant; no auxiliary velocity head or CFG is implemented. The separate MeanFlow sampler contrast changes only time sampling within the old recipe.

## Does the modified sampler help?

A positive paired delta favors the project's sampler; a negative delta favors the original sampler. Values below are mean ± sample SD of per-seed differences. They do not establish a universal ranking or statistical significance.

| Dataset | NFE | Original minus project FID | Original wins / 3 |
| --- | ---: | ---: | ---: |
| cifar10 | 1 | +11.574 ± 4.514 | 0 |
| cifar10 | 4 | -16.162 ± 0.652 | 3 |
| cifar10 | 16 | -19.824 ± 1.083 | 3 |
| cifar10 | 64 | -20.582 ± 1.131 | 3 |
| fashion_mnist | 1 | +8.912 ± 2.428 | 0 |
| fashion_mnist | 4 | -2.741 ± 0.685 | 3 |
| fashion_mnist | 16 | -4.223 ± 1.474 | 3 |
| fashion_mnist | 64 | -4.366 ± 1.569 | 3 |

The direction depends on dataset and/or NFE: the evidence is mixed.

![Paired sampler comparison](figures/sampler_deltas.png)

## Method-recipe FID comparison

Each entry is mean ± sample SD over 3 training seeds. FID uses 10,000 generated and 10,000 official test images, EMA, paired initial noise, Euler, and the same pinned Inception feature extractor. This is not FID-50K.

### cifar10

| Method | NFE 1 | NFE 4 | NFE 16 | NFE 64 |
| --- | ---: | ---: | ---: | ---: |
| FM | 357.21 ± 4.61 | 86.50 ± 1.93 | 63.04 ± 0.81 | 58.35 ± 0.76 |
| MF project recipe | 87.17 ± 2.93 | 78.72 ± 0.83 | 83.20 ± 1.43 | 83.67 ± 1.89 |
| Progressive | 80.30 ± 2.13 | 70.08 ± 1.19 | 74.97 ± 2.12 | 75.01 ± 1.59 |
| Adaptive | 79.85 ± 1.92 | 71.72 ± 1.94 | 76.49 ± 1.14 | 77.26 ± 0.65 |
| MF original times only | 98.75 ± 3.97 | 62.56 ± 1.39 | 63.38 ± 1.22 | 63.09 ± 1.24 |
| MF reference objective | 229.38 ± 24.53 | 227.23 ± 22.82 | 241.69 ± 25.38 | 243.93 ± 25.79 |
| Shortcut | 108.93 ± 1.65 | 73.25 ± 2.65 | 66.88 ± 1.11 | 64.53 ± 0.67 |
| AlphaFlow | 238.43 ± 14.23 | 61.95 ± 0.46 | 75.12 ± 2.14 | 85.47 ± 0.60 |
| iMF boundary variant | 233.26 ± 7.43 | 78.16 ± 3.78 | 124.27 ± 0.61 | 133.92 ± 4.10 |

![cifar10 quality](figures/cifar10_fid.png)

### fashion_mnist

| Method | NFE 1 | NFE 4 | NFE 16 | NFE 64 |
| --- | ---: | ---: | ---: | ---: |
| FM | 333.26 ± 6.06 | 48.00 ± 1.45 | 14.64 ± 0.07 | 12.36 ± 0.24 |
| MF project recipe | 62.24 ± 1.49 | 21.78 ± 0.63 | 21.38 ± 0.33 | 21.40 ± 0.76 |
| Progressive | 58.96 ± 1.17 | 19.87 ± 0.74 | 19.56 ± 0.24 | 20.20 ± 0.51 |
| Adaptive | 61.44 ± 2.52 | 19.87 ± 0.71 | 19.31 ± 0.70 | 19.62 ± 0.58 |
| MF original times only | 71.16 ± 3.71 | 19.04 ± 0.59 | 17.15 ± 1.28 | 17.03 ± 1.09 |
| MF reference objective | 98.93 ± 12.18 | 68.76 ± 5.07 | 69.35 ± 3.98 | 69.17 ± 4.59 |
| Shortcut | 81.62 ± 3.92 | 28.23 ± 1.25 | 19.34 ± 0.84 | 16.78 ± 0.31 |
| AlphaFlow | 149.78 ± 9.13 | 22.51 ± 2.46 | 13.98 ± 1.12 | 18.45 ± 0.84 |
| iMF boundary variant | 127.45 ± 12.43 | 19.41 ± 1.45 | 38.06 ± 0.83 | 47.71 ± 2.89 |

![fashion_mnist quality](figures/fashion_mnist_fid.png)

## Feature-diversity diagnostic

Generated Inception covariance trace divided by the real reference trace, averaged over seeds. Constant features give zero; real-reference scale is one. This detects severe collapse but does not prove semantic coverage or the absence of memorization. Outliers can inflate the ratio.

### cifar10

| Method | NFE 1 | NFE 4 | NFE 16 | NFE 64 |
| --- | ---: | ---: | ---: | ---: |
| FM | 0.255 | 0.914 | 0.993 | 0.979 |
| MF project recipe | 0.865 | 0.904 | 0.894 | 0.889 |
| Progressive | 0.884 | 0.925 | 0.910 | 0.908 |
| Adaptive | 0.884 | 0.922 | 0.910 | 0.909 |
| MF original times only | 0.830 | 0.945 | 0.937 | 0.940 |
| MF reference objective | 0.553 | 0.564 | 0.541 | 0.537 |
| Shortcut | 0.766 | 0.897 | 0.929 | 0.945 |
| AlphaFlow | 0.619 | 0.974 | 0.917 | 0.906 |
| iMF boundary variant | 0.688 | 0.920 | 0.858 | 0.853 |

### fashion_mnist

| Method | NFE 1 | NFE 4 | NFE 16 | NFE 64 |
| --- | ---: | ---: | ---: | ---: |
| FM | 0.148 | 0.832 | 0.954 | 0.991 |
| MF project recipe | 1.013 | 0.997 | 0.993 | 0.989 |
| Progressive | 1.013 | 0.995 | 0.990 | 0.988 |
| Adaptive | 1.014 | 0.988 | 0.985 | 0.984 |
| MF original times only | 1.032 | 0.975 | 0.982 | 0.979 |
| MF reference objective | 0.986 | 1.024 | 1.033 | 1.033 |
| Shortcut | 0.992 | 1.016 | 1.000 | 0.999 |
| AlphaFlow | 0.877 | 0.943 | 0.970 | 0.979 |
| iMF boundary variant | 0.947 | 0.971 | 1.017 | 1.024 |

## Fidelity and practical limits

- The shared U-Net has about 0.74M parameters; all runs use pixel-space unconditional generation, no dropout or augmentation, batch 64 and 50K updates.
- MeanFlow reference-objective, Shortcut, AlphaFlow and iMF use their declared method-specific loss, sampler, optimizer and EMA. Their rankings combine these recipe choices. Equal updates do not mean equal training compute.
- MeanFlow uses per-step float32 EMA, rather than the author's periodic float64 EMA. Shortcut uses the paper's quarter bootstrap allocation (the archived code's default is one eighth). AlphaFlow compresses its schedule to this 50K horizon. iMF uses the boundary-reuse variant.
- Three seeds and one small architecture per dataset do not justify paper-level rankings. The test FID was not used for hyperparameter selection.
- Quantization clips pixels for Inception; raw grid samples and out-of-range fractions are retained. Inception is less informative on grayscale fashion than on natural images. No new task-classifier scores are claimed.

## Verification and files

All 120 new FIDs independently match SciPy matrix-square-root recomputation; maximum absolute difference 6.96e-11.
All 30 checkpoints have the declared identity, finite model/EMA parameters, final update count and native CUDA tensor storage.

- [summary.csv](summary.csv): 72 aggregated dataset/method/NFE cells.
- [per_seed.csv](per_seed.csv): 216 measurements without machine-specific paths.
- [sampler_deltas.csv](sampler_deltas.csv): eight paired comparison summaries.
- [protocol.json](protocol.json): measurement and audit metadata.
- Raw checkpoints, moment matrices and sample tensors are local experiment outputs,
  excluded from Git. The commands in [the run guide](../../docs/baseline_comparison.md)
  create a fresh self-contained study; these tables do not substitute for weights.
- [Implementation fidelity](../../docs/baseline_method_audit.md) lists adaptations.
