# Reproducing an image baseline study

Run these commands from the repository root after installing the package. Choose
an output directory outside versioned source; results/ is ignored by Git.

## Download the data and metric network

Downloads are explicit and verified by the loaders. The benchmark uses a
stratified 10% training holdout for validation and the untouched official test split.

    python -c "from shortcuts.data import load_cifar10, load_fashion_mnist; load_cifar10('data', download=True); load_fashion_mnist('data', download=True)"
    python -c "from shortcuts.inception_fid import load_detector; load_detector('data/metrics/inception-2015-12-05.pt', device='cpu', download=True)"

## Prepare, train, evaluate, analyze

The default matrix is nine methods × two datasets × three seeds = 54 runs.
Each preset uses batch 64 and 50K updates on CUDA. It is a fresh experiment:
no prior checkpoint, earlier sampler controller or local agent history is required.

    python scripts/run_baseline_comparison.py --phase prepare --root results/baselines
    PYTHONPATH=results/baselines/source_snapshot python results/baselines/source_snapshot/run_baseline_comparison.py --phase train --root results/baselines
    PYTHONPATH=results/baselines/source_snapshot OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python results/baselines/source_snapshot/run_baseline_comparison.py --phase evaluate --root results/baselines
    PYTHONPATH=results/baselines/source_snapshot OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python results/baselines/source_snapshot/analyze_baseline_comparison.py --root results/baselines

Prepare freezes the source, packaged data assets, per-method configurations and
reference-source manifest hash. Training/evaluation must import that frozen copy.
The runner checks source origin, final update count, configuration and finite
weights; an exclusive lock prevents duplicate controllers. Rerunning train resumes
partial checkpoints and validates completed ones before reusing them.

To select methods or create a shorter smoke study, use a different root:

    python scripts/run_baseline_comparison.py --phase prepare --root results/smoke --configs configs/cifar10.json --methods fm meanflow meanflow_original_time --seeds 0 --steps 20

This is a pipeline check, not a useful image-quality experiment. The analyzer
reports the matrix/counts actually declared in that root, including one-seed
studies; it does not label them as the published 50K benchmark.

To reproduce an older local experiment with a different manifest format, use its
own frozen driver. The current tools reject that manifest instead of silently
mixing numerical implementations. Raw historical runs are not required by this repo.

## Measurement and provenance

FID uses 10K generated and 10K official test images at NFE 1/4/16/64, EMA parameters,
Euler sampling and the pinned NVIDIA Inception detector. Convert generated images
by clip(x*127.5+128,0,255), truncation to uint8, and repetition of grayscale into
RGB; resizing is detector-native. Save float64 population moments. This is a
separate protocol from the papers' FID-50K.

Cached cells require matching checkpoint hashes in both sidecar and embedded
moment protocols. The analyzer checks exact declared cells, common protocols and
paired noise, then independently recomputes FID with SciPy matrix square roots.
Covariance-trace ratios provide a direct feature-diversity diagnostic. Zero
indicates constant features; near-one variance does not prove semantic coverage.

Each condition retains uncurated 8×8 sample grids, raw prefix samples, moments,
protocols, timing records and out-of-range pixel fractions. Checkpoints contain
model/EMA/optimizer state, RNGs and the original horizon. CPU resume is tested
bit for bit; default CUDA kernels do not guarantee bitwise replay across hardware.

## Interpretation and outputs

Only the meanflow versus meanflow_original_time pair isolates time sampling.
Other recipes differ in objective, time law, optimizer and EMA. Their quality
comparison is descriptive, not pure-loss causality or paper-level reproduction.
Read [the fidelity audit](baseline_method_audit.md).

The root receives comparison_report.md, per-seed and aggregate CSV/JSON,
paired sampler deltas when both methods are present, figures, checkpoint audit,
independent FID audit, and a final_manifest.json written only after success.
Training/sampling times are in seconds; equal updates do not imply equal compute.

The [versioned reference benchmark](../benchmarks/rtx4090_50k/README.md) contains
compact historical evidence. Large local artifacts remain separate from Git.
