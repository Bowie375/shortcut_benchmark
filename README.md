# Learning Reliable Shortcuts

A PyTorch research toolkit for learning finite-time generative maps and comparing
few-step image generators. It includes Flow Matching, MeanFlow, Shortcut Models,
AlphaFlow, the boundary variant of Improved Mean Flows (iMF), and two experimental
interval curricula.

The implementation emphasizes testable mathematics, explicit method adaptations,
reproducible training, and evaluation that preserves negative results. A small
shared backbone makes the experiments practical on a single GPU.

## Install

Python 3.10 or later. Create and activate an environment from the repository root:

    python -m venv .venv
    source .venv/bin/activate

Inside that environment, install a PyTorch build suitable for your CPU or GPU.
Then install this package:

    python -m pip install -e '.[dev]'

The recorded benchmark used Python 3.10.19 and PyTorch 2.13.0+cu126. Dependency
lower bounds are compatibility targets; they are not a claim that every supported
platform/version has been tested. Source-only use is also possible with PYTHONPATH=src.

## Quick start: CPU

The bundled UCI digits are 8×8 images, distinct from MNIST. This example needs
no dataset download, pretrained generator, GPU, or old experiment directory:

    python -m shortcuts.train --config configs/digits.json --method meanflow --out results/demo
    python -m shortcuts.evaluate --checkpoint results/demo/checkpoint.pt --samples 512 --nfe 1 4 16 64 --out results/demo/evaluation

The evaluation directory contains samples, trajectories and quantitative metrics.
Run a controlled four-method toy/digits comparison with:

    python scripts/run_study.py --root results/cpu_study

All commands assume the repository root as the working directory and support
--help. Use a new output root for a new configuration. Reuse existing checkpoints
only through the documented resume paths.

## Implemented methods

| Identifier | Objective / role |
| --- | --- |
| fm | Conditional-velocity Flow Matching |
| meanflow | MeanFlow identity with the gap-bin sampler and previous project recipe |
| meanflow_original_time | Same recipe, changing only the original CIFAR time sampler |
| meanflow_reference | Original CIFAR summed adaptive objective and declared reference preset |
| shortcut | Two sequential EMA half-step targets and the native dyadic grid |
| alphaflow | Scheduled discrete/continuous target with the official practical weighting |
| imf | Published boundary-reuse variant with a predicted JVP tangent |
| progressive | Preset short-to-long gap curriculum |
| adaptive | Validation-driven experimental gap curriculum |

These are reduced-backbone adaptations. In particular, iMF has no auxiliary
velocity head or CFG; full paper architectures, training budgets and FID-50K
experiments are not reproduced. Read the [mathematical/fidelity audit](docs/baseline_method_audit.md)
before interpreting a method label as a complete paper reproduction.

## Image studies: CIFAR-10 and Fashion-MNIST

The [run guide](docs/baseline_comparison.md) covers downloads, frozen source,
training, evaluation and recovery. A fresh study has no dependency on archived
checkpoints. By default it trains all nine conditions with three seeds on both
image datasets. To prepare and train it:

    python scripts/run_baseline_comparison.py --phase prepare --root results/baselines
    PYTHONPATH=results/baselines/source_snapshot python results/baselines/source_snapshot/run_baseline_comparison.py --phase train --root results/baselines

Source/configuration hashes, independent RNG streams, atomic checkpoints and
origin checks protect a resumed study from accidental source changes. Evaluation
uses the same frozen snapshot. The guide includes an explicit metric-network
download and independent FID audit.

## Reference benchmark

[Full tables and figures](benchmarks/rtx4090_50k/README.md) cover CIFAR-10 and
Fashion-MNIST, a roughly 0.74M-parameter U-Net, batch 64, 50K updates, three seeds,
and NFE 1/4/16/64. The archived benchmark consists of 54 image runs across two
linked studies and 216 FID measurements; historical controls were explicitly
reused. Compact [per-seed measurements](benchmarks/rtx4090_50k/per_seed.csv),
[aggregates](benchmarks/rtx4090_50k/summary.csv) and
[protocol metadata](benchmarks/rtx4090_50k/protocol.json) are versioned here.

The sampler-only comparison finds a tradeoff on both datasets: gap-bin sampling
improves 1-NFE FID, while original sampling improves 4/16/64-NFE FID in every paired
seed. The other native-objective recipes did not beat the previous MeanFlow
recipe at 1 NFE under this budget. Different optimizer/EMA choices and the small
backbone prevent interpreting these observations as a ranking of the papers.

FID uses 10K generated versus 10K official test images, EMA, paired noise and a
SHA-pinned Inception detector. It is not paper FID-50K. New scores were independently
recomputed from saved moments, with maximum difference below 7e-11. Equal update
counts do not mean equal training compute. A small composition defect is a
curriculum heuristic, not a reliability certificate.

Datasets, weights, large moment matrices, local reports and generated outputs
are not committed. Run the tools to create them; benchmark CSVs are not model weights.

## Tests and mathematical documentation

    python -m pytest -q
    python -m ruff check src tests scripts
    python -m compileall -q src scripts

The default suite needs no network or historical experiment artifacts. CUDA tests
skip when CUDA is unavailable. Two cross-framework oracle tests additionally need
CPU JAX; install the optional reference extra or point to another interpreter:

    python -m pip install -e '.[dev,reference]'
    SHORTCUTS_JAX_PYTHON=/path/to/jax/python python -m pytest tests/test_baseline_objectives.py -q

Pinned author code and licenses are retained under reference_sources for parity
checks. Core tests cover the MeanFlow derivative/stop-gradient identity, native
baseline targets, curriculum failure cases, dataset decoding, checkpoint recovery
and FID provenance. A portable legacy training fixture guards default numerics.

The [English MeanFlow tutorial](docs/meanflow_tutorial/README.md) provides editable
LaTeX, vector figures and independent mathematical checks. It also explains
Shortcut Models, AlphaFlow, iMF and related approaches from their equations.

## Source map

| Location | Responsibility |
| --- | --- |
| src/shortcuts/flow.py | Flow interpolation, MeanFlow JVP, Euler/Heun and composition probes |
| src/shortcuts/baselines.py | Published baseline objectives and samplers |
| src/shortcuts/models.py | Shared MLP/U-Net and method-specific time coordinates |
| src/shortcuts/curriculum.py | Fixed, progressive and adaptive gap sampling |
| src/shortcuts/train.py | Training, EMA, probes and exact CPU recovery |
| src/shortcuts/data.py | Bundled digits and checksum-verified image datasets |
| scripts/run_baseline_comparison.py | Fresh frozen image-study orchestration |
| scripts/evaluate_inception.py | Pinned Inception FID and sufficient statistics |
| scripts/analyze_baseline_comparison.py | Independent audit, paired deltas and reports |
| benchmarks/ | Small published result snapshots, separate from generated outputs |

## License and references

Project-owned code is [MIT licensed](LICENSE). Bundled reference code and the UCI
dataset retain their own licenses, including non-commercial terms where present;
see [third-party notices](THIRD_PARTY_NOTICES.md).

- [Flow Matching](https://arxiv.org/abs/2210.02747)
- [Shortcut Models](https://arxiv.org/abs/2410.12557)
- [Mean Flows](https://arxiv.org/abs/2505.13447)
- [AlphaFlow](https://arxiv.org/abs/2510.20771)
- [Improved Mean Flows](https://arxiv.org/abs/2512.02012)
- [Understanding, Accelerating, and Improving MeanFlow Training](https://arxiv.org/abs/2511.19065)
