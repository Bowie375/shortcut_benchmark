"""Scientific figures from saved measurements; Agg permits headless reproduction."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import normalize_batch
from .metrics import nearest_neighbor_rms
from .study_validation import validate_study_rows

METHODS = ["fm", "meanflow", "progressive", "adaptive"]
COLORS = dict(zip(METHODS, ["#52616b", "#2874a6", "#d48924", "#13856b"]))


def _image(axis, value):
    image = (value.detach().cpu().clamp(-1, 1) + 1) / 2
    axis.imshow(image.squeeze(0) if image.shape[0] == 1 else image.permute(1, 2, 0),
                cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])


@torch.no_grad()
def plot_run(output_dir, config, dataset, samples_by_nfe, trajectories, model):
    output_dir = Path(output_dir)
    budgets = sorted(map(int, samples_by_nfe))
    title = f"{config['method']} | {config['dataset']} | seed {config['seed']}"
    if config["dataset"] == "gmm":
        figure, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
        for axis, budget in zip(axes.flat, budgets):
            values = samples_by_nfe[str(budget)]
            modes = torch.cdist(values, dataset.means).argmin(1)
            axis.scatter(values[:, 0], values[:, 1], c=modes, cmap="tab10", s=3, alpha=0.5)
            axis.scatter(dataset.means[:, 0], dataset.means[:, 1], c="black", marker="x", s=30)
            axis.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", title=f"NFE {budget}")
        figure.suptitle(title)
        figure.savefig(output_dir / "samples.png", dpi=160)
        plt.close(figure)
        _plot_field(model, dataset, output_dir / "field.png", title)
        points = json.loads((output_dir / "reliability_points.json").read_text())
        figure, axis = plt.subplots(figsize=(5.4, 4.2), constrained_layout=True)
        dots = axis.scatter(np.asarray(points["defect"]) + 1e-9,
                            np.asarray(points["reference_error"]) + 1e-9,
                            c=points["gap"], s=9, alpha=0.65, cmap="viridis")
        axis.set(xscale="log", yscale="log", xlabel="Composition disagreement / gap squared",
                 ylabel="Known-field map error / gap squared", title=title)
        figure.colorbar(dots, ax=axis, label="Interval length")
        figure.savefig(output_dir / "reliability.png", dpi=160)
        plt.close(figure)
    else:
        selected = [b for b in [1, 4, 16, 64] if b in budgets] or budgets
        columns = min(8, len(samples_by_nfe[str(budgets[0])]))
        figure, axes = plt.subplots(len(selected), columns, figsize=(9, 1.3 * len(selected)),
                                    squeeze=False, constrained_layout=True)
        for row, budget in enumerate(selected):
            for col in range(columns):
                _image(axes[row, col], samples_by_nfe[str(budget)][col])
            axes[row, 0].set_ylabel(f"NFE {budget}")
        figure.suptitle(title + " | shared initial noise across rows")
        figure.savefig(output_dir / "samples.png", dpi=180)
        plt.close(figure)
        trajectory = trajectories[str(16 if 16 in budgets else budgets[-1])]
        positions = np.linspace(0, len(trajectory) - 1, 6).round().astype(int)
        rows = min(4, trajectory.shape[1])
        figure, axes = plt.subplots(rows, 6, figsize=(8, 5), squeeze=False, constrained_layout=True)
        for row in range(rows):
            for col, position in enumerate(positions):
                _image(axes[row, col], trajectory[position, row])
                if row == 0:
                    axes[row, col].set_title(f"t={1-position/(len(trajectory)-1):.2f}")
        figure.suptitle(title + " | generation trajectories")
        figure.savefig(output_dir / "trajectories.png", dpi=180)
        plt.close(figure)
        generated = samples_by_nfe[str(4 if 4 in budgets else budgets[-1])][:8]
        candidate_count = min(len(dataset.train), len(dataset.test), 1000)
        train_pool = normalize_batch(dataset.train[:candidate_count])
        test_pool = normalize_batch(dataset.test[:candidate_count])
        _, train_indices = nearest_neighbor_rms(generated, train_pool)
        _, test_indices = nearest_neighbor_rms(generated, test_pool)
        figure, axes = plt.subplots(3, columns, figsize=(9, 4), squeeze=False, constrained_layout=True)
        for col in range(columns):
            for row, value in enumerate((generated[col], train_pool[train_indices[col]],
                                         test_pool[test_indices[col]])):
                _image(axes[row, col], value)
        for row, label in enumerate(("Generated", "Nearest train", "Nearest test")):
            axes[row, 0].set_ylabel(label)
        figure.suptitle(title + f" | equal candidate pools, n={candidate_count}")
        figure.savefig(output_dir / "nearest_neighbors.png", dpi=180)
        plt.close(figure)


@torch.no_grad()
def _plot_field(model, mixture, path, title):
    device = next(model.parameters()).device
    coordinates = torch.linspace(-2.8, 2.8, 21, device=device)
    xx, yy = torch.meshgrid(coordinates, coordinates, indexing="xy")
    states = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
    for col, time in enumerate([0.1, 0.35, 0.65, 0.9]):
        t = states.new_full((len(states),), time)
        truth, learned = mixture.velocity(states, t), model(states, t, t)
        for row, field in enumerate((truth, learned)):
            values = field.cpu().numpy()
            axes[row, col].quiver(states[:, 0].cpu(), states[:, 1].cpu(), values[:, 0],
                                  values[:, 1], angles="xy", scale_units="xy", scale=12, width=0.003)
            axes[row, col].set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", title=f"t={time}")
        axes[0, 0].set_ylabel("Exact velocity")
        axes[1, 0].set_ylabel("Learned diagonal")
    figure.suptitle(title + " | forward velocities (generation follows reverse direction)")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def aggregate_results(root: str | Path) -> list[dict]:
    """Aggregate only explicit completed per-run measurements; preserve seed counts."""
    root = Path(root)
    groups = defaultdict(list)
    for path in sorted(root.glob("*/*/seed_*/evaluation/metrics.json")):
        for row in json.loads(path.read_text()):
            groups[(row["dataset"], row["method"], row["nfe"])].append(row)
    manifest_path = root / "gpu_study_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        validate_study_rows([row for rows in groups.values() for row in rows],
                            manifest, manifest["sampling_nfe"])
    summary = []
    identity = {"dataset", "method", "seed", "nfe", "solver"}
    for (dataset, method, budget), rows in sorted(groups.items()):
        if len({row["seed"] for row in rows}) != len(rows):
            raise ValueError("Duplicate comparison training-seed rows")
        record = {"dataset": dataset, "method": method, "nfe": budget, "runs": len(rows)}
        for key in rows[0]:
            if key not in identity and isinstance(rows[0][key], (float, int)):
                values = np.asarray([row[key] for row in rows], dtype=float)
                record[key + "_mean"] = float(values.mean())
                record[key + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(record)
    if not summary:
        raise ValueError(f"No evaluated runs found under {root}")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = list(dict.fromkeys(key for row in summary for key in row))
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    for dataset in sorted({row["dataset"] for row in summary}):
        _plot_comparison(summary, dataset, figures / f"{dataset}_comparison.png")
    _plot_curricula(root, figures / "curricula.png")
    return summary


def _plot_comparison(summary, dataset, path):
    metric = "sliced_wasserstein" if dataset == "gmm" else "feature_mmd2"
    secondary = "in_mode_fraction" if dataset == "gmm" else "predicted_class_tv"
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for method in METHODS:
        rows = sorted((row for row in summary if row["dataset"] == dataset
                       and row["method"] == method), key=lambda row: row["nfe"])
        if not rows:
            continue
        x = [row["nfe"] for row in rows]
        y = [row[metric + "_mean"] for row in rows]
        error = [row[metric + "_std"] for row in rows]
        axes[0].errorbar(x, y, yerr=error, label=method, color=COLORS[method], marker="o", capsize=2)
        axes[1].plot([row["sampling_seconds_mean"] for row in rows], y,
                     label=method, color=COLORS[method], marker="o")
        axes[2].plot(x, [row[secondary + "_mean"] for row in rows],
                     label=method, color=COLORS[method], marker="o")
    axes[0].set(xscale="log", xlabel="Network evaluations", ylabel=metric + " (lower is better)")
    axes[1].set(xlabel="Sampling seconds, fixed sample count", ylabel=metric)
    axes[2].set(xscale="log", xlabel="Network evaluations", ylabel=secondary)
    axes[0].legend(fontsize=8)
    figure.suptitle(dataset + " | mean and sample standard deviation across training seeds")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_curricula(root, path):
    datasets = [p.name for p in sorted(root.iterdir())
                if p.is_dir() and any(p.glob("*/seed_0/history.jsonl"))]
    if not datasets:
        return
    figure, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 3.6),
                               squeeze=False, constrained_layout=True)
    for dataset, axis in zip(datasets, axes.flat):
        for method in METHODS:
            history_path = root / dataset / method / "seed_0" / "history.jsonl"
            if not history_path.exists():
                continue
            probes = [json.loads(line) for line in history_path.read_text().splitlines()
                      if json.loads(line)["type"] == "probe"]
            axis.plot([row["step"] for row in probes], [row["diagonal_mse"] for row in probes],
                      label=method, color=COLORS[method])
        axis.set(title=dataset + ", seed 0", xlabel="Optimizer steps", ylabel="Held-out diagonal MSE")
        axis.legend(fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)
