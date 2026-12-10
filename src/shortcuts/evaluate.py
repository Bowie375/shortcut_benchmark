"""Evaluate saved models with fixed noise and explicit sampling budgets."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from scipy.stats import spearmanr

from .curriculum import GAP_BOUNDS
from .data import GaussianMixture, normalize_batch
from .evaluator import FeatureClassifier, extract_features, fit_evaluator
from .flow import composition_defect, interpolate, sample
from .metrics import mode_metrics, nearest_neighbor_rms, rbf_mmd, sliced_wasserstein
from .models import build_model
from .runtime import load_checkpoint, resolve_device, write_json
from .train import load_dataset


@torch.no_grad()
def toy_reliability(model, mixture: GaussianMixture, count: int = 64, seed: int = 31415):
    """Compare composition disagreement with an independent known-field RK4 map.

    The continuous GMM has an exact marginal velocity. Its finite-time map is
    approximated with 128 RK4 substeps, independently of the learned model.
    """
    device = next(model.parameters(), torch.zeros(1)).device
    generator = torch.Generator(device=device).manual_seed(seed)
    data = mixture.sample(count, generator, device)
    noise = torch.randn(data.shape, generator=generator, device=device)
    defects, errors, gap_rows = [], [], []
    for bound in GAP_BOUNDS:
        gap = 0.75 * bound.item()
        t = gap + (1 - gap) * torch.rand(count, generator=generator, device=device)
        r = t - gap
        state = interpolate(data, noise, t)
        defect = composition_defect(model, state, r, t)
        predicted = state - gap * model(state, r, t)
        reference = mixture.reference_map(state, r, t)
        error = (predicted - reference).square().mean(1) / (gap ** 2)
        defects.append(defect.cpu())
        errors.append(error.cpu())
        gap_rows.extend([gap] * count)
    defects, errors = torch.cat(defects), torch.cat(errors)
    correlation = None
    if defects.std().item() > 1e-10 and errors.std().item() > 1e-10:
        correlation = float(spearmanr(defects.numpy(), errors.numpy()).statistic)
    return {
        "mean_defect": defects.mean().item(),
        "mean_reference_map_error": errors.mean().item(),
        "defect_error_spearman": correlation,
        "reference": "analytic GMM velocity, 128-substep RK4 per interval",
        "probe_count": len(defects),
    }, {"defect": defects.tolist(), "reference_error": errors.tolist(), "gap": gap_rows}


def _csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _image_reference(dataset, evaluator_path: Path, device):
    if not evaluator_path.exists():
        fit_evaluator(dataset, evaluator_path, device=device)
    state = load_checkpoint(evaluator_path)
    if (state["train_indices"] != dataset.metadata["indices"]["train"]
            or state["validation_indices"] != dataset.metadata["indices"]["validation"]):
        raise ValueError("Evaluator data split differs from the generator split")
    model = FeatureClassifier(state["shape"]).to(device).eval()
    model.load_state_dict(state["model"])
    features = {}
    test_logits = None
    for name in ("train", "validation", "test"):
        encoded, logits = extract_features(model, getattr(dataset, name), device)
        features[name] = (encoded - state["feature_mean"]) / state["feature_std"]
        if name == "test":
            test_logits = logits
    training = normalize_batch(dataset.train)
    validation = normalize_batch(dataset.validation)
    test = normalize_batch(dataset.test)
    validation_nn, _ = nearest_neighbor_rms(validation, training, device=device)
    reference_nn, _ = nearest_neighbor_rms(test, training, device=device)
    threshold = validation_nn.quantile(0.01).item()
    real_mass = torch.bincount(test_logits.argmax(1), minlength=10).float() / len(test)
    # Two disjoint portions of TEST data form a real-vs-real sampling-noise reference.
    midpoint = len(test) // 2
    reference = {
        "evaluator_test_accuracy": (test_logits.argmax(1) == dataset.test_labels).float().mean().item(),
        "evaluator_validation_accuracy": state["validation_accuracy"],
        "feature_mmd_real_vs_real": rbf_mmd(features["test"][:midpoint],
                                          features["test"][midpoint:], state["bandwidth"]),
        "test_to_train_rms_mean": reference_nn.mean().item(),
        "near_copy_threshold_validation_1percent": threshold,
        "test_near_copy_fraction": (reference_nn < threshold).float().mean().item(),
        "feature_bandwidth": state["bandwidth"],
        "real_predicted_class_mass": real_mass.tolist(),
        "reference_count": len(test),
    }
    return model, state, features, reference


@torch.no_grad()
def evaluate(
    checkpoint_path: str | Path, output_dir: str | Path | None = None,
    n_samples: int = 1024, nfes: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16, 64),
    device: str = "cpu", evaluator_path: str | Path | None = None, figures: bool = True,
    solver: str = "euler",
) -> list[dict]:
    device = resolve_device(device)
    torch.set_num_threads(1)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir) if output_dir else checkpoint_path.parent / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    model = build_model(config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["ema"])
    dataset = load_dataset(config)
    generator = torch.Generator(device=device).manual_seed(123456)
    shape = ((2,) if config["dataset"] == "gmm" else tuple(dataset.train.shape[1:]))
    noise = torch.randn(n_samples, *shape, generator=generator, device=device)
    is_fm = config["method"] == "fm"
    samples_by_nfe, rows, trajectories = {}, [], {}
    if config["dataset"] == "gmm":
        reference_rng = torch.Generator().manual_seed(7654321)
        target = dataset.sample(n_samples, reference_rng)
        independent = dataset.sample(n_samples, reference_rng)
        reference = {"real_vs_real_sw": sliced_wasserstein(target, independent, seed=99),
                     "reference_count": len(target)}
    else:
        evaluator_path = Path(evaluator_path) if evaluator_path else output_dir.parent / "evaluator.pt"
        classifier, evaluator, features, reference = _image_reference(dataset, evaluator_path, device)
    write_json(output_dir / "reference.json", reference)
    for budget in nfes:
        if solver == "heun" and (not is_fm or budget % 2):
            raise ValueError("Heun requires an FM checkpoint and an even NFE budget")
        steps = budget // 2 if solver == "heun" else budget
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        generated = sample(model, noise, steps, "fm" if is_fm else "meanflow", solver)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sampling_seconds = time.perf_counter() - started
        samples = generated.samples.cpu()
        samples_by_nfe[str(budget)] = samples
        row = {
            "dataset": config["dataset"], "method": config["method"], "seed": config["seed"],
            "training_step": checkpoint["step"], "nfe": generated.nfe, "solver": solver,
            "sample_count": n_samples, "sampling_seconds": sampling_seconds,
            "training_seconds": checkpoint["timing"]["training_seconds"],
            "probe_seconds": checkpoint["timing"]["probe_seconds"],
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        if config["dataset"] == "gmm":
            modes = mode_metrics(samples, dataset)
            modes.pop("mode_mass")
            row.update(modes)
            row["sliced_wasserstein"] = sliced_wasserstein(samples, target, seed=99)
        else:
            encoded, logits = extract_features(classifier, samples, device)
            encoded = (encoded - evaluator["feature_mean"]) / evaluator["feature_std"]
            predictions = logits.argmax(1)
            mass = torch.bincount(predictions, minlength=10).float() / n_samples
            real_mass = torch.tensor(reference["real_predicted_class_mass"])
            nearest, _ = nearest_neighbor_rms(samples, normalize_batch(dataset.train), device=device)
            feature_nearest, _ = nearest_neighbor_rms(encoded, features["train"], device=device)
            row.update({
                "feature_mmd2": rbf_mmd(encoded, features["test"], evaluator["bandwidth"]),
                "predicted_class_tv": 0.5 * (mass - real_mass).abs().sum().item(),
                "predicted_class_coverage": int((mass > 0).sum()),
                "classifier_confidence": logits.softmax(1).max(1).values.mean().item(),
                "feature_variance": encoded.var(0).mean().item(),
                "nearest_train_pixel_rms": nearest.mean().item(),
                "nearest_train_feature_rms": feature_nearest.mean().item(),
                "near_copy_fraction": (nearest < reference["near_copy_threshold_validation_1percent"]).float().mean().item(),
                "exact_copy_fraction": (nearest < 1e-6).float().mean().item(),
                "out_of_range_fraction": ((samples < -1) | (samples > 1)).float().mean().item(),
            })
        rows.append(row)
        if figures:
            trajectories[str(budget)] = sample(
                model, noise[:16], steps, "fm" if is_fm else "meanflow", solver, True
            ).trajectory.cpu()
    torch.save({"noise": noise.cpu(), "samples": samples_by_nfe,
                "trajectories": trajectories, "evaluation_seed": 123456}, output_dir / "samples.pt")
    write_json(output_dir / "metrics.json", rows)
    _csv(output_dir / "metrics.csv", rows)
    if config["dataset"] == "gmm":
        reliability, reliability_points = toy_reliability(model, dataset, count=min(64, n_samples))
        write_json(output_dir / "reliability.json", reliability)
        write_json(output_dir / "reliability_points.json", reliability_points)
    if figures:
        from .plotting import plot_run
        plot_run(output_dir, config, dataset, samples_by_nfe, trajectories, model)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--nfe", type=int, nargs="+", default=[1, 2, 4, 8, 16, 64])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--solver", choices=["euler", "heun"], default="euler")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    rows = evaluate(args.checkpoint, args.out, args.samples, args.nfe, args.device,
                    args.evaluator, not args.no_figures, args.solver)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
