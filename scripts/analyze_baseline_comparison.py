"""Validate the complete comparison, recompute FID, and write its supplement.

All measurements belong to the same frozen study. Only the sampler-only
contrast supports attributing a change to the time distribution.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import scipy.linalg

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shortcuts.runtime import load_checkpoint, write_json
from shortcuts.study_validation import validate_study_rows

LABELS = {
    "fm": "FM", "meanflow": "MF project recipe", "progressive": "Progressive",
    "adaptive": "Adaptive", "meanflow_original_time": "MF original times only",
    "meanflow_reference": "MF reference objective", "shortcut": "Shortcut",
    "alphaflow": "AlphaFlow", "imf": "iMF boundary variant",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_fid(mean_a, covariance_a, mean_b, covariance_b):
    """Independent nonsymmetric matrix square root, not the metric's PSD solver."""
    root = scipy.linalg.sqrtm(covariance_a @ covariance_b)
    trace = np.trace(root)
    if abs(trace.imag) > 1e-5:
        raise ValueError("Independent FID square root has a material imaginary trace")
    result = (np.square(mean_a - mean_b).sum()
              + np.trace(covariance_a + covariance_b) - 2 * trace.real)
    if not np.isfinite(result):
        raise ValueError("Non-finite independent FID")
    return float(result)


def sampler_deltas(old_rows, new_rows):
    keys = ("dataset", "seed", "nfe")
    old = {tuple(row[k] for k in keys): row for row in old_rows if row["method"] == "meanflow"}
    new = {tuple(row[k] for k in keys): row
           for row in new_rows if row["method"] == "meanflow_original_time"}
    if not old or old.keys() != new.keys():
        raise ValueError("Missing paired sampler comparison cells")
    pairs, groups = [], defaultdict(list)
    for cell in sorted(old):
        before, after = old[cell], new[cell]
        if before["noise_sha256"] != after["noise_sha256"]:
            raise ValueError("Sampler evaluation noise is not paired")
        pair = {**dict(zip(keys, cell)), "project_sampler_fid": before["fid_official_test"],
                "original_sampler_fid": after["fid_official_test"],
                "original_minus_project": after["fid_official_test"] - before["fid_official_test"]}
        pairs.append(pair)
        groups[(cell[0], cell[2])].append(pair["original_minus_project"])
    summary = []
    for (dataset, nfe), values in sorted(groups.items()):
        summary.append({"dataset": dataset, "nfe": nfe, "runs": len(values),
                        "delta_mean": statistics.mean(values),
                        "delta_std": statistics.stdev(values) if len(values) > 1 else None,
                        "original_wins": sum(value < 0 for value in values),
                        "project_wins": sum(value > 0 for value in values)})
    return summary, pairs


def feature_diversity(covariance, reference_covariance):
    """Generated/real Inception covariance trace; zero detects constant features."""
    denominator = float(np.trace(reference_covariance))
    numerator = float(np.trace(covariance))
    if denominator <= 0 or not np.isfinite(denominator + numerator) or numerator < -1e-9:
        raise ValueError("Invalid feature-diversity covariance trace")
    return max(0.0, numerator) / denominator


def collect_rows(root, manifest, driver):
    rows, protocols = [], {}
    reference_covariances = {}
    for path in sorted(root.glob("*/*/seed_*/evaluation/inception_fid.json")):
        driver.validate_cached_evaluation(path.parent, path.parents[1] / "checkpoint.pt")
        protocol = json.loads((path.parent / "inception_protocol.json").read_text())
        checkpoint = path.parents[1] / "checkpoint.pt"
        if digest(checkpoint) != protocol["checkpoint_sha256"]:
            raise ValueError(f"Evaluated checkpoint changed: {checkpoint}")
        common = {key: value for key, value in protocol.items()
                  if key not in {"method", "seed", "checkpoint_sha256", "nfe"}}
        dataset = protocol["dataset"]
        if dataset not in reference_covariances:
            reference_covariances[dataset] = load_checkpoint(
                root / f"fid_reference/{dataset}_test_{protocol['reference']['count']}.pt"
            )["covariance"].numpy()
        if dataset in protocols and common != protocols[dataset][0]:
            raise ValueError("Inconsistent within-study evaluation protocol")
        protocols[dataset] = (common, protocol)
        for row in json.loads(path.read_text()):
            for key in ["dataset", "method", "seed", "training_step", "generated_count"]:
                if row[key] != protocol[key]:
                    raise ValueError(f"Result identity differs from protocol: {path}")
            if not np.isfinite(row["fid_official_test"]):
                raise ValueError(f"Non-finite FID: {path}")
            plan = manifest["inception_fid_plan"]
            if (row["generated_count"] != plan["generated_count"]
                    or row["reference_count"] != plan["reference_count"]
                    or row["training_step"] != manifest["steps_each"]):
                raise ValueError("Unexpected comparison horizon or evaluation sample count")
            values = load_checkpoint(path.parent / f"inception_moments_nfe_{row['nfe']}.pt")
            ratio = feature_diversity(values["covariance"].numpy(), reference_covariances[dataset])
            rows.append({**row, "source_root": str(root), "feature_covariance_trace_ratio": ratio})
    validate_study_rows(rows, manifest, manifest["inception_fid_plan"]["nfe"], complete=True)
    return rows, {dataset: value[1] for dataset, value in protocols.items()}


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"], row["nfe"])].append(row)
    result = []
    for (dataset, method, nfe), values in sorted(groups.items()):
        scores = [row["fid_official_test"] for row in values]
        result.append({"dataset": dataset, "method": method, "nfe": nfe, "runs": len(scores),
                       "fid_mean": statistics.mean(scores),
                       "fid_std": statistics.stdev(scores) if len(scores) > 1 else None,
                       "feature_covariance_trace_ratio_mean": statistics.mean(
                           row["feature_covariance_trace_ratio"] for row in values),
                       "sampling_seconds_mean": statistics.mean(row["sampling_seconds"] for row in values)})
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_cuda_storage(path):
    tags = []

    def inspect_storage(storage, location):
        tags.append(location)
        return storage

    load_checkpoint(path, device=inspect_storage)
    if not any(tag.startswith("cuda") for tag in tags):
        raise ValueError(f"Expected native CUDA checkpoint storage: {path}")
    return True


def audit_moments(root, rows):
    """Check every new score, saving verified work to make interruption resumable."""
    audit_path = root / "fid_result_audit.json"
    previous = json.loads(audit_path.read_text()) if audit_path.exists() else {"scores": []}
    previous = {(row["dataset"], row["method"], row["seed"], row["nfe"]): row
                for row in previous["scores"]}
    verified = []
    for row in rows:
        dataset, method, seed, nfe = (row[k] for k in ["dataset", "method", "seed", "nfe"])
        path = root / dataset / method / f"seed_{seed}/evaluation/inception_moments_nfe_{nfe}.pt"
        ref_path = root / f"fid_reference/{dataset}_test_{row['reference_count']}.pt"
        identity = {"moments_sha256": digest(path), "reference_sha256": digest(ref_path),
                    "auditor_sha256": digest(__file__), "reported": row["fid_official_test"]}
        cell = (dataset, method, seed, nfe)
        cached = previous.get(cell)
        if cached and all(cached.get(k) == value for k, value in identity.items()):
            record = cached
        else:
            values, reference = load_checkpoint(path), load_checkpoint(ref_path)
            protocol = json.loads((path.parent / "inception_protocol.json").read_text())
            if values["protocol"] != protocol:
                raise ValueError(f"Saved moment protocol differs: {path}")
            if any(values["row"][k] != row[k] for k in values["row"]):
                raise ValueError(f"Saved moment identity differs: {path}")
            score = independent_fid(reference["mean"].numpy(), reference["covariance"].numpy(),
                                    values["mean"].numpy(), values["covariance"].numpy())
            error = abs(score - row["fid_official_test"])
            if error > 1e-6:
                raise ValueError(f"Independent FID differs by {error}: {path}")
            record = {**{k: row[k] for k in ["dataset", "method", "seed", "nfe"]},
                      **identity, "independent_fid": score, "absolute_error": error}
        verified.append(record)
        write_json(audit_path, {"complete": len(verified) == len(rows), "scores": verified,
                               "count": len(verified),
                               "maximum_absolute_error": max(r["absolute_error"] for r in verified),
                               "algorithm": "SciPy sqrtm(C_reference @ C_generated), float64"})
        print(f"Independent FID verified: {dataset}/{method}/{seed}/{nfe}", flush=True)
    return json.loads(audit_path.read_text())


def plot_results(root, summary, deltas):
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    for dataset in sorted({row["dataset"] for row in summary}):
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        for method, label in LABELS.items():
            values = sorted([row for row in summary if row["dataset"] == dataset
                             and row["method"] == method], key=lambda row: row["nfe"])
            if not values:
                continue
            ax.errorbar([row["nfe"] for row in values], [row["fid_mean"] for row in values],
                        yerr=[row["fid_std"] for row in values] if values[0]["runs"] > 1 else None,
                        label=label, marker="o", capsize=3)
        ax.set(xscale="log", xlabel="Network evaluations (NFE)",
               ylabel="FID (lower is better)", title=dataset)
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.legend(fontsize=9, ncol=2)
        ax.grid(alpha=0.2)
        fig.savefig(figures / f"{dataset}_fid.png", dpi=170)
        plt.close(fig)
    if not deltas:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    datasets = sorted({row["dataset"] for row in deltas})
    for index, dataset in enumerate(datasets):
        offset = (index - (len(datasets) - 1) / 2) * 0.2
        values = [row for row in deltas if row["dataset"] == dataset]
        ax.errorbar(np.arange(len(values)) + offset, [row["delta_mean"] for row in values],
                    yerr=[row["delta_std"] for row in values] if values[0]["runs"] > 1 else None,
                    marker="o", capsize=4, label=dataset)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(range(4), ["1", "4", "16", "64"])
    ax.set(xlabel="NFE", ylabel="FID(original times) - FID(project times)",
           title=("Sampler-only paired differences; error bars: sample SD across seeds"
                  if deltas[0]["runs"] > 1 else "Sampler-only paired differences; single seed"))
    ax.legend()
    fig.savefig(figures / "sampler_deltas.png", dpi=170)
    plt.close(fig)


def write_report(root, summary, deltas, audit, checkpoints, manifest):
    plan = manifest["inception_fid_plan"]
    nfes = plan["nfe"]
    lines = ["# Baseline comparison", "",
             f"Completed {len(checkpoints)} training runs, {manifest['steps_each']} updates "
             f"each, batch {manifest['batch_size']}, seeds {manifest['seeds']}.", "",
             f"FID uses {plan['generated_count']} generated versus {plan['reference_count']} "
             "official test images, EMA parameters, paired noise and Euler sampling.", "",
             "These are reduced-backbone method recipes, not full-paper reproductions. "
             "iMF uses the published boundary variant without an auxiliary head or CFG. "
             "Different optimizers and EMA rates prevent attributing recipe rankings "
             "to the objective alone.", ""]
    if deltas:
        lines += ["## Sampler-only paired differences", "",
                  "Original-time FID minus project-time FID: positive favors project "
                  "sampling, negative favors original sampling. Mean ± sample SD across "
                  "paired training seeds; this is not a significance test.", "",
                  "| Dataset | NFE | Paired delta | Original wins / runs |",
                  "| --- | ---: | ---: | ---: |"]
        for row in deltas:
            estimate = f"{row['delta_mean']:+.3f}"
            if row["runs"] > 1:
                estimate += f" ± {row['delta_std']:.3f}"
            lines.append(f"| {row['dataset']} | {row['nfe']} | {estimate} | "
                         f"{row['original_wins']} / {row['runs']} |")
        lines += ["", "![Sampler comparison](figures/sampler_deltas.png)", ""]
    for dataset in manifest["datasets"]:
        lines += [f"## {dataset}", "",
                  "| Method | " + " | ".join(f"NFE {n}" for n in nfes) + " |",
                  "| --- | " + " | ".join("---:" for _ in nfes) + " |"]
        for method in manifest["methods"]:
            values = {row["nfe"]: row for row in summary
                      if row["dataset"] == dataset and row["method"] == method}
            entries = [
                f"{values[n]['fid_mean']:.2f} ± {values[n]['fid_std']:.2f}"
                if values[n]["runs"] > 1 else f"{values[n]['fid_mean']:.2f}"
                for n in nfes
            ]
            lines.append("| " + " | ".join([LABELS[method], *entries]) + " |")
        lines += ["", f"![{dataset} FID](figures/{dataset}_fid.png)", ""]
    lines += ["## Verification and diagnostics", "",
              "A single seed provides only a point estimate; its sample standard "
              "deviation is unavailable (null/empty in JSON/CSV), not zero.", "",
              f"All {audit['count']} FIDs independently match SciPy matrix-square-root "
              f"recomputation; maximum absolute difference {audit['maximum_absolute_error']:.3g}.", "",
              "The per-seed and aggregate CSVs retain feature covariance-trace ratios "
              "(generated/reference), out-of-range pixel fractions and sampling seconds. "
              "Zero feature variance detects constant features; a ratio near one is "
              "not proof of semantic coverage. Checkpoint audit records include device "
              "and training seconds. Equal updates do not mean equal training compute.", "",
              "All checkpoints passed configuration, source-origin, final-step and "
              "finite model/EMA checks; CUDA-trained checkpoints also passed native "
              "CUDA-storage validation.", "",
              "Files: comparison_rows.csv, comparison_summary.csv, checkpoint_audit.json, "
              "fid_result_audit.json and per-condition evaluation grids/moments.", ""]
    (root / "comparison_report.md").write_text("\n".join(lines))


def analyze(root):
    root = root.resolve()
    manifest = json.loads((root / "gpu_study_manifest.json").read_text())
    frozen_driver = root / "source_snapshot/run_baseline_comparison.py"
    spec = importlib.util.spec_from_file_location("frozen_baseline_driver", frozen_driver)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.check_sources(root, manifest)
    driver.validate_formal_design(root, manifest)
    new, _ = collect_rows(root, manifest, driver)
    audit = audit_moments(root, new)
    checkpoints = []
    for config in manifest["conditions"]:
        path = driver.run_directory(root, config) / "checkpoint.pt"
        driver.validate_training_origin(root, manifest, config, path.parent)
        state = driver.completed_checkpoint(path, config)
        cuda = state["device"].startswith("cuda")
        if cuda:
            check_cuda_storage(path)
        checkpoints.append({"dataset": config["dataset"], "method": config["method"],
                            "seed": config["seed"], "steps": state["step"],
                            "checkpoint_sha256": digest(path), "device": state["device"],
                            "cuda_tensor_storage": cuda,
                            "parameters": sum(value.numel() for value in state["model"].values()),
                            **state["timing"]})
    write_json(root / "checkpoint_audit.json", checkpoints)
    all_rows = new
    summary = aggregate(all_rows)
    deltas, pairs = (sampler_deltas(new, new)
                     if {"meanflow", "meanflow_original_time"} <= set(manifest["methods"])
                     else ([], []))
    write_json(root / "comparison_rows.json", all_rows)
    write_json(root / "comparison_summary.json", summary)
    write_json(root / "sampler_paired_deltas.json", pairs)
    write_json(root / "sampler_delta_summary.json", deltas)
    for filename, rows in [("comparison_rows.csv", all_rows), ("comparison_summary.csv", summary),
                           ("sampler_paired_deltas.csv", pairs), ("sampler_delta_summary.csv", deltas)]:
        if rows:
            write_csv(root / filename, rows)
    plot_results(root, summary, deltas)
    write_report(root, summary, deltas, audit, checkpoints, manifest)
    write_json(root / "final_manifest.json", {
        "phase": "complete", "training_runs": len(checkpoints),
        "fid_measurements": len(new),
        "paired_sampler_contrasts": len(pairs), "audit_complete": audit["complete"],
        "study_manifest_sha256": digest(root / "gpu_study_manifest.json"),
        "report_sha256": digest(root / "comparison_report.md"),
    })
    print("Completed comparison and independent audit:", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/baselines"))
    args = parser.parse_args()
    analyze(args.root)
