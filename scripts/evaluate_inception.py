"""Evaluate EMA generators using pinned Inception features and held-out-test FID.

Example: PYTHONPATH=src OPENBLAS_NUM_THREADS=4 python scripts/evaluate_inception.py
The default protocol is 10K generated versus 10K official test images, not FID-50K.
"""

import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from shortcuts import flow as flow_implementation
from shortcuts import models as model_implementation
from shortcuts.flow import sample
from shortcuts.inception_fid import (
    DETECTOR_SHA256,
    IMPLEMENTATION_SHA256,
    covariance_root,
    extract_detector_features,
    fid_from_moments,
    load_detector,
    moments,
)
from shortcuts.models import build_model
from shortcuts.runtime import load_checkpoint, resolve_device, save_checkpoint, write_json
from shortcuts.study_validation import validate_study_rows
from shortcuts.train import load_dataset

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GENERATOR_SOURCE_SHA256 = {
    "flow.py": hashlib.sha256(Path(flow_implementation.__file__).read_bytes()).hexdigest(),
    "models.py": hashlib.sha256(Path(model_implementation.__file__).read_bytes()).hexdigest(),
}


def reference_stats(dataset, detector, folder, count, device, batch_size):
    count = min(count, len(dataset.test))
    identity = {
        "dataset": dataset.metadata["dataset"], "count": count,
        "source": dataset.metadata.get("source_sha256", dataset.metadata.get("archive_md5")),
        "detector_sha256": DETECTOR_SHA256, "split": "official_test",
        "feature_implementation_sha256": IMPLEMENTATION_SHA256,
        "image_protocol": "uint8; grayscale repeated to RGB; detector-native resize",
    }
    path = folder / f"{identity['dataset']}_test_{count}.pt"
    if path.exists():
        cached = load_checkpoint(path)
        if cached["identity"] != identity:
            raise ValueError(f"Inception reference cache identity changed: {path}")
        return cached
    encoded = extract_detector_features(detector, dataset.test[:count], device, batch_size)
    mean, covariance = moments(encoded)
    reference = {"identity": identity, "mean": torch.from_numpy(mean),
                 "covariance": torch.from_numpy(covariance),
                 "root": torch.from_numpy(covariance_root(covariance))}
    folder.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, reference)
    print("Prepared held-out Inception reference:", identity, flush=True)
    return reference


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path, output, cache_folder, detector, samples,
                        reference_count, nfes, device, batch_size):
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    if checkpoint["step"] != config["steps"]:
        raise ValueError(f"Incomplete model cannot enter the FID comparison: {checkpoint_path}")
    if config["dataset"] not in {"cifar10", "fashion_mnist"}:
        raise ValueError("This protocol is for CIFAR-10 and Fashion-MNIST")
    dataset = load_dataset(config)
    if checkpoint["dataset_metadata"] != dataset.metadata:
        raise ValueError("FID dataset differs from the checkpoint's dataset")
    output.mkdir(parents=True, exist_ok=True)
    reference = reference_stats(dataset, detector, cache_folder, reference_count, device, batch_size)
    protocol = {
        "dataset": config["dataset"], "method": config["method"], "seed": config["seed"],
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "training_step": checkpoint["step"], "generated_count": samples,
        "reference": reference["identity"], "nfe": list(nfes), "batch_size": batch_size,
        "noise_seed": 123456, "device": str(device), "torch": str(torch.__version__),
        "sampling_parameters": "EMA", "solver": "Euler",
        "generated_image_protocol": "clip(x*127.5+128,0,255), truncate to uint8; repeat grayscale",
        "covariance": "population, float64", "not_paper_fid50k": True,
        "evaluation_source_sha256": {"driver": SCRIPT_SHA256, "metric": IMPLEMENTATION_SHA256},
        "generator_source_sha256": GENERATOR_SOURCE_SHA256,
    }
    protocol_path = output / "inception_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError(f"FID protocol changed; use another output directory: {output}")
    write_json(protocol_path, protocol)
    result_path = output / "inception_fid.json"
    rows = json.loads(result_path.read_text()) if result_path.exists() else []
    complete = {row["nfe"] for row in rows}
    if complete == set(nfes):
        return rows
    model = build_model(config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["ema"])
    generator = torch.Generator(device=device).manual_seed(123456)
    noise = torch.randn(samples, *dataset.test.shape[1:], generator=generator, device=device)
    noise_digest = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
    is_fm = config["method"] == "fm"
    for budget in nfes:
        if budget in complete:
            continue
        features, sampling_seconds, outside, pixel_count = [], 0.0, 0, 0
        for block in noise.split(batch_size):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            generated = sample(model, block, budget, "fm" if is_fm else "meanflow")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            sampling_seconds += time.perf_counter() - started
            values = generated.samples
            outside += int(((values < -1) | (values > 1)).sum())
            pixel_count += values.numel()
            features.append(extract_detector_features(detector, values, device, batch_size))
        encoded = np.concatenate(features)
        mean, covariance = moments(encoded)
        score = fid_from_moments(reference["mean"].numpy(), reference["covariance"].numpy(),
                                 mean, covariance, reference["root"].numpy())
        row = {
            "dataset": config["dataset"], "method": config["method"], "seed": config["seed"],
            "training_step": checkpoint["step"], "nfe": budget,
            "fid_official_test": score, "generated_count": samples,
            "reference_count": reference["identity"]["count"],
            "sampling_seconds": sampling_seconds, "noise_sha256": noise_digest,
            "out_of_range_pixel_fraction": outside / pixel_count,
            "detector_sha256": DETECTOR_SHA256,
        }
        # Sufficient statistics make the reported FID independently recomputable
        # without rerunning the generator or storing every 2048-D feature vector.
        save_checkpoint(output / f"inception_moments_nfe_{budget}.pt", {
            "mean": torch.from_numpy(mean), "covariance": torch.from_numpy(covariance),
            "row": row, "protocol": protocol,
        })
        rows.append(row)
        write_json(result_path, rows)
        print("Completed held-out FID:", row, flush=True)
    return rows


def summarize(root, complete=False):
    groups = defaultdict(list)
    protocols, noise_digests = {}, {}
    measured = []
    for path in sorted(root.glob("*/*/seed_*/evaluation/inception_fid.json")):
        protocol = json.loads((path.parent / "inception_protocol.json").read_text())
        # A study must not silently combine results produced by different
        # feature implementations, quantization, reference data or samplers.
        common = {key: value for key, value in protocol.items()
                  if key not in {"method", "seed", "checkpoint_sha256", "nfe"}}
        dataset = protocol["dataset"]
        if dataset in protocols and protocols[dataset] != common:
            raise ValueError(f"Inconsistent FID evaluation protocol: {path}")
        protocols[dataset] = common
        for row in json.loads(path.read_text()):
            if any(row[key] != protocol[key] for key in (
                    "dataset", "method", "seed", "training_step", "generated_count")):
                raise ValueError(f"FID result differs from its protocol: {path}")
            if row["nfe"] not in protocol["nfe"] or row["reference_count"] != protocol["reference"]["count"]:
                raise ValueError(f"FID sample counts or NFE differ from the protocol: {path}")
            if dataset in noise_digests and noise_digests[dataset] != row["noise_sha256"]:
                raise ValueError(f"FID evaluation noise is not paired: {path}")
            noise_digests[dataset] = row["noise_sha256"]
            groups[(row["dataset"], row["method"], row["nfe"])].append(row)
            measured.append(row)
    manifest_path = root / "gpu_study_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        validate_study_rows(measured, manifest, manifest["inception_fid_plan"]["nfe"],
                            complete=complete)
    output = []
    for (dataset, method, nfe), rows in sorted(groups.items()):
        if len({row["seed"] for row in rows}) != len(rows):
            raise ValueError("Duplicate training seed in FID aggregation")
        for key in ["generated_count", "reference_count", "detector_sha256", "training_step"]:
            if len({row[key] for row in rows}) != 1:
                raise ValueError(f"Inconsistent FID protocols: {key}")
        scores = [row["fid_official_test"] for row in rows]
        output.append({"dataset": dataset, "method": method, "nfe": nfe, "runs": len(rows),
                       "generated_count": rows[0]["generated_count"],
                       "reference_count": rows[0]["reference_count"],
                       "fid_mean": statistics.mean(scores),
                       "fid_std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                       "sampling_seconds_mean": statistics.mean(row["sampling_seconds"] for row in rows)})
    if output:
        write_json(root / "inception_summary.json", output)
        with (root / "inception_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/baselines"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--reference-count", type=int, default=10000)
    parser.add_argument("--nfe", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", type=Path, default=Path("data/metrics/inception-2015-12-05.pt"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.reference_count) < 2 or args.batch_size < 1 or min(args.nfe) < 1:
        parser.error("Need at least two samples, positive NFE and positive batch size")
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    detector = load_detector(args.weights, device, args.download)
    paths = [args.checkpoint] if args.checkpoint else sorted(args.root.glob("*/*/seed_*/checkpoint.pt"))
    if not paths:
        raise FileNotFoundError("No image checkpoints found")
    if args.out and not args.checkpoint:
        parser.error("--out requires one --checkpoint")
    for path in paths:
        evaluate_checkpoint(path, args.out or path.parent / "evaluation", args.root / "fid_reference",
                            detector, args.samples, args.reference_count, args.nfe, device, args.batch_size)
    if not args.out:
        summarize(args.root, complete=True)


if __name__ == "__main__":
    main()
