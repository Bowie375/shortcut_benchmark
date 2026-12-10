"""Freeze, train and evaluate a self-contained baseline comparison.

Run prepare from the project root. It archives the numerical source and this
driver. Run train/evaluate from that source_snapshot, with its directory first
on PYTHONPATH; the guard prevents accidental use of changing workspace code.
"""

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shortcuts.flow import sample
from shortcuts.inception_fid import image_bytes, load_detector
from shortcuts.models import build_model
from shortcuts.runtime import load_checkpoint, resolve_device, save_checkpoint, write_json
from shortcuts.train import train

METHODS = ["fm", "meanflow", "progressive", "adaptive", "meanflow_original_time",
           "meanflow_reference", "shortcut", "alphaflow", "imf"]
NFES = [1, 4, 16, 64]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def condition_config(base, method, seed, steps=None):
    config = copy.deepcopy(base)
    config.update(method=method, seed=seed)
    if steps is not None:
        config["steps"] = steps
    if method == "meanflow_reference":
        config.update(optimizer="adam", learning_rate=0.0006,
                      betas=[0.9, 0.999], weight_decay=0.0,
                      ema_decay=0.99995, warmup_steps=10000,
                      gradient_clip=None, loss_power=0.75)
    elif method == "shortcut":
        config.update(optimizer="adamw", learning_rate=0.0001,
                      betas=[0.9, 0.999], weight_decay=0.1,
                      ema_decay=0.999, warmup_steps=0,
                      gradient_clip=None, loss_power=0.0)
        config["model"]["time_conditioning"] = "shortcut"
    elif method in {"alphaflow", "imf"}:
        config.update(optimizer="adam", learning_rate=0.0001,
                      betas=[0.9, 0.95], weight_decay=0.0,
                      ema_decay=0.9999, warmup_steps=0,
                      gradient_clip=None, loss_power=1.0,
                      diagonal_fraction=0.5)
    return config


def build_conditions(config_paths, seeds, steps=None, methods=None):
    conditions = []
    for path in config_paths:
        base = json.loads(Path(path).read_text())
        if base["dataset"] not in {"cifar10", "fashion_mnist"}:
            raise ValueError("The baseline comparison requires official image datasets")
        for method in methods or METHODS:
            for seed in seeds:
                conditions.append(condition_config(base, method, seed, steps))
    return conditions


def run_directory(root, config):
    return Path(root) / config["dataset"] / config["method"] / f"seed_{config['seed']}"


def prepare_study(root, config_paths, seeds, steps=None, methods=None):
    root = Path(root).resolve()
    methods = list(methods or METHODS)
    if len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError("Unknown or duplicate methods")
    if not seeds or len(set(seeds)) != len(seeds) or not config_paths:
        raise ValueError("Provide distinct seeds and at least one dataset configuration")
    conditions = build_conditions(config_paths, seeds, steps, methods)
    if len({c["dataset"] for c in conditions}) != len(config_paths):
        raise ValueError("Duplicate dataset configurations in the study matrix")
    if len({c["steps"] for c in conditions}) != 1:
        raise ValueError("Dataset configurations must share an effective training horizon")
    if len({c["batch_size"] for c in conditions}) != 1:
        raise ValueError("Dataset configurations must share a batch size")
    manifest_path = root / "gpu_study_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format_version") != 2:
            raise ValueError("Use the original frozen driver for historical studies")
        if manifest["conditions"] != conditions:
            raise ValueError("Study configuration/matrix changed; use a new result root")
        check_sources(root, manifest)
        return manifest
    root.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    snapshot = root / "source_snapshot"
    files = [(file, Path("shortcuts") / file.name)
             for file in sorted((project / "src/shortcuts").glob("*.py"))]
    files += [(file, Path("shortcuts/assets") / file.name)
              for file in sorted((project / "src/shortcuts/assets").glob("*")) if file.is_file()]
    files += [(project / "scripts/evaluate_inception.py", Path("scripts/evaluate_inception.py")),
              (project / "scripts/analyze_baseline_comparison.py", Path("analyze_baseline_comparison.py")),
              (Path(__file__).resolve(), Path("run_baseline_comparison.py"))]
    hashes = {}
    for source, relative in files:
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("Frozen numerical source differs; use a new result root")
        shutil.copyfile(source, target)
        hashes[str(relative)] = digest(target)
    for config in conditions:
        path = run_directory(root, config) / "config.json"
        if path.exists():
            if json.loads(path.read_text()) != config:
                raise ValueError(f"Existing condition configuration changed: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, config)
    manifest = {
        "format_version": 2, "status": "frozen", "frozen_unix_time": time.time(),
        "datasets": list(dict.fromkeys(c["dataset"] for c in conditions)),
        "methods": methods, "seeds": list(seeds), "conditions": conditions,
        "base_configs": {json.loads(Path(p).read_text())["dataset"]: json.loads(Path(p).read_text())
                         for p in config_paths},
        "steps_each": conditions[0]["steps"], "batch_size": conditions[0]["batch_size"],
        "source_sha256": hashes,
        "reference_source_manifest_sha256": digest(project / "reference_sources/baselines/manifest.json"),
        "inception_fid_plan": {"generated_count": 10000, "reference_count": 10000,
                               "nfe": NFES, "batch_size": 64},
        "scope": "Sampler-only causal control plus reduced-backbone method-recipe comparison",
        "not_full_paper_reproduction": True,
    }
    write_json(manifest_path, manifest)
    return manifest


def check_sources(root, manifest):
    for relative, expected in manifest["source_sha256"].items():
        if digest(Path(root) / "source_snapshot" / relative) != expected:
            raise ValueError(f"Frozen numerical source changed: {relative}")


def validate_training_origin(root, manifest, config, directory):
    expected = {Path(name).name: value for name, value in manifest["source_sha256"].items()
                if Path(name).parent == Path("shortcuts") and Path(name).suffix == ".py"}
    record = json.loads((Path(directory) / "run.json").read_text())
    if record["config"] != config or record["environment"]["source_sha256"] != expected:
        raise ValueError(f"Checkpoint training source/origin differs: {directory}")


def validate_formal_design(root, manifest):
    """Validate the declared matrix and presets without consulting another study."""
    if manifest != json.loads((Path(root) / "gpu_study_manifest.json").read_text()):
        raise ValueError("Declared study design/matrix differs from its frozen manifest")
    if manifest.get("format_version") != 2:
        raise ValueError("Historical study: use its original frozen driver")
    expected = []
    for dataset in manifest["datasets"]:
        base = manifest["base_configs"][dataset]
        for method in manifest["methods"]:
            for seed in manifest["seeds"]:
                expected.append(condition_config(base, method, seed, manifest["steps_each"]))
    if manifest["conditions"] != expected:
        raise ValueError("Study design/matrix or declared recipe config differs")
    cells = {(c["dataset"], c["method"], c["seed"]) for c in expected}
    if len(cells) != len(expected):
        raise ValueError("Duplicate comparison matrix cells")


def validate_cached_evaluation(output, checkpoint):
    output = Path(output)
    result = output / "inception_fid.json"
    moments = list(output.glob("inception_moments_nfe_*.pt"))
    sidecar = output / "inception_protocol.json"
    if not result.exists() and not moments:
        return
    if not sidecar.exists():
        raise ValueError("Cached FID is missing its protocol sidecar")
    protocol = json.loads(sidecar.read_text())
    if protocol["checkpoint_sha256"] != digest(checkpoint):
        raise ValueError("Cached FID checkpoint protocol differs")
    saved = {}
    for path in moments:
        values = load_checkpoint(path)
        if values["protocol"] != protocol:
            raise ValueError(f"Cached moments embedded checkpoint/protocol differs: {path}")
        saved[values["row"]["nfe"]] = values["row"]
    if result.exists():
        for row in json.loads(result.read_text()):
            if saved.get(row["nfe"]) != row:
                raise ValueError("Cached FID row differs from its saved moments")


def completed_checkpoint(path, config):
    state = load_checkpoint(path)
    if state["config"] != config:
        raise ValueError(f"Checkpoint config/identity differs: {path}")
    if state["step"] != config["steps"]:
        raise ValueError(f"Incomplete checkpoint: {path}")
    for field in ["model", "ema"]:
        if not all(torch.isfinite(value).all() for value in state[field].values()):
            raise ValueError(f"Non-finite {field} weights: {path}")
    return state


def train_study(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "gpu_study_manifest.json").read_text())
    check_sources(root, manifest)
    validate_formal_design(root, manifest)
    if Path(train.__code__.co_filename).resolve() != root / "source_snapshot/shortcuts/train.py":
        raise RuntimeError("Train with the frozen source_snapshot on PYTHONPATH")
    with (root / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another baseline controller is already running") from error
        for index, config in enumerate(manifest["conditions"]):
            directory = run_directory(root, config)
            path = directory / "checkpoint.pt"
            if path.exists():
                validate_training_origin(root, manifest, config, directory)
                saved = load_checkpoint(path)
                if saved["config"] != config:
                    raise ValueError(f"Existing condition config differs: {path}")
                if saved["step"] == config["steps"]:
                    completed_checkpoint(path, config)
                    print("Reused complete condition:", directory, flush=True)
                    continue
            write_json(root / "execution_state.json", {
                "pid": os.getpid(), "phase": "training", "condition_index": index,
                "conditions": len(manifest["conditions"]), "active": config,
            })
            print("Training baseline:", directory, flush=True)
            train(config, directory, resume=path if path.exists() else None)
            validate_training_origin(root, manifest, config, directory)
            completed_checkpoint(path, config)
            print("Completed baseline:", directory, flush=True)
        write_json(root / "execution_state.json", {
            "pid": os.getpid(), "phase": "training_complete",
            "completed": len(manifest["conditions"]),
        })


def validate_sampler_protocols(first, second):
    keys = ["noise_seed", "batch_size", "sampling_parameters", "solver",
            "generated_count", "generated_image_protocol", "covariance", "reference"]
    if any(first[key] != second[key] for key in keys):
        raise ValueError("Sampler comparison evaluation protocol differs")
    if ("torch" in first and "torch" in second and first["torch"] != second["torch"]):
        raise ValueError("Sampler comparison torch protocol differs")


@torch.no_grad()
def save_sample_grids(path, output, device, sample_count=10000):
    state = load_checkpoint(path)
    config = state["config"]
    model = build_model(config["model"]).to(device).eval()
    model.load_state_dict(state["ema"])
    channels = config["model"]["channels"]
    side = 32 if config["dataset"] == "cifar10" else 28
    generator = torch.Generator(device=device).manual_seed(123456)
    all_noise = torch.randn(sample_count, channels, side, side, generator=generator, device=device)
    prefix = all_noise[:64]
    saved = {"noise": prefix.cpu(), "samples": {}, "uncurated": True}
    for nfe in NFES:
        values = sample(model, prefix, nfe, method="fm" if config["method"] == "fm" else "meanflow").samples
        saved["samples"][nfe] = values.cpu()
        encoded = image_bytes(values).permute(0, 2, 3, 1).cpu().numpy()
        grid = np.concatenate([
            np.concatenate(list(encoded[start:start+8]), axis=1)
            for start in range(0, len(encoded), 8)
        ], axis=0)
        Image.fromarray(grid).resize((1024, 1024), Image.Resampling.NEAREST).save(
            output / f"samples_nfe_{nfe}.png"
        )
    save_checkpoint(output / "uncurated_samples.pt", saved)


def evaluate_study(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "gpu_study_manifest.json").read_text())
    check_sources(root, manifest)
    validate_formal_design(root, manifest)
    if Path(train.__code__.co_filename).resolve() != root / "source_snapshot/shortcuts/train.py":
        raise RuntimeError("Evaluate with the frozen source_snapshot on PYTHONPATH")
    driver_path = root / "source_snapshot/scripts/evaluate_inception.py"
    spec = importlib.util.spec_from_file_location("frozen_inception_driver", driver_path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    device = resolve_device("cuda")
    torch.set_num_threads(4)
    detector = load_detector(Path("data/metrics/inception-2015-12-05.pt"), device)
    for config in manifest["conditions"]:
        directory = run_directory(root, config)
        path, output = directory / "checkpoint.pt", directory / "evaluation"
        validate_training_origin(root, manifest, config, directory)
        completed_checkpoint(path, config)
        validate_cached_evaluation(output, path)
        driver.evaluate_checkpoint(path, output, root / "fid_reference", detector,
                                   10000, 10000, NFES, device, 64)
        validate_cached_evaluation(output, path)
        save_sample_grids(path, output, device)
    driver.summarize(root, complete=True)
    write_json(root / "execution_state.json", {
        "pid": os.getpid(), "phase": "evaluation_complete",
        "training_conditions": len(manifest["conditions"]),
        "fid_conditions": len(manifest["conditions"]) * len(NFES),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/baselines"))
    parser.add_argument("--configs", type=Path, nargs="+",
                        default=[Path("configs/cifar10.json"), Path("configs/fashion_mnist.json")])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--phase", choices=["prepare", "train", "evaluate"], default="prepare")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare_study(args.root, args.configs, args.seeds, args.steps, args.methods)
        print("Frozen comparison:", args.root)
    elif args.phase == "train":
        train_study(args.root)
    else:
        evaluate_study(args.root)


if __name__ == "__main__":
    main()
