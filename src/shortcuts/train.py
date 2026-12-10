"""Reproducible training CLI: python -m shortcuts.train --config ... --out ..."""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .baselines import (
    BASELINE_METHODS,
    alpha_at_step,
    alphaflow_loss,
    imf_loss,
    meanflow_reference_loss,
    sample_alphaflow_times,
    sample_imf_times,
    sample_meanflow_times,
    sample_shortcut_times,
    shortcut_loss,
)
from .curriculum import GAP_BOUNDS, GapCurriculum, sample_times
from .data import GaussianMixture, load_cifar10, load_digits, load_fashion_mnist, normalize_batch
from .flow import composition_defect, interpolate, meanflow_loss
from .models import build_model
from .runtime import (
    capture_rng,
    environment_manifest,
    load_checkpoint,
    resolve_device,
    restore_rng,
    save_checkpoint,
    write_json,
)


def load_dataset(config: dict):
    if config["dataset"] == "gmm":
        return GaussianMixture()
    if config["dataset"] == "digits":
        return load_digits(config.get("split_seed", 2026))
    if config["dataset"] == "cifar10":
        return load_cifar10(
            config.get("data_root", "data"), config.get("download", False),
            config.get("split_seed", 2026),
        )
    if config["dataset"] == "fashion_mnist":
        return load_fashion_mnist(
            config.get("data_root", "data"), config.get("download", False),
            config.get("split_seed", 2026),
        )
    raise ValueError(f"Unknown dataset: {config['dataset']}")


def draw_batch(dataset, count: int, generator: torch.Generator, device, split="train"):
    if isinstance(dataset, GaussianMixture):
        return dataset.sample(count, generator, device)
    values = getattr(dataset, split)
    indices = torch.randint(len(values), (count,), generator=generator, device=device).cpu()
    return normalize_batch(values[indices].to(device))


def make_probes(dataset, config: dict, device) -> dict:
    """A fixed independent stream shared across methods and training seeds."""
    generator = torch.Generator(device=device).manual_seed(config.get("split_seed", 2026) + 10000)
    count = config.get("probe_size", 128)
    data = draw_batch(dataset, count, generator, device, "validation")
    noise = torch.randn(data.shape, generator=generator, device=device)
    # Avoid endpoint-only probes; the field must work throughout the trajectory.
    times = 0.05 + 0.9 * torch.rand(count, generator=generator, device=device)
    intervals = []
    for bound in GAP_BOUNDS:
        gap = 0.75 * bound.item()
        end = gap + (1 - gap) * torch.rand(count, generator=generator, device=device)
        intervals.append((end - gap, end))
    return {"data": data, "noise": noise, "time": times, "intervals": intervals}


@torch.no_grad()
def probe_model(model, probes: dict) -> dict:
    was_training = model.training
    model.eval()
    data, noise, t = probes["data"], probes["noise"], probes["time"]
    state = interpolate(data, noise, t)
    error = (model(state, t, t) - (noise - data)).square().mean().item()
    defects = [
        composition_defect(model, interpolate(data, noise, end), start, end).mean().item()
        for start, end in probes["intervals"]
    ]
    model.train(was_training)
    return {"diagonal_mse": error, "defects": defects}


def train(
    config: dict, output_dir: str | Path, resume: str | Path | None = None,
    stop_after: int | None = None,
) -> Path:
    """Train up to the declared horizon; stop_after permits a resumable short segment.

    A resume preserves the original horizon, optimizer, EMA, curriculum, and both
    training RNGs. Changing probe frequency for a fixed method cannot change its
    training inputs. Adaptive differences arise through the declared curriculum.
    """
    config = copy.deepcopy(config)
    if (config["method"] == "shortcut"
            and config["model"].get("time_conditioning") != "shortcut"):
        raise ValueError("Shortcut requires model.time_conditioning='shortcut'")
    device = resolve_device(config.get("device", "cpu"))
    torch.set_num_threads(config.get("threads", 1))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not resume and (output_dir / "checkpoint.pt").exists():
        raise FileExistsError(f"{output_dir} already has a checkpoint; use --resume or a new directory")
    dataset = load_dataset(config)
    model = build_model(config["model"]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer_type = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[
        config.get("optimizer", "adamw")
    ]
    optimizer = optimizer_type(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.0001),
        betas=tuple(config.get("betas", (0.9, 0.99))),
    )
    curriculum = GapCurriculum(config["method"], **config.get("curriculum", {}))
    data_rng = torch.Generator(device=device).manual_seed(config["seed"] + 100)
    time_rng = torch.Generator(device=device).manual_seed(config["seed"] + 200)
    probes = make_probes(dataset, config, device)
    metadata = ({"dataset": "analytic_gmm", "std": dataset.std,
                 "means": dataset.means.tolist(), "weights": dataset.weights.tolist()}
                if isinstance(dataset, GaussianMixture) else dataset.metadata)
    timing = {"training_seconds": 0.0, "probe_seconds": 0.0, "checkpoint_seconds": 0.0}
    first_step, total_steps = 0, config["steps"]
    if resume:
        # Let optimizer.load_state_dict move parameter states to their device.
        # Mapping every tensor to CUDA also moves non-capturable Adam's CPU step
        # scalars, changing its numerical update path after a GPU resume.
        checkpoint = load_checkpoint(resume)
        if checkpoint["config"] != config:
            raise ValueError("Resume must use the original configuration and training horizon")
        if checkpoint["device"] != str(device):
            raise ValueError("Exact resume requires the same device backend; evaluation can use another")
        if stop_after is not None and stop_after < checkpoint["step"]:
            raise ValueError("stop_after cannot precede the loaded checkpoint step")
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        curriculum.load_state_dict(checkpoint["curriculum"])
        timing = checkpoint["timing"]
        first_step = checkpoint["step"]
        restore_rng(checkpoint["rng"], data_rng, time_rng)
        history_path = output_dir / "history.jsonl"
        if history_path.exists():
            lines = history_path.read_text().splitlines(keepends=True)
            records = []
            for index, line in enumerate(lines):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    # A crash may tear only the last append while leaving the
                    # atomic checkpoint intact. Interior corruption is an error.
                    if index == len(lines) - 1 and not line.endswith("\n"):
                        break
                    raise
            partial_history = history_path.with_suffix(".jsonl.tmp")
            partial_history.write_text("".join(
                json.dumps(record, allow_nan=False) + "\n"
                for record in records if record["step"] <= first_step
            ))
            partial_history.replace(history_path)
    else:
        write_json(output_dir / "run.json", {
            "config": config, "environment": environment_manifest(),
            "dataset": metadata, "parameters": sum(p.numel() for p in model.parameters()),
            "progressive_baseline": "published-inspired gap sampling, not full ImageNet reproduction",
        })
    checkpoint_path = output_dir / "checkpoint.pt"

    def save(step):
        started = time.perf_counter()
        save_checkpoint(checkpoint_path, {
            "format_version": 1, "step": step, "device": str(device), "config": config,
            "model": model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "curriculum": curriculum.state_dict(),
            "rng": capture_rng(data_rng, time_rng), "timing": timing,
            "dataset_metadata": metadata,
        })
        timing["checkpoint_seconds"] += time.perf_counter() - started

    def log(stream, record):
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()

    def run_probe(stream, step):
        started = time.perf_counter()
        metrics = probe_model(model, probes)
        curriculum.update(metrics["diagonal_mse"], metrics["defects"])
        timing["probe_seconds"] += time.perf_counter() - started
        log(stream, {"type": "probe", "step": step, "source": "validation", **metrics,
                     "level": curriculum.level,
                     "probabilities": curriculum.probabilities(step, total_steps).tolist()})

    final_step = min(total_steps, stop_after) if stop_after is not None else total_steps
    step = first_step
    with (output_dir / "history.jsonl").open("a" if resume else "w") as history:
        if not resume:
            run_probe(history, 0)
            save(0)
        try:
            for step in range(first_step + 1, final_step + 1):
                started = time.perf_counter()
                data = draw_batch(dataset, config["batch_size"], data_rng, device)
                noise = torch.randn(data.shape, generator=data_rng, device=device)
                probabilities = curriculum.probabilities(step - 1, total_steps)
                diagonal_fraction = 1.0 if config["method"] == "fm" else config.get("diagonal_fraction", 0.25)
                if config["method"] in {"meanflow_original_time", "meanflow_reference"}:
                    r, t = sample_meanflow_times(len(data), time_rng, device, diagonal_fraction)
                elif config["method"] == "shortcut":
                    r, t = sample_shortcut_times(len(data), time_rng, device)
                elif config["method"] == "alphaflow":
                    r, t = sample_alphaflow_times(len(data), time_rng, device)
                elif config["method"] == "imf":
                    r, t = sample_imf_times(len(data), time_rng, device)
                else:
                    r, t, _ = sample_times(len(data), probabilities, diagonal_fraction, time_rng, device)
                if config.get("warmup_steps", 0):
                    rate = config["learning_rate"] * min(1.0, step / config["warmup_steps"])
                    for group in optimizer.param_groups:
                        group["lr"] = rate
                optimizer.zero_grad(set_to_none=True)
                if config["method"] == "meanflow_reference":
                    loss, diagnostics = meanflow_reference_loss(model, data, noise, r, t)
                elif config["method"] == "imf":
                    loss, diagnostics = imf_loss(model, data, noise, r, t)
                elif config["method"] == "alphaflow":
                    loss, diagnostics = alphaflow_loss(
                        model, data, noise, r, t, alpha_at_step(step - 1, total_steps)
                    )
                elif config["method"] == "shortcut":
                    bootstrap_noise = torch.randn(
                        len(data) // 4, *data.shape[1:], generator=data_rng, device=device
                    )
                    loss, diagnostics = shortcut_loss(model, ema, data, noise, r, t, bootstrap_noise)
                else:
                    loss, diagnostics = meanflow_loss(
                        model, data, noise, r, t,
                        0.0 if config["method"] == "fm" else config.get("loss_power", 0.0),
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                loss.backward()
                clip = config.get("gradient_clip", 1.0)
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf") if clip is None else clip
                )
                optimizer.step()
                with torch.no_grad():
                    decay = config.get("ema_decay", 0.99)
                    for averaged, current in zip(ema.parameters(), model.parameters()):
                        averaged.lerp_(current, 1 - decay)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timing["training_seconds"] += time.perf_counter() - started
                if step % config.get("log_interval", 100) == 0 or step == final_step:
                    extra = ({"alpha": alpha_at_step(step - 1, total_steps)}
                             if config["method"] == "alphaflow" else {})
                    log(history, {"type": "train", "step": step, "loss": loss.item(),
                                  "mse": diagnostics["mse"].mean().item(),
                                  "gradient_norm": gradient_norm.item(), **timing, **extra})
                if step % config.get("probe_interval", 200) == 0:
                    run_probe(history, step)
                if step % config.get("checkpoint_interval", 1000) == 0:
                    save(step)
        except KeyboardInterrupt:
            # An interrupted batch may already have consumed RNG or partly updated
            # parameters. Keep the last atomic COMPLETED checkpoint, not this state.
            print(f"Interrupted; resume the last consistent checkpoint: {checkpoint_path}")
            raise
        if (final_step == total_steps and final_step > first_step
                and final_step % config.get("probe_interval", 200) != 0):
            run_probe(history, final_step)
    save(final_step)
    write_json(output_dir / "training_summary.json", {
        "method": config["method"], "dataset": config["dataset"], "seed": config["seed"],
        "step": final_step, "complete": final_step == total_steps,
        "curriculum": curriculum.state_dict(), **timing,
    })
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--method", choices=sorted(
        {"fm", "meanflow", "progressive", "adaptive"} | BASELINE_METHODS
    ))
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not args.config and not args.resume:
        parser.error("--config or --resume is required")
    config = (json.loads(args.config.read_text()) if args.config else load_checkpoint(args.resume)["config"])
    for name in ["method", "device", "seed", "steps"]:
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.download:
        config["download"] = True
    path = train(config, args.out, args.resume, args.stop_after)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
