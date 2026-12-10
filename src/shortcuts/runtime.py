"""Small runtime helpers for explicit devices, atomic outputs and safe checkpoints."""

import hashlib
import importlib.metadata
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this session. Check nvidia-smi and /dev/nvidia*; "
            "use --device cpu explicitly for the bounded CPU experiments."
        )
    return device


def write_json(path: str | Path, value: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    # Checkpoints contain tensors and primitive containers, never pickled modules.
    return torch.load(path, map_location=device, weights_only=True)


def save_checkpoint(path: Path, state: dict) -> None:
    partial = path.with_suffix(".tmp")
    torch.save(state, partial)
    partial.replace(path)


def capture_rng(data_rng: torch.Generator, time_rng: torch.Generator) -> dict:
    numpy_state = np.random.get_state()
    return {
        "data": data_rng.get_state(), "time": time_rng.get_state(),
        "torch": torch.get_rng_state(), "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
    }


def restore_rng(state: dict, data_rng: torch.Generator, time_rng: torch.Generator) -> None:
    data_rng.set_state(state["data"].cpu())
    time_rng.set_state(state["time"].cpu())
    torch.set_rng_state(state["torch"].cpu())
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))


def environment_manifest() -> dict:
    versions = {}
    for name in ["torch", "numpy", "scipy", "matplotlib", "Pillow", "pytest", "ruff"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source = Path(__file__).parent
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions, "torch_cuda_build": torch.version.cuda,
        "nvidia_device_present": Path("/dev/nvidia0").exists(),
        "cpu_count": os.cpu_count(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(source.glob("*.py"))},
    }
