"""Analytic toy data and explicit, reproducible image-data splits."""

import gzip
import hashlib
import json
import math
import pickle
import struct
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
# Checksums published in the dataset's official README.
FASHION_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


class GaussianMixture:
    """Eight continuous modes with unequal weights, not eight point attractors."""

    def __init__(self, radius: float = 2.0, std: float = 0.15):
        angles = torch.arange(8) * (2 * math.pi / 8)
        self.means = radius * torch.stack((angles.cos(), angles.sin()), dim=1)
        self.weights = torch.tensor([0.25, 0.20, 0.15, 0.10, 0.10, 0.08, 0.07, 0.05])
        self.std = std

    def sample(
        self, count: int, generator: torch.Generator, device: str | torch.device = "cpu"
    ) -> Tensor:
        weights = self.weights.to(device)
        indices = torch.multinomial(weights, count, replacement=True, generator=generator)
        noise = torch.randn(count, 2, device=device, generator=generator)
        return self.means.to(device)[indices] + self.std * noise

    def _components(self, state: Tensor, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        centers = (1 - t[:, None, None]) * self.means.to(state)[None]
        variance = (1 - t).square() * self.std ** 2 + t.square()
        delta = state[:, None] - centers
        log_components = (
            self.weights.to(state).log()[None]
            - delta.square().sum(-1) / (2 * variance[:, None])
            - (2 * math.pi * variance[:, None]).log()
        )
        return delta, variance, log_components

    def log_prob(self, state: Tensor, t: Tensor) -> Tensor:
        """Exact noisy-data density at every t, including the standard-normal prior."""
        return torch.logsumexp(self._components(state, t)[2], dim=1)

    def velocity(self, state: Tensor, t: Tensor) -> Tensor:
        """Exact E[epsilon-data | z_t], from Gaussian conditioning in each component."""
        delta, variance, log_components = self._components(state, t)
        coefficient = (t - (1 - t) * self.std ** 2) / variance
        fields = -self.means.to(state)[None] + coefficient[:, None, None] * delta
        return (log_components.softmax(1)[:, :, None] * fields).sum(1)

    @torch.no_grad()
    def reference_map(self, state: Tensor, r: Tensor, t: Tensor, steps: int = 128) -> Tensor:
        """RK4 reference; it approximates the known field rather than any learned model."""
        state = state.clone()
        dt = (r - t) / steps
        for index in range(steps):
            time = t + index * dt
            k1 = self.velocity(state, time)
            k2 = self.velocity(state + dt[:, None] * k1 / 2, time + dt / 2)
            k3 = self.velocity(state + dt[:, None] * k2 / 2, time + dt / 2)
            k4 = self.velocity(state + dt[:, None] * k3, time + dt)
            state = state + dt[:, None] * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return state


@dataclass
class DatasetSplits:
    train: Tensor
    validation: Tensor
    test: Tensor
    train_labels: Tensor
    validation_labels: Tensor
    test_labels: Tensor
    metadata: dict


def _stratified_indices(labels: np.ndarray, split_seed: int, test_fraction: float) -> dict:
    rng = np.random.default_rng(split_seed)
    groups = {name: [] for name in ("train", "validation", "test")}
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train_end = round((0.85 - test_fraction) * len(indices))
        validation_end = round((1 - test_fraction) * len(indices))
        for name, values in zip(groups, np.split(indices, [train_end, validation_end])):
            groups[name].extend(values.tolist())
    return {name: rng.permutation(indices).tolist() for name, indices in groups.items()}


def load_digits(split_seed: int = 2026) -> DatasetSplits:
    """Load the bundled UCI/scikit-learn 1797-image subset with a new declared split.

    These 8x8 images are a CPU experiment, not MNIST or CIFAR-10. Attribution and
    provenance accompany the compressed original pixel data in assets/README.md.
    """
    path = Path(__file__).parent / "assets" / "digits.csv.gz"
    with gzip.open(path, "rt") as stream:
        rows = np.loadtxt(stream, delimiter=",")
    data = torch.from_numpy(rows[:, :64].astype(np.float32)).reshape(-1, 1, 8, 8) / 8 - 1
    labels = torch.from_numpy(rows[:, 64].astype(np.int64))
    indices = _stratified_indices(labels.numpy(), split_seed, 0.15)
    metadata = {
        "dataset": "uci_digits_8x8", "split_seed": split_seed,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "indices": indices, "normalization": "pixel/8-1",
    }
    return DatasetSplits(
        **{name: data[values] for name, values in indices.items()},
        **{name + "_labels": labels[values] for name, values in indices.items()},
        metadata=metadata,
    )


def load_cifar10(
    root: str | Path, download: bool = False, split_seed: int = 2026
) -> DatasetSplits:
    """Read official checksum-verified batches without extracting archive paths.

    Downloads are opt-in. Pickle decoding is restricted to this exact official
    archive, verified before any deserialization. Training/test identities remain
    the official ones; 5,000 stratified training examples become validation data.
    """
    root = Path(root)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        if not download:
            raise FileNotFoundError(
                f"Missing {archive}. Enable --download or place the official archive there."
            )
        root.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(CIFAR_URL, timeout=30) as source, partial.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        partial.replace(archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != CIFAR_MD5:
        raise ValueError(f"CIFAR archive checksum mismatch: expected {CIFAR_MD5}, got {digest}")
    arrays, label_arrays = [], []
    with tarfile.open(archive, "r:gz") as bundle:
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            with bundle.extractfile(f"cifar-10-batches-py/{name}") as stream:
                batch = pickle.load(stream, encoding="bytes")
            arrays.append(torch.from_numpy(batch[b"data"].copy()).reshape(-1, 3, 32, 32))
            label_arrays.append(torch.tensor(batch[b"labels"], dtype=torch.long))
    train_data, train_labels = torch.cat(arrays[:5]), torch.cat(label_arrays[:5])
    rng = np.random.default_rng(split_seed)
    train_indices, validation_indices = [], []
    for label in range(10):
        indices = rng.permutation(torch.where(train_labels == label)[0].numpy())
        validation_indices.extend(indices[:500].tolist())
        train_indices.extend(indices[500:].tolist())
    # Downstream feature calibration uses bounded prefixes. Mix classes after
    # stratified allocation so those prefixes represent the whole distribution.
    train_indices = rng.permutation(train_indices).tolist()
    validation_indices = rng.permutation(validation_indices).tolist()
    return DatasetSplits(
        train_data[train_indices], train_data[validation_indices], arrays[-1],
        train_labels[train_indices], train_labels[validation_indices], label_arrays[-1],
        {"dataset": "cifar10", "split_seed": split_seed, "archive_md5": digest,
         "normalization": "uint8/127.5-1 on each batch",
         "indices": {"train": train_indices, "validation": validation_indices,
                     "test": list(range(10000))}},
    )


def _read_fashion_idx(path: Path, images: bool) -> Tensor:
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    header_size = 16 if images else 8
    if len(payload) < header_size:
        raise ValueError(f"Truncated IDX header: {path}")
    magic, count = struct.unpack(">II", payload[:8])
    if magic != (2051 if images else 2049) or count == 0:
        raise ValueError(f"Invalid IDX header: {path}")
    if images and struct.unpack(">II", payload[8:16]) != (28, 28):
        raise ValueError(f"Expected 28x28 IDX images: {path}")
    if len(payload) != header_size + count * (784 if images else 1):
        raise ValueError(f"IDX payload length differs from header: {path}")
    values = torch.from_numpy(np.frombuffer(payload, dtype=np.uint8, offset=header_size).copy())
    return values.reshape(count, 1, 28, 28) if images else values.long()


def load_fashion_mnist(
    root: str | Path, download: bool = False, split_seed: int = 2026,
) -> DatasetSplits:
    """Read verified official IDX files; reserve 10% of training for validation.

    The official test set is retained in its original order. Pixels stay uint8
    until batching, just as for CIFAR. Downloaded partial files are checksum-
    verified before becoming the canonical local dataset files.
    """
    folder = Path(root) / "fashion_mnist"
    arrays, hashes = {}, {}
    for name, expected in FASHION_MD5.items():
        path = folder / name
        missing = not path.exists()
        candidate = path.with_suffix(path.suffix + ".part") if missing else path
        if missing:
            if not download:
                raise FileNotFoundError(f"Missing {path}. Enable --download to obtain Fashion-MNIST.")
            folder.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(FASHION_URL + name, timeout=30) as source, candidate.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        contents = candidate.read_bytes()
        if hashlib.md5(contents).hexdigest() != expected:
            raise ValueError(f"Fashion-MNIST checksum mismatch: {name}")
        hashes[name] = hashlib.sha256(contents).hexdigest()
        if missing:
            candidate.replace(path)
        arrays[name] = _read_fashion_idx(path, images="images" in name)
    images = arrays["train-images-idx3-ubyte.gz"]
    labels = arrays["train-labels-idx1-ubyte.gz"]
    test = arrays["t10k-images-idx3-ubyte.gz"]
    test_labels = arrays["t10k-labels-idx1-ubyte.gz"]
    if len(images) != len(labels) or len(test) != len(test_labels):
        raise ValueError("Fashion-MNIST image and label counts differ")
    rng = np.random.default_rng(split_seed)
    train_indices, validation_indices = [], []
    for label in np.unique(labels.numpy()):
        indices = rng.permutation(torch.where(labels == label)[0].numpy())
        validation_count = round(0.1 * len(indices))
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())
    train_indices = rng.permutation(train_indices).tolist()
    validation_indices = rng.permutation(validation_indices).tolist()
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return DatasetSplits(
        images[train_indices], images[validation_indices], test,
        labels[train_indices], labels[validation_indices], test_labels,
        {"dataset": "fashion_mnist", "split_seed": split_seed,
         "source_sha256": fingerprint, "file_sha256": hashes,
         "normalization": "uint8/127.5-1 on each batch",
         "indices": {"train": train_indices, "validation": validation_indices,
                     "test": list(range(len(test)))}},
    )


def normalize_batch(data: Tensor) -> Tensor:
    return data.float() / 127.5 - 1 if data.dtype == torch.uint8 else data.float()
