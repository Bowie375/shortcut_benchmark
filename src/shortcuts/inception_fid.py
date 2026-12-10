"""Inception FID with an explicitly pinned published detector and image protocol.

Detector reference: NVIDIA StyleGAN2-ADA's frechet_inception_distance.py.
The SHA below records the exact official HTTPS artifact used in this study.
Dataset/sample counts and reference split still define a separate FID protocol.
"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

DETECTOR_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"
DETECTOR_SHA256 = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"
# Capture the code that was imported, rather than later filesystem edits during
# a long evaluation process. Cached statistics must not cross implementations.
IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def image_bytes(images: torch.Tensor) -> torch.Tensor:
    """Use the detector's uint8 domain; quantization is part of this FID protocol.

    Unlike raw task-feature metrics, Inception FID clips to valid image bytes.
    A one-channel image is repeated across RGB, without changing its pixels.
    """
    if images.is_floating_point() and not torch.isfinite(images).all():
        raise ValueError("Inception images must contain only finite pixels")
    values = images if images.dtype == torch.uint8 else (images * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    return values.repeat(1, 3, 1, 1) if values.shape[1] == 1 else values


def load_detector(path: str | Path, device="cuda", download: bool = False):
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; enable detector download explicitly")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(DETECTOR_URL, timeout=30) as source, partial.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != DETECTOR_SHA256:
            raise ValueError("Inception detector checksum mismatch")
        partial.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DETECTOR_SHA256:
        raise ValueError("Inception detector checksum mismatch")
    return torch.jit.load(str(path), map_location=device).eval()


@torch.no_grad()
def extract_detector_features(detector, images: torch.Tensor, device="cuda", batch_size=64):
    features = []
    for block in images.split(batch_size):
        features.append(detector(image_bytes(block.to(device)), return_features=True).cpu().numpy())
    return np.concatenate(features)


def moments(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Population covariance, matching the published detector evaluation code."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or len(features) < 2 or not np.isfinite(features).all():
        raise ValueError("Feature moments require at least two finite feature vectors")
    mean = features.mean(0)
    centered = features - mean
    covariance = centered.T @ centered / len(features)
    return mean, (covariance + covariance.T) / 2


def covariance_root(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, vectors = np.linalg.eigh(covariance)
    return (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T


def fid_from_moments(
    mean_a: np.ndarray, cov_a: np.ndarray, mean_b: np.ndarray, cov_b: np.ndarray,
    root_a: np.ndarray | None = None,
) -> float:
    """Stable PSD form of the Gaussian Wasserstein distance in float64.

    Eigenvalues of sqrt(Ca) Cb sqrt(Ca) equal those used by sqrt(Ca Cb),
    avoiding a complex non-symmetric matrix square root for singular estimates.
    """
    mean_a, cov_a, mean_b, cov_b = [np.asarray(x, dtype=np.float64)
                                   for x in (mean_a, cov_a, mean_b, cov_b)]
    if (mean_a.ndim != 1 or mean_b.shape != mean_a.shape
            or cov_a.shape != (len(mean_a), len(mean_a)) or cov_b.shape != cov_a.shape):
        raise ValueError("Incompatible FID feature dimensions")
    if not all(np.isfinite(x).all() for x in (mean_a, cov_a, mean_b, cov_b)):
        raise ValueError("FID moments must be finite")
    root = covariance_root(cov_a) if root_a is None else root_a
    product = root @ cov_b @ root
    spectrum = np.linalg.eigvalsh((product + product.T) / 2)
    value = (np.square(mean_a - mean_b).sum() + np.trace(cov_a) + np.trace(cov_b)
             - 2 * np.sqrt(np.maximum(spectrum, 0)).sum())
    return float(max(value, 0.0))
