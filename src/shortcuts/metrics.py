"""Distribution diagnostics; no clipping and no assumption that consistency is truth."""

import numpy as np
import torch
from torch import Tensor


@torch.no_grad()
def rbf_mmd(x: Tensor, y: Tensor, bandwidth: float, block_size: int = 256) -> float:
    """Unbiased MMD squared with a three-bandwidth RBF kernel, in bounded memory.

    A finite-sample unbiased estimate can be negative and is deliberately not
    clamped. Bandwidth is calibrated on validation data, never the final test set.
    """
    if min(len(x), len(y)) < 2 or bandwidth <= 0:
        raise ValueError("MMD requires at least two samples per set and a positive bandwidth")
    x, y = x.double(), y.double()

    def kernel_sum(a, b, same):
        total = 0.0
        for i in range(0, len(a), block_size):
            for j in range(0, len(b), block_size):
                squared = torch.cdist(a[i:i + block_size], b[j:j + block_size]).square()
                kernel = sum((-squared / (2 * (bandwidth * scale) ** 2)).exp()
                             for scale in (0.5, 1.0, 2.0)) / 3
                if same and i == j:
                    kernel.fill_diagonal_(0)
                total += kernel.sum().item()
        return total

    return (kernel_sum(x, x, True) / (len(x) * (len(x) - 1))
            + kernel_sum(y, y, True) / (len(y) * (len(y) - 1))
            - 2 * kernel_sum(x, y, False) / (len(x) * len(y)))


@torch.no_grad()
def sliced_wasserstein(x: Tensor, y: Tensor, seed: int = 0, projections: int = 128) -> float:
    """Average one-dimensional Wasserstein-1 over fixed random projections."""
    generator = torch.Generator().manual_seed(seed)
    directions = torch.randn(x.shape[1], projections, generator=generator)
    directions /= directions.norm(dim=0, keepdim=True)
    quantiles = np.linspace(0, 1, min(len(x), len(y), 2048))
    projected_x = (x.cpu() @ directions).numpy()
    projected_y = (y.cpu() @ directions).numpy()
    return float(np.abs(np.quantile(projected_x, quantiles, axis=0)
                        - np.quantile(projected_y, quantiles, axis=0)).mean())


@torch.no_grad()
def mode_metrics(samples: Tensor, mixture) -> dict:
    distances = torch.cdist(samples.cpu(), mixture.means)
    closest, assignment = distances.min(1)
    mass = torch.bincount(assignment, minlength=len(mixture.means)).float() / len(samples)
    return {
        "mode_mass_tv": 0.5 * (mass - mixture.weights).abs().sum().item(),
        "mode_coverage": int((mass > 0).sum()),
        "in_mode_fraction": (closest <= 3 * mixture.std).float().mean().item(),
        "mode_mass": mass.tolist(),
    }


@torch.no_grad()
def nearest_neighbor_rms(
    x: Tensor, reference: Tensor, block_size: int = 256, device=None,
) -> tuple[Tensor, Tensor]:
    """Float64 search on the chosen device; RMS and indices return on CPU."""
    search_device = torch.device(device) if device is not None else x.device
    dtype = x.dtype
    x = x.flatten(1)
    distances, indices = [], []
    search_reference = reference.flatten(1).to(device=search_device, dtype=torch.float64)
    for block in x.split(block_size):
        # Float32's squared-norm subtraction can round nearby images to zero.
        # Select in double precision, then measure the chosen residual directly.
        block = block.to(device=search_device, dtype=torch.float64)
        index = torch.cdist(block, search_reference).argmin(1)
        residual = block - search_reference[index]
        distances.append(residual.square().mean(1).sqrt().to(dtype).cpu())
        indices.append(index.cpu())
    return torch.cat(distances), torch.cat(indices)


@torch.no_grad()
def median_bandwidth(features: Tensor) -> float:
    distances = torch.pdist(features[:512].float())
    return max(distances.median().item(), 1e-6)
