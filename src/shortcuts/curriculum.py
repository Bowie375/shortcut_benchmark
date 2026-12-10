"""Controlled interval sampling, including an experimental readiness curriculum."""

import torch
from torch import Tensor

from .baselines import BASELINE_METHODS

GAP_BOUNDS = torch.tensor([1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0])


class GapCurriculum:
    """Change temporal-gap exposure without looking at final test samples.

    Progressive weights follow the short-to-long principle of Kim et al. (2026),
    using their linear gap weighting evaluated at each bin's midpoint. This is a
    controlled adaptation, not a reproduction of their full ImageNet recipe.

    Adaptive promotes a bin after repeated probes show diagonal MSE improvement
    AND small composition disagreement relative to the initial velocity-error scale.
    Zero-initialized fields have zero defect, so defect alone never establishes
    readiness. This remains a heuristic, and its actual reliability is evaluated.
    """

    def __init__(
        self, method: str, patience: int = 2, exploration: float = 0.2,
        fit_ratio: float = 0.85, defect_ratio: float = 0.08,
    ):
        self.method = method
        self.patience = patience
        self.exploration = exploration
        self.fit_ratio = fit_ratio
        self.defect_ratio = defect_ratio
        self.level = 0
        self.ready_count = 0
        self.reference_error = None
        self.diagonal_error = None
        self.defects = None
        self.probe_count = 0

    def probabilities(self, step: int, total_steps: int) -> Tensor:
        if self.method in {"fm", "meanflow"} | BASELINE_METHODS:
            return torch.ones(5) / 5
        if self.method == "progressive":
            progress = min(1.0, step / total_steps)
            # For a uniform draw in [bound/2,bound], E[gap]=0.75*bound.
            weights = progress + 2 * (1 - progress) * (1 - 0.75 * GAP_BOUNDS)
            return weights / weights.sum()
        if self.method == "adaptive":
            probabilities = torch.full((5,), self.exploration / 5)
            probabilities[:self.level + 1] += (1 - self.exploration) / (self.level + 1)
            return probabilities
        raise ValueError(f"Unknown curriculum: {self.method}")

    def update(self, diagonal_error: float, defects: list[float]) -> None:
        """Update only from fixed held-out probes, with an EMA to limit noisy changes."""
        self.probe_count += 1
        if self.reference_error is None:
            self.reference_error = max(diagonal_error, 1e-8)
            self.diagonal_error = diagonal_error
            self.defects = list(defects)
            return
        self.diagonal_error = 0.5 * self.diagonal_error + 0.5 * diagonal_error
        self.defects = [0.5 * old + 0.5 * new for old, new in zip(self.defects, defects)]
        if self.method != "adaptive" or self.level == len(GAP_BOUNDS) - 1:
            return
        diagonal_ready = self.diagonal_error <= self.fit_ratio * self.reference_error
        interval_ready = self.defects[self.level] <= self.defect_ratio * self.reference_error
        self.ready_count = self.ready_count + 1 if diagonal_ready and interval_ready else 0
        if self.ready_count >= self.patience:
            self.level += 1
            self.ready_count = 0

    def state_dict(self) -> dict:
        return dict(vars(self))

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update(state)


def sample_times(
    batch_size: int, probabilities: Tensor, diagonal_fraction: float,
    generator: torch.Generator, device: str | torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample continuous valid intervals with the same number of RNG draws per method.

    Diagonal rows anchor instantaneous flow. All time randomness lives in its own
    generator, so different curricula do not change the data/noise training stream.
    """
    bins = torch.multinomial(probabilities.to(device), batch_size, True, generator=generator)
    gap = GAP_BOUNDS.to(device)[bins] * (
        0.5 + 0.5 * torch.rand(batch_size, generator=generator, device=device)
    )
    time_draw = torch.rand(batch_size, generator=generator, device=device)
    t = gap + (1 - gap) * time_draw
    r = t - gap
    diagonal_count = round(batch_size * diagonal_fraction)
    # A random permutation prevents the diagonal rows occupying a special position.
    diagonal = torch.randperm(batch_size, generator=generator, device=device)[:diagonal_count]
    t[diagonal] = time_draw[diagonal]
    r[diagonal] = t[diagonal]
    bins[diagonal] = -1
    return r, t, bins
