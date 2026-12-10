"""Flow matching and MeanFlow mathematics.

Time 0 is data and time 1 is Gaussian noise. The network predicts a velocity
averaged over [r, t]; generation therefore SUBTRACTS (t-r) times that velocity.
This convention follows Geng et al., https://arxiv.org/abs/2505.13447.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _broadcast(time: Tensor, state: Tensor) -> Tensor:
    return time.reshape(-1, *([1] * (state.ndim - 1)))


def interpolate(data: Tensor, noise: Tensor, t: Tensor) -> Tensor:
    """Sample q(z_t|data) directly, without simulating the forward ODE."""
    time = _broadcast(t, data)
    return (1 - time) * data + time * noise


def meanflow_target(
    model: nn.Module, state: Tensor, r: Tensor, t: Tensor, velocity: Tensor
) -> Tensor:
    """Compute u_target = v - (t-r) (v . grad_z u + partial_t u).

    The earlier time r is held FIXED in this derivative. In particular, a network
    internally embedding h=t-r must still differentiate that embedding through t.
    Stop-gradient makes this first-order parameter optimization, not backpropagation
    through a network-generated target. A separate prediction forward retains grads.
    """
    with torch.no_grad():
        _, total_derivative = torch.func.jvp(
            model,
            (state, r, t),
            (velocity, torch.zeros_like(r), torch.ones_like(t)),
        )
        return (velocity - _broadcast(t - r, state) * total_derivative).detach()


def meanflow_loss(
    model: nn.Module,
    data: Tensor,
    noise: Tensor,
    r: Tensor,
    t: Tensor,
    loss_power: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """MeanFlow regression; diagonal r=t examples are ordinary FM supervision.

    loss_power is the optional stopped inverse-error weighting from MeanFlow.
    p=0 gives standard MSE; p=0.5 behaves like a robust pseudo-Huber objective.
    Normalizing per dimension makes the declared setting comparable across datasets.
    """
    state = interpolate(data, noise, t)
    velocity = noise - data
    prediction = model(state, r, t)
    # FM-only batches avoid the JVP cost altogether.
    target = velocity.detach() if torch.equal(r, t) else meanflow_target(
        model, state, r, t, velocity
    )
    errors = (prediction - target).square().flatten(1).mean(1)
    weights = (errors.detach() + 1e-3).pow(-loss_power)
    return (weights * errors).mean(), {"mse": errors.detach()}


@dataclass
class SampleResult:
    samples: Tensor
    trajectory: Tensor | None
    nfe: int


@torch.no_grad()
def sample(
    model: nn.Module,
    noise: Tensor,
    steps: int,
    method: str = "meanflow",
    solver: str = "euler",
    return_trajectory: bool = False,
) -> SampleResult:
    """Generate by integrating backward from noise, recording actual model calls.

    Heun applies only to instantaneous FM, not to an average-velocity field.
    Quantitative outputs remain unclipped; display code may clip a copy.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if method not in {"fm", "meanflow"} or solver not in {"euler", "heun"}:
        raise ValueError("unknown method or solver")
    if method != "fm" and solver != "euler":
        raise ValueError("Heun is an instantaneous-velocity FM solver")
    state = noise.clone()
    states = [state.clone()] if return_trajectory else []
    nfe, h = 0, 1.0 / steps
    for index in range(steps):
        t = state.new_full((len(state),), 1 - index * h)
        r = state.new_full((len(state),), max(0.0, 1 - (index + 1) * h))
        velocity = model(state, t if method == "fm" else r, t)
        nfe += 1
        predicted = state - h * velocity
        if solver == "heun":
            next_velocity = model(predicted, r, r)
            nfe += 1
            state = state - 0.5 * h * (velocity + next_velocity)
        else:
            state = predicted
        if return_trajectory:
            states.append(state.clone())
    trajectory = torch.stack(states) if return_trajectory else None
    return SampleResult(state, trajectory, nfe)


@torch.no_grad()
def composition_defect(model: nn.Module, state: Tensor, r: Tensor, t: Tensor) -> Tensor:
    """Normalized disagreement of a direct backward jump and two half-jumps.

    Returns one value per state, in squared velocity units. This is a consistency
    diagnostic, not an error bound: an incorrect constant field also has zero defect.
    """
    midpoint = (r + t) / 2
    gap = _broadcast(t - r, state)
    direct = state - gap * model(state, r, t)
    middle = state - 0.5 * gap * model(state, midpoint, t)
    chained = middle - 0.5 * gap * model(middle, r, midpoint)
    difference = (direct - chained).square().flatten(1).mean(1)
    return difference / (t - r).square().clamp_min(1e-12)
