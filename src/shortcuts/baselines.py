"""Published baseline math and native time samplers.

Time zero is data and time one is noise. Reference implementations and their
commit hashes are archived in reference_sources/baselines/manifest.json.
"""

import math

import torch
from torch import Tensor, nn

from .flow import _broadcast, interpolate, meanflow_target

BASELINE_METHODS = {
    "meanflow_original_time", "meanflow_reference", "shortcut", "alphaflow", "imf",
}


def sample_meanflow_times(
    batch_size: int, generator: torch.Generator, device: str | torch.device,
    diagonal_fraction: float = 0.25,
) -> tuple[Tensor, Tensor]:
    """Original CIFAR v0: ordered logit-normal(-2,2), then Bernoulli diagonal.

    Keep the ordered terminal time for diagonal rows. A separate time generator
    prevents a sampler change from changing the image/noise training stream.
    This matches the author's sample_two_timesteps_t_r_v0 on equal RNG draws.
    """
    first = torch.sigmoid(torch.randn(batch_size, generator=generator, device=device) * 2 - 2)
    second = torch.sigmoid(torch.randn(batch_size, generator=generator, device=device) * 2 - 2)
    t, r = torch.maximum(first, second), torch.minimum(first, second)
    diagonal = torch.rand(batch_size, generator=generator, device=device) < diagonal_fraction
    return torch.where(diagonal, t, r), t


def sample_imf_times(
    batch_size: int, generator: torch.Generator, device: str | torch.device,
) -> tuple[Tensor, Tensor]:
    """Released iMF: ordered logit-normal(-0.4,1), first half diagonal."""
    first = torch.sigmoid(torch.randn(batch_size, generator=generator, device=device) - 0.4)
    second = torch.sigmoid(torch.randn(batch_size, generator=generator, device=device) - 0.4)
    t, r = torch.maximum(first, second), torch.minimum(first, second)
    r[:batch_size // 2] = t[:batch_size // 2]
    return r, t


def sample_alphaflow_times(
    batch_size: int, generator: torch.Generator, device: str | torch.device,
) -> tuple[Tensor, Tensor]:
    """Unconditional B/2 recipe: independent FM times, ordered interval times."""
    diagonal_count = batch_size // 2
    interval_count = batch_size - diagonal_count
    diagonal = torch.sigmoid(
        torch.randn(diagonal_count, generator=generator, device=device) - 0.4
    )
    first = torch.sigmoid(torch.randn(interval_count, generator=generator, device=device) - 0.4)
    second = torch.sigmoid(torch.randn(interval_count, generator=generator, device=device) - 0.4)
    return (torch.cat([diagonal, torch.minimum(first, second)]),
            torch.cat([diagonal, torch.maximum(first, second)]))


def sample_shortcut_times(
    batch_size: int, generator: torch.Generator, device: str | torch.device,
) -> tuple[Tensor, Tensor]:
    """Author's dyadic grid, with paper's quarter-batch bootstrap allocation.

    First rows are bootstrap queries. The remaining FM rows query the finest
    1/128 step embedding, as in the released code, rather than a separate zero
    embedding. Sampling is converted from noise-at-zero to our reversed clock.
    """
    count = batch_size // 4
    indices = torch.arange(6, -1, -1, device=device).repeat_interleave(count // 7)
    indices = torch.cat([indices, torch.zeros(count - len(indices), device=device)])
    sections = torch.pow(2.0, indices)
    forward_time = torch.floor(
        torch.rand(count, generator=generator, device=device) * sections
    ) / sections
    t_bootstrap = 1 - forward_time
    r_bootstrap = t_bootstrap - 1 / sections
    t_fm = 1 - torch.randint(
        128, (batch_size - count,), generator=generator, device=device
    ).float() / 128
    return torch.cat([r_bootstrap, t_fm - 1 / 128]), torch.cat([t_bootstrap, t_fm])


def alpha_at_step(step: int, total_steps: int) -> float:
    """Author's sigmoid schedule normalized to the declared training horizon."""
    raw = 1 - 1 / (1 + math.exp(-25 * (step / total_steps - 0.5)))
    if raw < 0.005:
        return 0.0
    if raw > 0.995:
        return 1.0
    return raw


def _adaptive_loss(residual: Tensor, power: float, epsilon: float, reduction="sum", scale=1.0):
    squared = residual.square().flatten(1)
    error = squared.sum(1) if reduction == "sum" else squared.mean(1)
    weight = scale * (error.detach() + epsilon).pow(-power)
    return (weight * error).mean(), {"mse": squared.mean(1).detach()}


def meanflow_reference_loss(
    model: nn.Module, data: Tensor, noise: Tensor, r: Tensor, t: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Original CIFAR loss: summed error, p=.75, c=.001, stopped JVP target."""
    state, velocity = interpolate(data, noise, t), noise - data
    prediction = model(state, r, t)
    target = meanflow_target(model, state, r, t, velocity)
    return _adaptive_loss(prediction - target, 0.75, 0.001)


def imf_loss(
    model: nn.Module, data: Tensor, noise: Tensor, r: Tensor, t: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Published iMF boundary variant: predicted tangent, no auxiliary v-head.

    The output is still the average field u. Only the training compound V uses
    an extra diagonal prediction. Parameters do not receive JVP-path gradients.
    Released iMF's summed weighting uses p=1 and c=.01.
    """
    state, velocity = interpolate(data, noise, t), noise - data
    prediction = model(state, r, t)
    with torch.no_grad():
        marginal_estimate = model(state, t, t)
        _, derivative = torch.func.jvp(
            model, (state, r, t),
            (marginal_estimate, torch.zeros_like(r), torch.ones_like(t)),
        )
    compound = prediction + _broadcast(t - r, state) * derivative
    return _adaptive_loss(compound - velocity, 1.0, 0.01)


@torch.no_grad()
def shortcut_target(teacher: nn.Module, state: Tensor, r: Tensor, t: Tensor) -> Tensor:
    """Two sequential EMA half steps, with both clamps from the author's code."""
    midpoint = (r + t) / 2
    half_gap = _broadcast((t - r) / 2, state)
    first = teacher(state, midpoint, t)
    middle_state = (state - half_gap * first).clamp(-4, 4)
    second = teacher(middle_state, r, midpoint)
    return ((first + second) / 2).clamp(-4, 4)


def shortcut_loss(
    model: nn.Module, teacher: nn.Module, data: Tensor, noise: Tensor,
    r: Tensor, t: Tensor, bootstrap_noise: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Native bootstrap/FM batch layout and residual-noise interpolation.

    The released code uses first bootstrap_count endpoint images for bootstrap,
    then first B-bootstrap_count endpoint images for FM (endpoint reuse). Keep
    that choice explicit rather than silently changing the reference recipe.
    """
    count = len(bootstrap_noise)
    paired_data = torch.cat([data[:count], data[:len(data) - count]])
    paired_noise = torch.cat([bootstrap_noise, noise[:len(data) - count]])
    forward_time = _broadcast(1 - t, paired_data)
    state = ((1 - (1 - 1e-5) * forward_time) * paired_noise
             + forward_time * paired_data)
    target = (1 - 1e-5) * paired_noise - paired_data
    if count:
        target[:count] = shortcut_target(teacher, state[:count], r[:count], t[:count])
    prediction = model(state, r, t)
    return _adaptive_loss(prediction - target, 0.0, 0.001, reduction="mean")


def alphaflow_loss(
    model: nn.Module, data: Tensor, noise: Tensor, r: Tensor, t: Tensor, alpha: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Official practical AlphaFlow objective, including its discrete alpha weight.

    Do not multiply this practical weighting by the theoretical 1/alpha loss
    prefactor a second time. At alpha=0 use the continuous MeanFlow JVP branch.
    """
    state, velocity = interpolate(data, noise, t), noise - data
    prediction = model(state, r, t)
    with torch.no_grad():
        target = velocity.clone()
        # The author constructs these multipliers in the default float dtype.
        scale = torch.ones(len(t), device=t.device)
        if alpha == 0:
            interval = ~torch.isclose(r, t)
            if interval.any():
                target[interval] = meanflow_target(
                    model, state[interval], r[interval], t[interval], velocity[interval]
                )
        else:
            interval = r != t
            if interval.any():
                start, end = r[interval], t[interval]
                values, vc = state[interval], velocity[interval]
                gap = _broadcast(end - start, values)
                dt = alpha * gap
                intermediate = values - dt * vc
                if alpha == 1:
                    following = torch.zeros_like(values)
                else:
                    following = model(intermediate, start, end - alpha * (end - start))
                remaining = _broadcast(end, values) - dt - _broadcast(start, values)
                target[interval] = ((dt * vc + remaining * following) / gap).clamp(-4, 4)
                scale[interval] = alpha
    return _adaptive_loss(prediction - target, 1.0, 0.001, reduction="mean", scale=scale)
