import math

import pytest
import torch
from torch import nn

from shortcuts.flow import interpolate, meanflow_loss, meanflow_target, sample
from shortcuts.models import ImageVelocity, MLPVelocity


class AffineField(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.3))

    def forward(self, z, r, t):
        return self.a * z + 0.9 * r[:, None] + 0.7 * t[:, None]


def test_interpolation_preserves_data_and_noise_endpoints():
    data = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    noise = -data
    torch.testing.assert_close(interpolate(data, noise, torch.zeros(2)), data)
    torch.testing.assert_close(interpolate(data, noise, torch.ones(2)), noise)


def test_meanflow_target_includes_spatial_and_time_derivatives_and_holds_r_fixed():
    model = AffineField()
    z = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    velocity = torch.tensor([[1.0, -2.0], [3.0, -4.0]])
    r, t = torch.tensor([0.1, 0.2]), torch.tensor([0.4, 0.8])
    target = meanflow_target(model, z, r, t, velocity)
    expected = velocity - (t - r)[:, None] * (1.3 * velocity + 0.7)
    torch.testing.assert_close(target, expected)
    assert not target.requires_grad


def test_loss_gradient_does_not_backpropagate_through_jvp_target():
    model = AffineField()
    data, noise = torch.tensor([[1.0], [3.0]]), torch.tensor([[4.0], [8.0]])
    r, t = torch.tensor([0.1, 0.2]), torch.tensor([0.4, 0.8])
    z, velocity = interpolate(data, noise, t), noise - data
    expected_target = velocity - (t - r)[:, None] * (1.3 * velocity + 0.7)
    expected_grad = (2 * (model(z, r, t).detach() - expected_target) * z).mean()
    loss, _ = meanflow_loss(model, data, noise, r, t)
    loss.backward()
    torch.testing.assert_close(model.a.grad, expected_grad)


def test_zero_interval_meanflow_equals_velocity_regression():
    model = AffineField()
    data, noise = torch.randn(4, 2), torch.randn(4, 2)
    t = torch.linspace(0, 1, 4)
    expected = (model(interpolate(data, noise, t), t, t) - (noise - data)).square().mean()
    loss, _ = meanflow_loss(model, data, noise, t, t)
    torch.testing.assert_close(loss, expected)


class ConstantField(nn.Module):
    def forward(self, z, r, t):
        return torch.ones_like(z) * 2


@pytest.mark.parametrize("method", ["fm", "meanflow"])
def test_backward_sampling_uses_correct_sign_and_actual_nfe(method):
    noise = torch.tensor([[5.0, 3.0]])
    result = sample(ConstantField(), noise, 4, method=method, return_trajectory=True)
    torch.testing.assert_close(result.samples, noise - 2)
    assert result.nfe == 4
    assert result.trajectory.shape == (5, 1, 2)


def test_heun_converges_on_linear_ode_and_counts_two_evaluations_per_step():
    class LinearField(nn.Module):
        def forward(self, z, r, t):
            return z

    noise = torch.ones(1, 1)
    coarse = sample(LinearField(), noise, 4, method="fm", solver="heun")
    fine = sample(LinearField(), noise, 8, method="fm", solver="heun")
    truth = torch.full_like(noise, math.exp(-1))
    assert coarse.nfe == 8 and fine.nfe == 16
    assert (fine.samples - truth).abs().item() < (coarse.samples - truth).abs().item() / 3


def test_sampling_does_not_clip_quantitative_outputs():
    result = sample(ConstantField(), torch.zeros(1, 1), 1)
    assert result.samples.item() == -2


@pytest.mark.parametrize("shape", [(2,), (1, 8, 8)])
def test_mlp_supports_flat_and_image_inputs_with_parameter_gradients(shape):
    model = MLPVelocity(shape, hidden=32, depth=2)
    data, noise = torch.randn(4, *shape), torch.randn(4, *shape)
    loss, _ = meanflow_loss(model, data, noise, torch.zeros(4), torch.ones(4) * 0.7)
    loss.backward()
    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None) > 0


def test_unet_supports_meanflow_jvp_and_real_parameter_update():
    model = ImageVelocity(channels=3, base=8)
    data, noise = torch.randn(2, 3, 16, 16), torch.randn(2, 3, 16, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(2):
        optimizer.zero_grad()
        loss, _ = meanflow_loss(model, data, noise, torch.zeros(2), torch.ones(2) * 0.6)
        loss.backward()
        assert torch.isfinite(loss)
        optimizer.step()
    assert model(data, torch.zeros(2), torch.ones(2)).shape == data.shape
