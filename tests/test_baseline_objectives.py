"""Check published targets/gradients, not similarities of generated pictures."""

import ast
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import torch
from torch import nn

from shortcuts.flow import interpolate

ROOT = Path(__file__).parents[1]


class AffineField(nn.Module):
    def __init__(self, a=1.3):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(a, dtype=torch.float64))

    def forward(self, z, r, t):
        shape = (-1,) + (1,) * (z.ndim - 1)
        return self.a * z + 0.9 * r.reshape(shape) + 0.7 * t.reshape(shape)


class AttrDict(dict):
    __getattr__ = dict.__getitem__


def source_methods(path, class_name, names, namespace):
    parsed = ast.parse(path.read_text())
    cls = next(node for node in parsed.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def jax_reference(request):
    python = os.environ.get("SHORTCUTS_JAX_PYTHON", sys.executable)
    probe = subprocess.run([str(python), "-c", "import jax"], capture_output=True)
    if probe.returncode:
        pytest.skip("Optional CPU JAX reference dependencies are not installed")
    result = subprocess.run(
        [str(python), str(Path(__file__).with_name("jax_baseline_reference.py"))],
        input=json.dumps(request), capture_output=True, text=True, check=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
             "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"},
    )
    return json.loads(result.stdout)


def test_reference_meanflow_loss_and_gradient_match_author_function():
    from shortcuts.baselines import meanflow_reference_loss

    data = torch.tensor([[[[1.0, 2.0]]], [[[3.0, -1.0]]]], dtype=torch.float64)
    r = torch.tensor([0.2, 0.4], dtype=torch.float64)
    t = torch.tensor([0.7, 0.8], dtype=torch.float64)
    ours, reference = AffineField(), AffineField()

    class NativeNet(nn.Module):
        def forward(self, state, times, augment):
            end, gap = times
            return reference(state, end - gap, end)

    source = ROOT / "reference_sources/baselines/meanflow/meanflow/models/meanflow.py"
    method = source_methods(source, "MeanFlow", {"forward_with_loss"}, {
        "torch": torch,
        "sample_two_timesteps": lambda args, num_samples, device: (t.clone(), r.clone()),
    })["forward_with_loss"]
    wrapper = SimpleNamespace(net=NativeNet(),
                              args=SimpleNamespace(norm_p=0.75, norm_eps=0.001))
    with torch.random.fork_rng():
        torch.manual_seed(18)
        noise = torch.randn_like(data)
        torch.manual_seed(18)
        expected = method(wrapper, data, None)
    actual, _ = meanflow_reference_loss(ours, data, noise, r, t)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ours.a.grad, reference.a.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.2, 1.0])
def test_alphaflow_full_official_forward_loss_and_gradient_parity(alpha):
    from shortcuts.baselines import alphaflow_loss

    source = ROOT / "reference_sources/baselines/alphaflow/src/training/loss.py"
    methods = source_methods(source, "AlphaFlowLoss", {
        "forward", "_compute_mean_velocity_c", "_compute_mean_velocity_d",
    }, {"torch": torch, "jvp": torch.autograd.functional.jvp, "Optional": Optional,
        "LossPhase": SimpleNamespace(Gen=0), "EasyDict": AttrDict,
        "maybe_augment_videos": lambda x, pipe: (x, None),
        "misc": SimpleNamespace(filter_nones=lambda x: x)})
    native_cls = type("NativeAlpha", (), methods)
    native = native_cls()
    native.cfg = SimpleNamespace(clamp_utgt=4.0, adaptive_loss_weight_eps=0.001)
    data = torch.tensor([1, 2, 3, -1, -6, 4, 2, 7], dtype=torch.float64).reshape(4, 1, 1, 1, 2)
    r = torch.tensor([0.7, 0.4, 0.2, 0.1], dtype=torch.float64)
    t = torch.tensor([0.7, 0.4, 0.9, 0.6], dtype=torch.float64)
    native.sample_traj_params = lambda count, step, device: (
        t.reshape(4, 1, 1, 1, 1), r.reshape(4, 1, 1, 1, 1),
        (alpha * (t - r)).reshape(4, 1, 1, 1, 1), alpha,
    )
    native._maybe_encode = lambda net, values, cond: values
    native.apply_noise = lambda values, noise_scaled, time, net: (1 - time) * values + noise_scaled
    native._compute_velocity_cfg = lambda velocity, **kwargs: velocity
    ours, reference = AffineField(), AffineField()

    class NativeNet(nn.Module):
        def forward(self, values, sigma_next, sigma, cond, augment_labels=None,
                    return_extra_output=False):
            value = reference(values, sigma_next.flatten(), sigma.flatten())
            return (value, {}) if return_extra_output else value

    with torch.random.fork_rng():
        torch.manual_seed(19)
        noise = torch.randn_like(data)
        torch.manual_seed(19)
        expected = native.forward(NativeNet(), data, torch.zeros(4, 1))["total"].mean()
    actual, diagnostics = alphaflow_loss(ours, data, noise, r, t, alpha)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(ours.a.grad, reference.a.grad, atol=1e-11, rtol=1e-11)
    assert not diagnostics["mse"].requires_grad


@pytest.mark.parametrize("step", [0, 10000, 20000, 25000, 30000, 40000, 50000])
def test_alpha_schedule_matches_native_sigmoid_and_clamps(step):
    from shortcuts.baselines import alpha_at_step

    source = ROOT / "reference_sources/baselines/alphaflow/src/training/loss.py"
    method = source_methods(source, "AlphaFlowLoss", {"get_ratio"}, {
        "math": math, "EasyDict": AttrDict, "beartype": lambda function: function,
    })["get_ratio"]
    config = AttrDict(scheduler="sigmoid", initial_value=1.0, end_value=0.0,
                     change_init_steps=0, change_end_steps=50000, gamma=25.0,
                     clamp_value=0.005, discrete_training=False, up_clamp_value=None)
    expected = method(SimpleNamespace(), config, step)
    assert alpha_at_step(step, 50000) == expected


def test_imf_boundary_loss_matches_independent_jax_value_and_stopped_gradient():
    from shortcuts.baselines import imf_loss

    data = torch.tensor([[1.0, 2.0], [3.0, -1.0]], dtype=torch.float64)
    noise = torch.tensor([[4.0, -2.0], [1.0, 5.0]], dtype=torch.float64)
    r = torch.tensor([0.2, 0.4], dtype=torch.float64)
    t = torch.tensor([0.7, 0.8], dtype=torch.float64)
    model = AffineField()
    expected = jax_reference({"method": "imf", "data": data.tolist(), "noise": noise.tolist(),
                              "r": r.tolist(), "t": t.tolist(), "a": 1.3})
    loss, _ = imf_loss(model, data, noise, r, t)
    loss.backward()
    assert loss.item() == pytest.approx(expected["loss"], rel=1e-11, abs=1e-11)
    assert model.a.grad.item() == pytest.approx(expected["gradient"], rel=1e-11, abs=1e-11)
    # A sampled tangent produces a different residual on this explicit fixture.
    state, vc = interpolate(data, noise, t), noise - data
    sampled_residual = model(state, r, t).detach() + (t-r)[:, None] * (1.3*vc+0.7) - vc
    squared = sampled_residual.square().sum(1)
    assert abs(loss.item() - (squared / (squared + 0.01)).mean().item()) > 1e-6


def test_shortcut_targets_and_full_loss_match_native_jax_function():
    from shortcuts.baselines import shortcut_loss, shortcut_target

    data_nhwc = np.random.default_rng(21).normal(size=(64, 1, 2, 1))
    result = jax_reference({"method": "shortcut", "images": data_nhwc.tolist(),
                            "seed": 17, "teacher_a": 0.4, "student_a": 0.8})
    state = torch.tensor(result["state"], dtype=torch.float32).permute(0, 3, 1, 2)
    target = -torch.tensor(result["forward_target"], dtype=torch.float32).permute(0, 3, 1, 2)
    t = 1 - torch.tensor(result["forward_time"], dtype=torch.float32)
    indices = torch.tensor(result["step_index"], dtype=torch.float32)
    r = t - torch.pow(2.0, -indices)

    class NativeClockField(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(a, dtype=torch.float32))

        def forward(self, values, start, end):
            k = -torch.log2((end - start).clamp_min(1/128))
            shape = (-1, 1, 1, 1)
            return -(self.a * values + 0.9 * (1-end).reshape(shape) + 0.7 * k.reshape(shape))

    teacher, student = NativeClockField(0.4), NativeClockField(0.8)
    actual_target = shortcut_target(teacher, state[:16], r[:16], t[:16])
    torch.testing.assert_close(actual_target, target[:16], atol=1e-5, rtol=1e-5)
    assert not actual_target.requires_grad
    data = torch.tensor(data_nhwc, dtype=torch.float32).permute(0, 3, 1, 2)
    noise = torch.tensor(result["fm_noise"], dtype=torch.float32).permute(0, 3, 1, 2)
    bootstrap_noise = torch.tensor(result["bootstrap_noise"], dtype=torch.float32).permute(0, 3, 1, 2)
    loss, _ = shortcut_loss(student, teacher, data, noise, r, t, bootstrap_noise)
    loss.backward()
    assert loss.item() == pytest.approx(result["loss"], rel=1e-5, abs=1e-5)
    assert student.a.grad.item() == pytest.approx(result["gradient"], rel=1e-5, abs=1e-5)
    assert teacher.a.grad is None


def test_shortcut_grid_has_native_bootstrap_lengths_and_fm_base_queries():
    from shortcuts.baselines import sample_shortcut_times
    from shortcuts.models import TimeEmbedding

    r, t = sample_shortcut_times(64, torch.Generator().manual_seed(20), "cpu")
    gap = t-r
    assert (r >= 0).all() and (t <= 1).all()
    torch.testing.assert_close(gap[16:], torch.full((48,), 1/128), atol=0, rtol=0)
    assert set(gap[:16].tolist()) == {1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625}
    embedding = TimeEmbedding("shortcut")
    features = embedding(torch.tensor([0.5, 0.25]), torch.tensor([1.0, 0.5]))
    # First raw coordinates encode native forward clock and log2 full step size.
    torch.testing.assert_close(features[:, :2], torch.tensor([[0.0, 1.0], [0.5, 2.0]]))
    assert torch.isfinite(embedding(torch.tensor([0.5]), torch.tensor([0.5]))).all()


def test_native_alpha_and_imf_sampler_diagonals_have_the_correct_distinct_distributions():
    from shortcuts.baselines import sample_alphaflow_times, sample_imf_times

    count = 65536
    for sampler, expected_diagonal_logit_mean in [
        (sample_alphaflow_times, -0.4),
        (sample_imf_times, -0.4 + 1 / math.sqrt(math.pi)),
    ]:
        r, t = sampler(count, torch.Generator().manual_seed(123), "cpu")
        assert torch.equal(r[:count//2], t[:count//2])
        assert (r[count//2:] < t[count//2:]).all()
        assert ((r >= 0) & (t <= 1)).all()
        logit = torch.logit(t)
        # E[max(N(mu,sigma),N(mu,sigma))] = mu + sigma/sqrt(pi).
        assert logit[:count//2].mean().item() == pytest.approx(
            expected_diagonal_logit_mean, abs=0.02
        )
        assert logit[count//2:].mean().item() == pytest.approx(
            -0.4 + 1 / math.sqrt(math.pi), abs=0.02
        )
