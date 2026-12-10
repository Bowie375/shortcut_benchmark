"""Published objective and sampler checks, independent of generation quality."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from shortcuts.runtime import load_checkpoint
from shortcuts.train import train

REFERENCE_ROOT = Path(__file__).parents[1] / "reference_sources" / "baselines"


def official_cifar_sampler():
    """Execute the author's pinned v0 sampler functions without their CLI."""
    source = REFERENCE_ROOT / "meanflow/meanflow/models/time_sampler.py"
    parsed = ast.parse(source.read_text())
    names = {"logit_normal_timestep_sample", "sample_two_timesteps_t_r_v0"}
    module = ast.Module(
        body=[node for node in parsed.body if isinstance(node, ast.FunctionDef)
              and node.name in names], type_ignores=[],
    )
    namespace = {"torch": torch}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["sample_two_timesteps_t_r_v0"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_original_cifar_sampler_matches_pinned_author_code_exactly(seed):
    from shortcuts.baselines import sample_meanflow_times

    count = 1024
    args = SimpleNamespace(P_mean_t=-2.0, P_std_t=2.0, P_mean_r=-2.0,
                           P_std_r=2.0, ratio=0.75)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        expected_t, expected_r = official_cifar_sampler()(args, count, "cpu")
    actual_r, actual_t = sample_meanflow_times(
        count, torch.Generator().manual_seed(seed), torch.device("cpu")
    )
    torch.testing.assert_close(actual_r, expected_r, atol=0, rtol=0)
    torch.testing.assert_close(actual_t, expected_t, atol=0, rtol=0)


def test_original_sampler_has_short_gaps_and_does_not_consume_global_rng():
    from shortcuts.baselines import sample_meanflow_times

    global_before = torch.get_rng_state().clone()
    r, t = sample_meanflow_times(8192, torch.Generator().manual_seed(42), "cpu")
    torch.testing.assert_close(torch.get_rng_state(), global_before, atol=0, rtol=0)
    assert ((0 <= r) & (r <= t) & (t <= 1)).all()
    diagonal = r == t
    assert diagonal.float().mean().item() == pytest.approx(0.25, abs=0.02)
    assert ((t - r > 0) & (t - r < 1 / 32)).any()
    # Diagonal time must retain the ordered maximum, not be replaced by uniform.
    assert t[diagonal].mean().item() < 0.46


def baseline_tiny_config(method):
    return {
        "dataset": "gmm", "method": method, "seed": 7, "split_seed": 2026,
        "device": "cpu", "threads": 1, "steps": 8, "batch_size": 32,
        "learning_rate": 0.005, "weight_decay": 0.0001, "ema_decay": 0.95,
        "loss_power": 0.5, "diagonal_fraction": 0.25, "probe_interval": 4,
        "probe_size": 8, "log_interval": 4, "checkpoint_interval": 4,
        "model": {"kind": "mlp", "shape": [2], "hidden": 16, "depth": 1},
    }


def test_original_time_control_keeps_data_noise_and_initial_model_paired(tmp_path, monkeypatch):
    import shortcuts.train as training

    original = training.meanflow_loss
    captured = {}
    active = None

    def record(model, data, noise, r, t, *args, **kwargs):
        captured[active].append({
            "data": data.clone(), "noise": noise.clone(), "r": r.clone(), "t": t.clone(),
            "model": copy.deepcopy(model.state_dict()) if not captured[active] else None,
        })
        return original(model, data, noise, r, t, *args, **kwargs)

    monkeypatch.setattr(training, "meanflow_loss", record)
    states = {}
    for method in ["meanflow", "meanflow_original_time"]:
        active = method
        captured[method] = []
        states[method] = load_checkpoint(train(baseline_tiny_config(method), tmp_path / method))
    for old, new in zip(captured["meanflow"], captured["meanflow_original_time"]):
        torch.testing.assert_close(old["data"], new["data"], atol=0, rtol=0)
        torch.testing.assert_close(old["noise"], new["noise"], atol=0, rtol=0)
    for name, value in captured["meanflow"][0]["model"].items():
        torch.testing.assert_close(value, captured["meanflow_original_time"][0]["model"][name],
                                   atol=0, rtol=0)
    torch.testing.assert_close(states["meanflow"]["rng"]["data"],
                               states["meanflow_original_time"]["rng"]["data"],
                               atol=0, rtol=0)
    assert not torch.equal(captured["meanflow"][0]["t"],
                           captured["meanflow_original_time"][0]["t"])


def test_original_time_control_resumes_with_same_model_and_rng(tmp_path):
    config = baseline_tiny_config("meanflow_original_time")
    continuous = load_checkpoint(train(config, tmp_path / "continuous"))
    path = train(config, tmp_path / "resumed", stop_after=3)
    resumed = load_checkpoint(train(config, path.parent, resume=path))
    for field in ["model", "ema"]:
        for name in continuous[field]:
            torch.testing.assert_close(continuous[field][name], resumed[field][name], atol=0, rtol=0)
    for name in ["data", "time"]:
        torch.testing.assert_close(continuous["rng"][name], resumed["rng"][name], atol=0, rtol=0)
