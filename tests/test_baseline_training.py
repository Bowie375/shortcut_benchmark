import ast
import json
from pathlib import Path

import pytest
import torch
from test_baselines import baseline_tiny_config

from shortcuts.runtime import load_checkpoint
from shortcuts.train import train


def native_config(method):
    config = baseline_tiny_config(method)
    config.update(optimizer="adam" if method != "shortcut" else "adamw",
                  betas=[0.9, 0.999], gradient_clip=None)
    if method == "shortcut":
        config["model"]["time_conditioning"] = "shortcut"
    return config


@pytest.mark.parametrize("method", ["meanflow_reference", "shortcut", "alphaflow", "imf"])
def test_native_method_training_and_off_cycle_resume_preserve_weights_rng_and_identity(tmp_path, method):
    config = native_config(method)
    continuous = load_checkpoint(train(config, tmp_path / "continuous"))
    path = train(config, tmp_path / "resumed", stop_after=3)
    resumed = load_checkpoint(train(config, path.parent, resume=path))
    assert resumed["config"]["method"] == method
    assert resumed["step"] == config["steps"]
    for field in ["model", "ema"]:
        for name in continuous[field]:
            torch.testing.assert_close(continuous[field][name], resumed[field][name], atol=0, rtol=0)
    for name in ["data", "time"]:
        torch.testing.assert_close(continuous["rng"][name], resumed["rng"][name], atol=0, rtol=0)
    rows = [json.loads(row) for row in (path.parent / "history.jsonl").read_text().splitlines()]
    losses = [row["loss"] for row in rows if row["type"] == "train"]
    assert losses and all(torch.isfinite(torch.tensor(losses)))


def test_optimizer_warmup_and_beta_configuration_affect_actual_training(tmp_path):
    config = native_config("meanflow_reference")
    config.update(warmup_steps=4, betas=[0.9, 0.999], weight_decay=0.1)
    path = train(config, tmp_path / "adam", stop_after=2)
    adam = load_checkpoint(path)
    group = adam["optimizer"]["param_groups"][0]
    assert group["lr"] == config["learning_rate"] * 0.5
    assert tuple(group["betas"]) == (0.9, 0.999)
    config["optimizer"] = "adamw"
    adamw = load_checkpoint(train(config, tmp_path / "adamw", stop_after=2))
    assert any(not torch.equal(value, adamw["model"][name])
               for name, value in adam["model"].items())


def test_shortcut_rejects_a_continuous_time_model_instead_of_changing_the_baseline(tmp_path):
    config = native_config("shortcut")
    del config["model"]["time_conditioning"]
    with pytest.raises(ValueError, match="time_conditioning"):
        train(config, tmp_path / "wrong_clock")


def test_legacy_training_remains_bit_identical_to_pre_extension_snapshot(tmp_path):
    import shortcuts.train as training

    fixture = Path(__file__).parent / "fixtures/legacy_train.py"
    parsed = ast.parse(fixture.read_text())
    function = next(node for node in parsed.body
                    if isinstance(node, ast.FunctionDef) and node.name == "train")
    namespace = dict(vars(training))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(fixture), "exec"), namespace)
    config = baseline_tiny_config("meanflow")
    namespace["train"](config, tmp_path / "old")
    old = load_checkpoint(tmp_path / "old/checkpoint.pt")
    new = load_checkpoint(train(config, tmp_path / "new"))
    for field in ["model", "ema"]:
        for name in old[field]:
            torch.testing.assert_close(old[field][name], new[field][name], atol=0, rtol=0)
    for name in ["data", "time", "torch"]:
        torch.testing.assert_close(old["rng"][name], new["rng"][name], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA integration")
@pytest.mark.parametrize("method", ["meanflow_reference", "shortcut", "alphaflow", "imf"])
def test_native_methods_execute_real_cuda_unet_parameter_updates(tmp_path, method):
    config = native_config(method)
    config.update(dataset="digits", device="cuda", steps=2, batch_size=8,
                  probe_size=4, probe_interval=2)
    config["model"] = {"kind": "unet", "channels": 1, "base": 8}
    if method == "shortcut":
        config["model"]["time_conditioning"] = "shortcut"
    path = train(config, tmp_path / method)
    state = torch.load(path, weights_only=True)
    assert state["device"] == "cuda"
    assert all(value.device.type == "cuda" for value in state["model"].values())
    assert state["model"]["output.weight"].abs().sum().item() > 0
