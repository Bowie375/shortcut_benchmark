import json

import pytest
import torch

from shortcuts.runtime import load_checkpoint, resolve_device
from shortcuts.train import train


def tiny_config(method="fm"):
    return {
        "dataset": "gmm", "method": method, "seed": 7, "split_seed": 2026,
        "device": "cpu", "threads": 1, "steps": 60, "batch_size": 64,
        "learning_rate": 0.005, "weight_decay": 0.0001, "ema_decay": 0.95,
        "loss_power": 0.0, "diagonal_fraction": 0.25, "probe_interval": 10,
        "probe_size": 32, "log_interval": 10, "checkpoint_interval": 30,
        "model": {"kind": "mlp", "shape": [2], "hidden": 32, "depth": 2},
    }


@pytest.mark.parametrize("method", ["fm", "meanflow", "progressive", "adaptive"])
def test_training_improves_diagonal_fit_and_saves_full_state(tmp_path, method):
    config = tiny_config(method)
    checkpoint_path = train(config, tmp_path / method)
    checkpoint = load_checkpoint(checkpoint_path)
    assert checkpoint["step"] == 60
    assert checkpoint["curriculum"]["method"] == method
    assert {"model", "ema", "optimizer", "rng", "config", "timing"} <= set(checkpoint)
    records = [json.loads(line) for line in (checkpoint_path.parent / "history.jsonl").read_text().splitlines()]
    probes = [record for record in records if record["type"] == "probe"]
    assert probes[-1]["diagonal_mse"] < probes[0]["diagonal_mse"]
    assert all(record["source"] == "validation" for record in probes)


@pytest.mark.parametrize("split_step", [5, 6])
@pytest.mark.parametrize("horizon", [12, 13])
def test_resume_matches_uninterrupted_adaptive_training_exactly(tmp_path, split_step, horizon):
    config = tiny_config("adaptive")
    config.update(steps=horizon, probe_interval=2)
    # Make extra probes change readiness, exposing off-cycle checkpoint bugs.
    config["curriculum"] = {"fit_ratio": 2.0, "defect_ratio": 1.0}
    complete = load_checkpoint(train(config, tmp_path / "complete_with_gates"))
    partial_path = train(config, tmp_path / "resumed", stop_after=split_step)
    assert load_checkpoint(partial_path)["step"] == split_step
    resumed = load_checkpoint(train(config, tmp_path / "resumed", resume=partial_path))
    for name in ["model", "ema"]:
        for key in complete[name]:
            torch.testing.assert_close(complete[name][key], resumed[name][key], atol=0, rtol=0)
    assert complete["curriculum"] == resumed["curriculum"]
    for key in ["data", "time", "torch"]:
        torch.testing.assert_close(complete["rng"][key], resumed["rng"][key], atol=0, rtol=0)


def test_resume_rejects_stop_before_checkpoint_without_relabelling_or_rewriting(tmp_path):
    config = tiny_config("adaptive")
    path = train(config, tmp_path / "run", stop_after=6)
    before = {name: (path.parent / name).read_bytes()
              for name in ["checkpoint.pt", "history.jsonl", "training_summary.json"]}
    with pytest.raises(ValueError, match="stop_after.*checkpoint"):
        train(config, path.parent, resume=path, stop_after=4)
    assert all((path.parent / name).read_bytes() == value for name, value in before.items())


def test_resume_recovers_intact_checkpoint_with_torn_trailing_history(tmp_path):
    config = tiny_config("adaptive")
    config.update(steps=12, probe_interval=2)
    complete = load_checkpoint(train(config, tmp_path / "continuous"))
    path = train(config, tmp_path / "resumed", stop_after=5)
    history = path.parent / "history.jsonl"
    with history.open("a") as stream:
        stream.write('{"type":"train","step":6,"loss":')
    resumed = load_checkpoint(train(config, path.parent, resume=path))
    for field in ("model", "ema"):
        for name in complete[field]:
            torch.testing.assert_close(complete[field][name], resumed[field][name], atol=0, rtol=0)
    assert complete["curriculum"] == resumed["curriculum"]
    records = [json.loads(line) for line in history.read_text().splitlines()]
    assert max(row["step"] for row in records) == 12


def test_resume_does_not_silently_discard_corrupt_interior_history(tmp_path):
    config = tiny_config()
    path = train(config, tmp_path / "run", stop_after=5)
    history = path.parent / "history.jsonl"
    with history.open("a") as stream:
        stream.write('not json\n{"type":"train","step":6}\n')
    with pytest.raises(json.JSONDecodeError):
        train(config, path.parent, resume=path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA optimizer-state integration")
def test_cuda_resume_retains_cpu_adam_step_scalars_and_identical_updates(tmp_path):
    config = tiny_config("adaptive")
    config.update(device="cuda", steps=8, probe_interval=2)
    complete_path = train(config, tmp_path / "continuous")
    partial_path = train(config, tmp_path / "resumed", stop_after=3)
    resumed_path = train(config, partial_path.parent, resume=partial_path)
    # Preserve storage locations when loading, so a forced CPU map cannot hide
    # the bug where scalar optimizer steps migrate along with CUDA parameters.
    complete = torch.load(complete_path, weights_only=True)
    resumed = torch.load(resumed_path, weights_only=True)
    assert all(value["step"].device.type == "cpu" for value in resumed["optimizer"]["state"].values())
    for name in complete["model"]:
        torch.testing.assert_close(complete["model"][name], resumed["model"][name], atol=0, rtol=0)
    for name in ["data", "time"]:
        torch.testing.assert_close(complete["rng"][name], resumed["rng"][name], atol=0, rtol=0)


def test_probe_frequency_does_not_change_fixed_method_training_stream(tmp_path):
    config = tiny_config("meanflow")
    config.update(steps=12, probe_interval=2)
    frequent = load_checkpoint(train(config, tmp_path / "frequent"))
    config["probe_interval"] = 6
    sparse = load_checkpoint(train(config, tmp_path / "sparse"))
    for key in frequent["model"]:
        torch.testing.assert_close(frequent["model"][key], sparse["model"][key], atol=0, rtol=0)


def test_training_executes_unet_on_real_images(tmp_path):
    config = tiny_config("meanflow")
    config.update(dataset="digits", steps=2, batch_size=4, probe_size=4, probe_interval=2)
    config["model"] = {"kind": "unet", "channels": 1, "base": 8}
    checkpoint = load_checkpoint(train(config, tmp_path / "unet"))
    assert checkpoint["step"] == 2
    assert checkpoint["dataset_metadata"]["dataset"] == "uci_digits_8x8"


@pytest.mark.skipif(torch.cuda.is_available(), reason="Requires an unavailable CUDA device")
def test_requested_cuda_fails_explicitly_instead_of_running_on_cpu():
    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        resolve_device("cuda")


def test_fm_baseline_uses_mse_even_when_meanflow_robust_weighting_is_configured(tmp_path):
    config = tiny_config("fm")
    config.update(steps=2, loss_power=0.5)
    path = train(config, tmp_path / "fm")
    records = [json.loads(line) for line in (path.parent / "history.jsonl").read_text().splitlines()]
    record = next(record for record in records if record["type"] == "train")
    assert record["loss"] == pytest.approx(record["mse"])


def test_interruption_retains_last_consistent_checkpoint(tmp_path, monkeypatch):
    import importlib
    training_module = importlib.import_module("shortcuts.train")
    original = training_module.meanflow_loss
    calls = 0

    def interrupt_third_batch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    config = tiny_config("adaptive")
    config.update(steps=6, checkpoint_interval=2)
    complete = load_checkpoint(train(config, tmp_path / "complete"))
    monkeypatch.setattr(training_module, "meanflow_loss", interrupt_third_batch)
    with pytest.raises(KeyboardInterrupt):
        train(config, tmp_path / "interrupted")
    checkpoint_path = tmp_path / "interrupted" / "checkpoint.pt"
    assert load_checkpoint(checkpoint_path)["step"] == 2
    monkeypatch.setattr(training_module, "meanflow_loss", original)
    resumed = load_checkpoint(train(config, checkpoint_path.parent, resume=checkpoint_path))
    for key in complete["model"]:
        torch.testing.assert_close(complete["model"][key], resumed["model"][key], atol=0, rtol=0)
