import importlib.util
import json
from pathlib import Path

import pytest

from shortcuts.plotting import aggregate_results
from shortcuts.runtime import load_checkpoint
from shortcuts.train import train

spec = importlib.util.spec_from_file_location("study", Path("scripts/run_study.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def write_config(tmp_path):
    config = json.loads(Path("configs/toy.json").read_text())
    config.update(steps=4, batch_size=8, probe_size=4, probe_interval=2)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path, config


def test_study_resumes_preserves_identity_and_rejects_changed_plan(tmp_path):
    path, config = write_config(tmp_path)
    config.update(method="adaptive", seed=2)
    root = tmp_path / "study"
    output = root / "toy" / "adaptive" / "seed_2"
    checkpoint = train(config, output, stop_after=2)
    study.run_study(root, [path], ["adaptive"], [2], None, 16, [1], "train")
    state = load_checkpoint(checkpoint)
    assert state["step"] == 4 and state["config"] == config
    with pytest.raises(ValueError, match="configuration changed"):
        study.run_study(root, [path], ["adaptive"], [3], None, 16, [1], "train")


@pytest.mark.parametrize("problem", ["changed_config", "partial"])
def test_evaluation_phase_rejects_mismatched_or_incomplete_runs(tmp_path, problem):
    path, config = write_config(tmp_path)
    root = tmp_path / "study"
    output = root / "toy" / "meanflow" / "seed_0"
    train(config, output, stop_after=2 if problem == "partial" else None)
    if problem == "changed_config":
        config["learning_rate"] *= 2
        path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="differs|incomplete"):
        study.run_study(root, [path], ["meanflow"], [0], None, 16, [1], "evaluate")
    assert not (root / "summary.json").exists()


def test_missing_run_fails_without_creating_aggregate(tmp_path):
    path, _ = write_config(tmp_path)
    root = tmp_path / "study"
    with pytest.raises(FileNotFoundError):
        study.run_study(root, [path], ["fm"], [0], None, 16, [1], "evaluate")
    assert not (root / "summary.json").exists()


def test_aggregation_rejects_duplicate_training_seed_rows(tmp_path):
    folder = tmp_path / "cifar10/fm/seed_0/evaluation"
    folder.mkdir(parents=True)
    row = {"dataset": "cifar10", "method": "fm", "seed": 0, "nfe": 1,
           "feature_mmd2": 0.01, "predicted_class_tv": 0.1, "sampling_seconds": 0.02}
    (folder / "metrics.json").write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="comparison"):
        aggregate_results(tmp_path)
    assert not (tmp_path / "summary.json").exists()
