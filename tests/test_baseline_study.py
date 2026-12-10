import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]


def driver():
    path = ROOT / "scripts/run_baseline_comparison.py"
    spec = importlib.util.spec_from_file_location("baseline_study_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_baseline_matrix_is_complete_and_sampler_only_config_changes_only_method_and_seed():
    study = driver()
    paths = [ROOT / "configs/cifar10.json", ROOT / "configs/fashion_mnist.json"]
    conditions = study.build_conditions(paths, [0, 1, 2])
    assert len(conditions) == 54
    cells = {(c["dataset"], c["method"], c["seed"]) for c in conditions}
    assert len(cells) == 54
    for config in conditions:
        base = json.loads((ROOT / "configs" / f"{config['dataset']}.json").read_text())
        assert config["model"]["base"] == base["model"]["base"]
        assert config["batch_size"] == 64 and config["steps"] == 50000
        if config["method"] == "meanflow_original_time":
            assert config == {**base, "method": "meanflow_original_time", "seed": config["seed"]}
        elif config["method"] == "shortcut":
            assert config["model"]["time_conditioning"] == "shortcut"
            assert config["optimizer"] == "adamw" and config["weight_decay"] == 0.1
        else:
            assert config["model"].get("time_conditioning", "continuous") == "continuous"


def test_prepare_freezes_sources_and_rejects_changed_condition_matrix(tmp_path):
    study = driver()
    paths = [ROOT / "configs/cifar10.json", ROOT / "configs/fashion_mnist.json"]
    manifest = study.prepare_study(tmp_path, paths, [0])
    assert manifest["methods"] == study.METHODS
    assert len(manifest["conditions"]) == 18
    assert (tmp_path / "source_snapshot/shortcuts/baselines.py").exists()
    assert (tmp_path / "source_snapshot/scripts/evaluate_inception.py").exists()
    assert (tmp_path / "source_snapshot/analyze_baseline_comparison.py").exists()
    assert study.prepare_study(tmp_path, paths, [0]) == manifest
    before = (tmp_path / "gpu_study_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="configuration|matrix"):
        study.prepare_study(tmp_path, paths, [0, 1])
    assert (tmp_path / "gpu_study_manifest.json").read_bytes() == before


def test_prepare_never_reads_historical_training_outputs(tmp_path, monkeypatch):
    study = driver()
    original_digest = study.digest

    def no_local_results(path):
        if ROOT / "results" in Path(path).parents:
            raise AssertionError("Preparation depends on a previous local study")
        return original_digest(path)

    monkeypatch.setattr(study, "digest", no_local_results)
    manifest = study.prepare_study(tmp_path, [ROOT / "configs/cifar10.json"], [0])
    study.validate_formal_design(tmp_path, manifest)
    assert len(manifest["conditions"]) == len(study.METHODS)


@pytest.mark.parametrize("difference", ["steps", "batch_size", "duplicate_dataset"])
def test_prepare_rejects_inconsistent_matrix_before_writing_any_files(tmp_path, difference):
    study = driver()
    first = json.loads((ROOT / "configs/cifar10.json").read_text())
    second = json.loads((ROOT / "configs/fashion_mnist.json").read_text())
    if difference == "duplicate_dataset":
        second = copy.deepcopy(first)
    else:
        second[difference] += 1
    paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for path, config in zip(paths, [first, second]):
        path.write_text(json.dumps(config))
    output = tmp_path / "study"
    with pytest.raises(ValueError, match="horizon|batch|dataset|matrix"):
        study.prepare_study(output, paths, [0])
    assert not output.exists()


def test_evaluation_refuses_live_sources_even_when_archived_sources_are_intact(tmp_path):
    study = driver()
    study.prepare_study(tmp_path, [ROOT / "configs/cifar10.json"], [0])
    with pytest.raises(RuntimeError, match="frozen source_snapshot"):
        study.evaluate_study(tmp_path)


def test_complete_checkpoint_validator_rejects_partial_wrong_identity_and_nonfinite_weights(tmp_path):
    study = driver()
    config = {"dataset": "cifar10", "method": "imf", "seed": 0, "steps": 50}
    path = tmp_path / "checkpoint.pt"
    state = {"step": 49, "config": config, "model": {"a": torch.ones(1)},
             "ema": {"a": torch.ones(1)}}
    torch.save(state, path)
    with pytest.raises(ValueError, match="incomplete|Incomplete"):
        study.completed_checkpoint(path, config)
    state["step"] = 50
    state["config"] = {**config, "method": "shortcut"}
    torch.save(state, path)
    with pytest.raises(ValueError, match="config|identity"):
        study.completed_checkpoint(path, config)
    state["config"] = config
    state["ema"]["a"] = torch.tensor([float("nan")])
    torch.save(state, path)
    with pytest.raises(ValueError, match="finite"):
        study.completed_checkpoint(path, config)


def test_sampler_delta_requires_identical_evaluation_noise_counts_and_feature_protocol():
    study = driver()
    protocol = {"noise_seed": 123456, "batch_size": 64,
                "sampling_parameters": "EMA", "solver": "Euler",
                "generated_count": 10000,
                "generated_image_protocol": "same uint8 protocol",
                "covariance": "population, float64",
                "reference": {"source": "same", "detector_sha256": "same"},
                "generator_source_sha256": {"models.py": "old source"}}
    other = {**protocol, "generator_source_sha256": {"models.py": "new source"}}
    study.validate_sampler_protocols(protocol, other)
    for key, value in [("noise_seed", 42), ("batch_size", 128), ("generated_count", 2048)]:
        with pytest.raises(ValueError, match="protocol"):
            study.validate_sampler_protocols(protocol, {**other, key: value})


def test_checkpoint_origin_rejects_same_config_trained_with_different_source(tmp_path):
    study = driver()
    manifest = study.prepare_study(tmp_path, [ROOT / "configs/cifar10.json"], [0])
    config = manifest["conditions"][1]
    directory = study.run_directory(tmp_path, config)
    sources = {Path(k).name: v for k, v in manifest["source_sha256"].items()
               if Path(k).parent == Path("shortcuts") and Path(k).suffix == ".py"}
    record = {"config": config, "environment": {"source_sha256": sources}}
    (directory / "run.json").write_text(json.dumps(record))
    study.validate_training_origin(tmp_path, manifest, config, directory)
    record["environment"]["source_sha256"]["train.py"] = "different training implementation"
    (directory / "run.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="source|origin"):
        study.validate_training_origin(tmp_path, manifest, config, directory)


def test_source_archive_detects_modification_without_any_historical_snapshot(tmp_path):
    study = driver()
    manifest = study.prepare_study(
        tmp_path, [ROOT / "configs/cifar10.json", ROOT / "configs/fashion_mnist.json"], [0, 1, 2]
    )
    study.check_sources(tmp_path, manifest)
    with (tmp_path / "source_snapshot/shortcuts/train.py").open("a") as stream:
        stream.write("\n# modified\n")
    with pytest.raises(ValueError, match="sampler|source"):
        study.check_sources(tmp_path, manifest)


def test_cached_fid_rejects_missing_sidecar_and_stale_embedded_checkpoint_protocol(tmp_path):
    study = driver()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint A")
    output = tmp_path / "evaluation"
    output.mkdir()
    protocol = {"checkpoint_sha256": study.digest(checkpoint), "method": "imf", "seed": 0}
    row = {"method": "imf", "seed": 0, "nfe": 1, "fid_official_test": 3.0}
    sidecar = output / "inception_protocol.json"
    sidecar.write_text(json.dumps(protocol))
    (output / "inception_fid.json").write_text(json.dumps([row]))
    torch.save({"row": row, "protocol": protocol}, output / "inception_moments_nfe_1.pt")
    study.validate_cached_evaluation(output, checkpoint)
    checkpoint.write_bytes(b"checkpoint B, same config and seed")
    sidecar.unlink()
    with pytest.raises(ValueError, match="protocol|sidecar"):
        study.validate_cached_evaluation(output, checkpoint)
    sidecar.write_text(json.dumps({**protocol, "checkpoint_sha256": study.digest(checkpoint)}))
    with pytest.raises(ValueError, match="protocol|checkpoint"):
        study.validate_cached_evaluation(output, checkpoint)


def test_final_design_rejects_coordinated_alternative_matrix_and_noncausal_sampler_pair(tmp_path):
    study = driver()
    manifest = study.prepare_study(
        tmp_path, [ROOT / "configs/cifar10.json", ROOT / "configs/fashion_mnist.json"], [0, 1, 2]
    )
    study.validate_formal_design(tmp_path, manifest)
    reduced = copy.deepcopy(manifest)
    reduced["seeds"] = [0, 1]
    reduced["conditions"] = [c for c in reduced["conditions"] if c["seed"] != 2]
    with pytest.raises(ValueError, match="design|matrix"):
        study.validate_formal_design(tmp_path, reduced)
    changed = copy.deepcopy(manifest)
    changed["conditions"][0]["learning_rate"] = 0.001
    with pytest.raises(ValueError, match="design|matrix|sampler|recipe|config"):
        study.validate_formal_design(tmp_path, changed)
