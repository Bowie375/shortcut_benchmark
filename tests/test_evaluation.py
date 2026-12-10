import json
from pathlib import Path

from shortcuts.evaluate import evaluate
from shortcuts.train import train


def test_checkpoint_evaluation_preserves_run_identity_and_actual_budget(tmp_path):
    config = json.loads(Path("configs/toy.json").read_text())
    config.update(steps=3, batch_size=16, probe_size=8, probe_interval=3)
    checkpoint = train(config, tmp_path / "train")
    rows = evaluate(checkpoint, tmp_path / "eval", n_samples=32, nfes=[1, 2], figures=False)
    assert [row["nfe"] for row in rows] == [1, 2]
    assert all(row["method"] == "meanflow" and row["seed"] == 0 for row in rows)
    assert all(row["dataset"] == "gmm" for row in rows)
    assert all(row["sampling_seconds"] >= 0 for row in rows)
    assert (tmp_path / "eval" / "metrics.json").exists()
    assert (tmp_path / "eval" / "samples.pt").exists()
    assert (tmp_path / "eval" / "reliability.json").exists()


def test_image_evaluation_can_prepare_frozen_evaluator_and_retains_raw_pixels(tmp_path):
    import torch
    config = json.loads(Path("configs/digits.json").read_text())
    config.update(steps=2, batch_size=8, probe_size=4, probe_interval=2)
    checkpoint = train(config, tmp_path / "train")
    rows = evaluate(checkpoint, tmp_path / "eval", n_samples=32, nfes=[1], figures=False,
                    evaluator_path=tmp_path / "evaluator.pt")
    assert "feature_mmd2" in rows[0]
    assert rows[0]["out_of_range_fraction"] > 0
    saved = torch.load(tmp_path / "eval" / "samples.pt", weights_only=True)
    assert ((saved["samples"]["1"] < -1) | (saved["samples"]["1"] > 1)).any()


def test_small_image_evaluation_completes_default_figures(tmp_path):
    config = json.loads(Path("configs/digits.json").read_text())
    config.update(steps=1, batch_size=4, probe_size=4, probe_interval=1)
    checkpoint = train(config, tmp_path / "train")
    evaluate(checkpoint, tmp_path / "eval", n_samples=2, nfes=[1], figures=True,
             evaluator_path=tmp_path / "evaluator.pt")
    assert all((tmp_path / "eval" / name).exists()
               for name in ["samples.png", "trajectories.png", "nearest_neighbors.png"])
