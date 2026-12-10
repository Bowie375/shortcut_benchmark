import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

import shortcuts.data as data_module
from shortcuts.evaluate import evaluate
from shortcuts.evaluator import fit_evaluator
from shortcuts.train import load_dataset, train


def fashion_fixture(tmp_path, monkeypatch):
    """Real IDX bytes at a small size; not synthetic benchmark image evidence."""
    folder = tmp_path / "fashion_mnist"
    folder.mkdir()
    expected = {}
    for kind, count, offset in [("train", 100, 0), ("t10k", 20, 71)]:
        images = (np.arange(count * 28 * 28, dtype=np.uint32) + offset).astype(np.uint8)
        labels = np.tile(np.arange(10, dtype=np.uint8), count // 10)
        for name, payload in [
            (f"{kind}-images-idx3-ubyte.gz", struct.pack(">IIII", 2051, count, 28, 28) + images.tobytes()),
            (f"{kind}-labels-idx1-ubyte.gz", struct.pack(">II", 2049, count) + labels.tobytes()),
        ]:
            path = folder / name
            path.write_bytes(gzip.compress(payload))
            expected[name] = hashlib.md5(path.read_bytes()).hexdigest()
    monkeypatch.setattr(data_module, "FASHION_MD5", expected, raising=False)
    return folder, expected


def test_fashion_idx_retains_official_test_and_reproducible_stratified_validation(tmp_path, monkeypatch):
    fashion_fixture(tmp_path, monkeypatch)
    splits = load_dataset({"dataset": "fashion_mnist", "data_root": str(tmp_path)})
    assert [len(splits.train), len(splits.validation), len(splits.test)] == [90, 10, 20]
    assert splits.train.dtype == torch.uint8
    assert splits.train.shape[1:] == (1, 28, 28)
    assert torch.unique(splits.validation_labels).tolist() == list(range(10))
    assert splits.test_labels.tolist() == list(range(10)) * 2
    expected_test = (torch.arange(20 * 28 * 28) + 71).to(torch.uint8).reshape(20, 1, 28, 28)
    torch.testing.assert_close(splits.test, expected_test)
    indices = splits.metadata["indices"]
    assert not set(indices["train"]) & set(indices["validation"])
    assert set(indices["train"]) | set(indices["validation"]) == set(range(100))
    assert load_dataset({"dataset": "fashion_mnist", "data_root": str(tmp_path)}).metadata == splits.metadata


def test_missing_fashion_data_does_not_download_implicitly(tmp_path):
    with pytest.raises(FileNotFoundError, match="download|train-images"):
        load_dataset({"dataset": "fashion_mnist", "data_root": str(tmp_path)})


def test_fashion_checksum_failure_precedes_gzip_decode(tmp_path, monkeypatch):
    folder, _ = fashion_fixture(tmp_path, monkeypatch)
    (folder / "train-images-idx3-ubyte.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_dataset({"dataset": "fashion_mnist", "data_root": str(tmp_path)})


@pytest.mark.parametrize("corruption", ["magic", "length", "label_count"])
def test_fashion_idx_rejects_malformed_headers_and_payloads(tmp_path, monkeypatch, corruption):
    folder, expected = fashion_fixture(tmp_path, monkeypatch)
    name = "train-labels-idx1-ubyte.gz" if corruption == "label_count" else "train-images-idx3-ubyte.gz"
    payload = gzip.decompress((folder / name).read_bytes())
    if corruption == "magic":
        payload = struct.pack(">I", 1234) + payload[4:]
    elif corruption == "length":
        payload = payload[:-1]
    else:
        payload = struct.pack(">II", 2049, 99) + payload[8:-1]
    (folder / name).write_bytes(gzip.compress(payload))
    expected[name] = hashlib.md5((folder / name).read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="IDX|count|length"):
        load_dataset({"dataset": "fashion_mnist", "data_root": str(tmp_path)})


def test_fashion_format_fixture_runs_unet_training_and_image_evaluation(tmp_path, monkeypatch):
    fashion_fixture(tmp_path, monkeypatch)
    config = json.loads(Path("configs/digits.json").read_text())
    config.update(dataset="fashion_mnist", data_root=str(tmp_path), steps=2,
                  batch_size=4, probe_size=4, probe_interval=2)
    config["model"] = {"kind": "unet", "channels": 1, "base": 8}
    checkpoint = train(config, tmp_path / "run")
    fit_evaluator(load_dataset(config), tmp_path / "evaluator.pt", steps=2)
    rows = evaluate(checkpoint, tmp_path / "evaluation", n_samples=8, nfes=[1], figures=False,
                    evaluator_path=tmp_path / "evaluator.pt")
    assert rows[0]["dataset"] == "fashion_mnist" and rows[0]["nfe"] == 1
    assert np.isfinite(rows[0]["feature_mmd2"])
