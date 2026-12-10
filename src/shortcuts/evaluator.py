"""A frozen task-specific classifier supplies image features, not an Inception FID."""

import argparse
import copy
from pathlib import Path

import torch
from torch import Tensor, nn

from .data import normalize_batch
from .metrics import median_bandwidth
from .runtime import resolve_device, save_checkpoint


class FeatureClassifier(nn.Module):
    def __init__(self, shape: list[int] | tuple[int, ...]):
        super().__init__()
        if shape[-1] < 16:
            self.features = nn.Sequential(
                nn.Flatten(), nn.Linear(int(torch.tensor(shape).prod()), 128), nn.SiLU(),
                nn.Linear(128, 64), nn.SiLU(),
            )
        else:
            self.features = nn.Sequential(
                nn.Conv2d(shape[0], 32, 3, padding=1), nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.SiLU(),
            )
        self.head = nn.Linear(64, 10)

    def forward(self, data: Tensor) -> Tensor:
        return self.head(self.features(data))


@torch.no_grad()
def extract_features(model: FeatureClassifier, data: Tensor, device="cpu") -> tuple[Tensor, Tensor]:
    features, logits = [], []
    for block in data.split(256):
        encoded = model.features(normalize_batch(block.to(device)))
        features.append(encoded.cpu())
        logits.append(model.head(encoded).cpu())
    return torch.cat(features), torch.cat(logits)


@torch.enable_grad()
def fit_evaluator(splits, path: str | Path, steps: int = 600, device="cpu") -> dict:
    """Train only on train examples; select a checkpoint only on validation labels.

    Test images and labels do not enter training, normalization, bandwidth choice,
    or checkpoint selection. All generation runs reuse the same frozen evaluator.
    """
    device = resolve_device(str(device))
    torch.manual_seed(12345)
    generator = torch.Generator(device=device).manual_seed(54321)
    model = FeatureClassifier(splits.train.shape[1:]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best_accuracy, best_state = -1.0, None
    for step in range(1, steps + 1):
        indices = torch.randint(len(splits.train), (128,), generator=generator, device=device).cpu()
        data = normalize_batch(splits.train[indices].to(device))
        labels = splits.train_labels[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(data), labels)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            model.eval()
            _, logits = extract_features(model, splits.validation, device)
            accuracy = (logits.argmax(1) == splits.validation_labels).float().mean().item()
            if accuracy > best_accuracy:
                best_accuracy, best_state = accuracy, copy.deepcopy(model.state_dict())
            model.train()
    model.load_state_dict(best_state)
    model.eval()
    train_features, _ = extract_features(model, splits.train[:4096], device)
    mean, std = train_features.mean(0), train_features.std(0).clamp_min(0.01)
    validation_features, _ = extract_features(model, splits.validation, device)
    bandwidth = median_bandwidth((validation_features - mean) / std)
    checkpoint = {
        "model": model.cpu().state_dict(), "shape": list(splits.train.shape[1:]),
        "feature_mean": mean, "feature_std": std, "bandwidth": bandwidth,
        "validation_accuracy": best_accuracy, "steps": steps, "seed": 12345,
        "dataset": splits.metadata["dataset"],
        "source_sha256": splits.metadata.get("source_sha256"),
        "train_indices": splits.metadata["indices"]["train"],
        "validation_indices": splits.metadata["indices"]["validation"],
        "feature_normalization_max_train_examples": 4096,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, checkpoint)
    return {"validation_accuracy": best_accuracy, "bandwidth": bandwidth, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["digits", "cifar10", "fashion_mnist"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    from .train import load_dataset
    torch.set_num_threads(1)
    splits = load_dataset({"dataset": args.dataset, "data_root": args.data_root,
                           "download": args.download})
    print(fit_evaluator(splits, args.out, args.steps, args.device))


if __name__ == "__main__":
    main()
