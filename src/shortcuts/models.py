"""Small shared backbones; smooth time embeddings are necessary for MeanFlow JVPs."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TimeEmbedding(nn.Module):
    def __init__(self, kind: str = "continuous"):
        super().__init__()
        self.kind = kind
        self.register_buffer("frequencies", math.pi * 2 ** torch.arange(5, dtype=torch.float32))
        self.size = 22

    def forward(self, r: Tensor, t: Tensor) -> Tensor:
        if self.kind == "shortcut":
            # Native Shortcut uses forward clock and log2 step index. Its finest
            # grid embedding also supplies instantaneous/base velocity queries.
            times = torch.stack((1 - t, -torch.log2((t - r).clamp_min(1 / 128))), dim=-1)
        else:
            times = torch.stack((t, t - r), dim=-1)
        angles = times[:, :, None] * self.frequencies
        return torch.cat((times, angles.sin().flatten(1), angles.cos().flatten(1)), dim=1)


class MLPVelocity(nn.Module):
    """Coordinate/low-resolution-image model with identical FM and MeanFlow capacity."""

    def __init__(self, shape: tuple[int, ...] | list[int], hidden: int = 128, depth: int = 3,
                 time_conditioning: str = "continuous"):
        super().__init__()
        self.shape = tuple(shape)
        self.time = TimeEmbedding(time_conditioning)
        width = math.prod(shape) + self.time.size
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(width, hidden), nn.SiLU()))
            width = hidden
        layers.append(nn.Linear(width, math.prod(shape)))
        self.net = nn.Sequential(*layers)
        # A bounded initial field also bounds the self-generated JVP target.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state: Tensor, r: Tensor, t: Tensor) -> Tensor:
        inputs = torch.cat((state.flatten(1), self.time(r, t)), dim=1)
        return self.net(inputs).reshape_as(state)


class ResidualBlock(nn.Module):
    def __init__(self, incoming: int, outgoing: int, condition_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(math.gcd(incoming, 8), incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.condition = nn.Linear(condition_dim, outgoing)
        self.norm2 = nn.GroupNorm(math.gcd(outgoing, 8), outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Conv2d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, state: Tensor, condition: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(state)))
        hidden = hidden + self.condition(condition)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (hidden + self.skip(state)) / math.sqrt(2)


class ImageVelocity(nn.Module):
    """Three-resolution residual U-Net for 28x28 or 32x32 images.

    No dropout/attention is needed for this controlled small-model study. Avoiding
    dropout also ensures the prediction and its JVP use the same function.
    """

    def __init__(self, channels: int = 3, base: int = 32, time_conditioning: str = "continuous"):
        super().__init__()
        self.time = TimeEmbedding(time_conditioning)
        condition_dim = 4 * base
        self.condition = nn.Sequential(
            nn.Linear(self.time.size, condition_dim), nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )
        self.input = nn.Conv2d(channels, base, 3, padding=1)
        self.down1 = ResidualBlock(base, base, condition_dim)
        self.downsample1 = nn.Conv2d(base, 2 * base, 3, stride=2, padding=1)
        self.down2 = ResidualBlock(2 * base, 2 * base, condition_dim)
        self.downsample2 = nn.Conv2d(2 * base, 4 * base, 3, stride=2, padding=1)
        self.middle = ResidualBlock(4 * base, 4 * base, condition_dim)
        self.up2 = ResidualBlock(6 * base, 2 * base, condition_dim)
        self.up1 = ResidualBlock(3 * base, base, condition_dim)
        self.norm = nn.GroupNorm(math.gcd(base, 8), base)
        self.output = nn.Conv2d(base, channels, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, state: Tensor, r: Tensor, t: Tensor) -> Tensor:
        condition = self.condition(self.time(r, t))
        first = self.down1(self.input(state), condition)
        second = self.down2(self.downsample1(first), condition)
        middle = self.middle(self.downsample2(second), condition)
        hidden = F.interpolate(middle, size=second.shape[-2:], mode="nearest")
        hidden = self.up2(torch.cat((hidden, second), dim=1), condition)
        hidden = F.interpolate(hidden, size=first.shape[-2:], mode="nearest")
        hidden = self.up1(torch.cat((hidden, first), dim=1), condition)
        return self.output(F.silu(self.norm(hidden)))


def build_model(config: dict) -> nn.Module:
    if config["kind"] == "mlp":
        return MLPVelocity(config["shape"], config.get("hidden", 128), config.get("depth", 3),
                           config.get("time_conditioning", "continuous"))
    if config["kind"] == "unet":
        return ImageVelocity(config.get("channels", 3), config.get("base", 32),
                             config.get("time_conditioning", "continuous"))
    raise ValueError(f"Unknown model kind: {config['kind']}")
