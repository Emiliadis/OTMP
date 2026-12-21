"""Two domain-specific stems, a shared AGW backbone and a BN neck."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class NonLocal(nn.Module):
    """Single-channel projections and position-normalized dot products."""

    def __init__(self, channels):
        super().__init__()
        self.g = nn.Sequential(nn.Conv2d(channels, 1, 1))
        self.W = nn.Sequential(nn.Conv2d(1, channels, 1), nn.BatchNorm2d(channels))
        nn.init.zeros_(self.W[1].weight)
        nn.init.zeros_(self.W[1].bias)
        self.theta = nn.Conv2d(channels, 1, 1)
        self.phi = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        values = self.g(x).flatten(2).transpose(1, 2)
        queries = self.theta(x).flatten(2).transpose(1, 2)
        keys = self.phi(x).flatten(2)
        attention = (queries @ keys) / keys.shape[-1]
        y = (attention @ values).reshape(x.shape[0], 1, *x.shape[2:])
        return x + self.W(y)


class AGW(nn.Module):
    def __init__(self, imagenet=None):
        super().__init__()
        base = resnet50()
        if imagenet is not None:
            base.load_state_dict(imagenet)
        base.layer4[0].conv2.stride = (1, 1)
        base.layer4[0].downsample[0].stride = (1, 1)
        stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.stems = nn.ModuleList([stem, deepcopy(stem)])
        self.layers = nn.ModuleList([base.layer1, base.layer2, base.layer3, base.layer4])
        self.attention = nn.ModuleDict({
            "1": nn.ModuleList(NonLocal(512) for _ in range(2)),
            "2": nn.ModuleList(NonLocal(1024) for _ in range(3)),
        })
        self.bottleneck = nn.BatchNorm1d(2048)
        nn.init.normal_(self.bottleneck.weight, 1.0, 0.01)
        self.bottleneck.bias.requires_grad_(False)

    def encode(self, x):
        for i, layer in enumerate(self.layers):
            if str(i) not in self.attention:
                x = layer(x)
                continue
            blocks = self.attention[str(i)]
            start = len(layer) - len(blocks)
            for j, block in enumerate(layer):
                x = block(x)
                if j >= start:
                    x = blocks[j - start](x)
        pooled = (x.flatten(2).pow(3).mean(-1) + 1e-12).pow(1 / 3)
        return self.bottleneck(pooled)

    def forward(self, day, night):
        x = torch.cat([self.stems[0](day), self.stems[1](night)])
        return self.encode(x).split([len(day), len(night)])

    def embed(self, images, domain):
        return F.normalize(self.encode(self.stems[domain](images)), dim=1)


def read_weights(path):
    # Older PyTorch versions require trusted local checkpoint files.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_encoder(model, path):
    """Load compact weights or the active layers of an original AGW checkpoint."""
    checkpoint = read_weights(path)
    state = checkpoint.get("state_dict", checkpoint)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    if "visible_module.visible.conv1.weight" in state:
        prefixes = {
            "stems.0.0.": "visible_module.visible.conv1.",
            "stems.0.1.": "visible_module.visible.bn1.",
            "stems.1.0.": "thermal_module.thermal.conv1.",
            "stems.1.1.": "thermal_module.thermal.bn1.",
            "attention.1.": "NL_2.",
            "attention.2.": "NL_3.",
            "bottleneck.": "bottleneck.",
        }
        for i in range(4):
            prefixes[f"layers.{i}."] = f"base_resnet.base.layer{i + 1}."
        state = {new + key[len(old):]: value for new, old in prefixes.items()
                 for key, value in state.items() if key.startswith(old)}
    model.load_state_dict(state, strict=True)
