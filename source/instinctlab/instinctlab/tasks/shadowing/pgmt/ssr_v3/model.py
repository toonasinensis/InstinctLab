"""Two-foot Gaussian first-contact prediction; no policy or world-model updates."""

import torch
from dataclasses import dataclass
from torch import nn


@dataclass
class PredictorCfg:
    input_dim: int
    hidden: tuple = (256, 128)
    min_std: float = 0.01
    max_std: float = 0.05


class ContactPredictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        layers = []
        width = cfg.input_dim
        for size in cfg.hidden:
            layers.extend((nn.Linear(width, size), nn.ELU()))
            width = size
        layers.append(nn.Linear(width, 6))
        self.network = nn.Sequential(*layers)
        self.register_buffer("input_mean", torch.zeros(cfg.input_dim))
        self.register_buffer("input_std", torch.ones(cfg.input_dim))

    def forward(self, features):
        raw = self.network((features - self.input_mean) / self.input_std).reshape(-1, 2, 3)
        std = self.cfg.min_std + (self.cfg.max_std - self.cfg.min_std) * raw[..., 2].sigmoid()
        return raw[..., :2], std

    def nll(self, features, target, valid):
        mean, std = self(features)
        loss = (target - mean).square().sum(-1) / (2 * std.square()) + 2 * std.log()
        return (loss * valid).sum() / valid.sum().clamp_min(1)
