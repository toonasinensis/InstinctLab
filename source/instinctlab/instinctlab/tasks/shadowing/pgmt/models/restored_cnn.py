"""Height187 actor with separate history, reference and terrain encoders."""

import math
import torch
from torch import nn

from .cross_attention import unpack_terms
from .terrain_cnn import mlp

HEIGHT_SHAPE = (17, 11)


class HeightEncoder(nn.Module):
    def __init__(self, height_shape=HEIGHT_SHAPE):
        super().__init__()
        self.height_shape = tuple(height_shape)
        encoded_size = math.prod((length + 3) // 4 for length in self.height_shape)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * encoded_size, 64),
            nn.SiLU(),
        )

    def forward(self, heights):
        # Native scan has X as its slow index; CNN images use [y,x].
        image = heights.reshape(-1, 1, *self.height_shape).transpose(-1, -2)
        return self.cnn(image).reshape(*heights.shape[:-1], 64)


class CnnActor(nn.Module):
    def __init__(self, num_actions=29, scan_shape=HEIGHT_SHAPE):
        super().__init__()
        self.register_buffer("terrain_gate", torch.tensor(1.0))
        if tuple(scan_shape) != HEIGHT_SHAPE or num_actions != 29:
            raise ValueError("The multi-encoder actor requires G1 Height187 observations")
        self.height_shape = tuple(scan_shape)
        self.observation_width = 1678 + math.prod(self.height_shape)
        self.actor_bf16 = False
        self.history_encoder = mlp((930, 512, 256))
        self.velocity_head = nn.Linear(256, 3)
        self.history_latent = nn.Linear(256, 32)
        self.motion_encoder = mlp((748, 512, 256, 32))
        self.height_encoder = HeightEncoder(self.height_shape)
        self.decoder = mlp((224, 1024, 512, 256, num_actions))
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()

    @property
    def action_head(self):
        return self.decoder

    def inputs(self, observation):
        return (
            unpack_terms(observation[..., :930], (3, 3, 29, 29, 29), 10),
            observation[..., 930:1678],
            observation[..., 1678:],
        )

    def encode_history(self, history):
        hidden = self.history_encoder(history.flatten(-2))
        return self.velocity_head(hidden), self.history_latent(hidden).tanh()

    def estimate_velocity(self, observation):
        return self.encode_history(self.inputs(observation)[0])[0]

    def encode_scan(self, heights):
        if self.actor_bf16 and heights.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return self.height_encoder(heights)
        return self.height_encoder(heights)

    def action_from_inputs(self, history, reference, heights, *, terrain_off=False, encoded_scan=None):
        if self.actor_bf16 and history.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                hidden = self._features(history, reference, heights, terrain_off, encoded_scan)
                for index in range(len(self.decoder) - 1):
                    hidden = self.decoder[index](hidden)
            return self.decoder[-1](hidden.float())
        return self.decoder(self._features(history, reference, heights, terrain_off, encoded_scan))

    def _features(self, history, reference, heights, terrain_off, encoded_scan=None):
        velocity, latent = self.encode_history(history)
        terrain = self.height_encoder(heights) if encoded_scan is None else encoded_scan
        if terrain_off:
            terrain = torch.zeros_like(terrain)
        return torch.cat((history[..., -1, :], velocity, latent, self.motion_encoder(reference), terrain), -1)

    def action(self, observation):
        return self.action_from_inputs(*self.inputs(observation))

    def forward(self, observation):
        return self.action(observation)
