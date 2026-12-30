"""D0 deployment boundary. No height input, world model, visual predictor or geometry decoder."""

import torch
from torch import nn

from .d0 import D0Config, DepthInput, NormalizedEncoder, actor_observation
from .pgmt_perception import PGMTDepthEncoder


class D0Inference(nn.Module):
    def __init__(self, policy, encoder, cfg, native=None, renderer=None, *, legacy=False):
        super().__init__()
        self.policy, self.encoder, self.cfg = policy, encoder, cfg
        pre = DepthInput(legacy, depth_mode=getattr(cfg, "depth_mode", "v2"), blur=getattr(cfg, "blur", True))
        self.pre = pre.to(next(encoder.parameters()).device)
        self.native, self.renderer = native, renderer
        self.held = None

    @classmethod
    def from_checkpoint(cls, policy, saved, device, native=None, *, encoder_weights="ema"):
        contract = saved["supermimic"]["contract"]
        if encoder_weights not in ("ema", "online"):
            raise ValueError("Expected ema or online encoder")
        if contract["depth_schema"] == "temporal-e0-ln-v2":
            from .temporal_live import TemporalInference

            return TemporalInference.load(policy, saved, device, native, encoder_weights)
        legacy = contract["depth_schema"] == "d0-elu-mm-48x64-e0-v1"
        if contract["depth_schema"] in ("d0-policy-cnn-v1", "d0-policy-ln-v1"):
            # Actor loading already selected a matched pair of online or EMA weights.
            if encoder_weights != "ema":
                raise ValueError("Policy-owned encoders follow the actor weight selection")
            encoder = policy.network.encoder
        else:
            if not legacy and contract["depth_schema"] not in (
                "d0-elu-mm-32x48-e0-v2",
                "d0-e0-ln-v1",
            ):
                raise ValueError("Unsupported depth input contract")
            encoder_type = NormalizedEncoder if contract["depth_schema"] == "d0-e0-ln-v1" else PGMTDepthEncoder
            encoder = encoder_type().to(device).eval().requires_grad_(False)
            state = saved["depth"]["target"]
            if encoder_weights == "online":
                state = {
                    k.removeprefix("encoder."): v
                    for k, v in saved["depth"]["online"].items()
                    if k.startswith("encoder.")
                }
            encoder.load_state_dict(state)
        renderer = None
        if native is not None:
            from .d0_camera import DepthRenderer

            cmd = native.command_manager.get_term("motion")
            renderer = DepthRenderer(
                cmd.reference.cfg.robot_model_path,
                cmd.robot.joint_names,
                cmd.terrain.mesh,
                device,
                legacy=legacy,
            )
        return cls(
            policy,
            encoder,
            D0Config(**contract["depth"]),
            native,
            renderer,
            legacy=legacy,
        ).eval()

    @torch.no_grad()
    def encode(self, raw, scale=0.001):
        x = self.pre(raw, scale)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16 and x.is_cuda):
            return self.encoder(x).half().float()

    @torch.no_grad()
    def act(self, history_reference, z):
        if history_reference.shape[-1] != 1678 or z.shape[-1] != 64:
            raise ValueError("Expected 930 history + 748 reference, and z64")
        return self.policy.collect(actor_observation(history_reference, z))

    @torch.no_grad()
    def collect(self, observation):
        if self.native is None:
            raise ValueError("External camera users must pass encode(raw, depth_scale) to act(history_reference, z)")
        cmd = self.native.command_manager.get_term("motion")
        if self.held is None:
            self.held = observation.new_empty(len(observation), 64)
            ids = torch.arange(len(observation), device=observation.device)
        else:
            ids = (self.native.episode_length_buf % self.cfg.period == 0).nonzero().flatten()
        for group in ids.split(self.cfg.chunk):
            if len(group):
                pose = torch.cat(
                    (
                        cmd.robot_anchor_pos_w[group],
                        cmd.robot_anchor_quat_w[group],
                        observation.new_zeros(len(group), 6),
                        cmd.robot_joint_pos[group],
                    ),
                    -1,
                )
                self.held[group] = self.encode(self.renderer(pose))
        return self.act(observation[:, :1678], self.held)

    def forward(self, observation):
        return self.collect(observation)
