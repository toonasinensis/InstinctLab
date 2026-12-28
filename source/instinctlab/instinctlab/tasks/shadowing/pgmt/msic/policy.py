"""Load a native InstinctLab PGMT terrain actor and its frozen observation statistics."""

import numpy as np
import torch
from pathlib import Path
from torch.nn import functional as F

from instinctlab.assets.pgmt_g1 import BODY_NAMES
from instinctlab.tasks.shadowing.pgmt.models.cross_attention import unpack_terms
from instinctlab.tasks.shadowing.pgmt.models.restored_cnn import CnnActor
from instinctlab.tasks.shadowing.pgmt.models.terrain import TerrainActor
from instinctlab.tasks.shadowing.pgmt.models.terrain_cnn import TerrainCNNActor
from instinctlab.utils.instinct_rl_cli import load_saved_yaml


class TerrainPolicy:
    def __init__(self, checkpoint, *, env_yaml=None, weights="auto"):
        self.path = Path(checkpoint).resolve()
        saved = torch.load(self.path, map_location="cpu", weights_only=True)
        native = saved.get("supermimic", {})
        contract = native.get("contract", {})
        has_ema = "actor_ema" in saved.get("scan187", {})
        is_depth = "depth" in contract
        self.weights = weights
        if weights == "auto":
            self.weights = "ema" if is_depth or "model_state_dict" not in saved else "raw"
        if self.weights == "ema" and not has_ema:
            raise ValueError("This checkpoint has no EMA actor")
        if self.weights == "raw" and "model_state_dict" not in saved:
            raise ValueError("This checkpoint contains only EMA weights")
        self.depth = None
        self.cnn = native.get("schema") == "pgmt-supermimic-upstream-v2" or (has_ema and "policy" in contract)
        if not self.cnn and saved.get("infos", {}).get("schema") != "pgmt-lafan-terrain-v1":
            raise ValueError("Select a native PGMT terrain or SuperMimic height-scan checkpoint")
        self.env_cfg = load_saved_yaml(str(env_yaml or self.path.parent / "params/env.yaml"))
        if self.cnn:
            config = native["contract"]["policy"]
            actors = {f"{cls.__module__}:{cls.__name__}": cls for cls in (TerrainCNNActor, CnnActor)}
            if not is_depth and config["class_name"] not in actors:
                raise ValueError(f"Unsupported SuperMimic actor: {config['class_name']}")
            self.scan_shape = tuple(config["scan_shape"])
            scan = saved.get("scan187", {}).get("scan", self.env_cfg.get("height_scan"))
            if scan is None or tuple(round(size / scan["spacing"]) + 1 for size in scan["size"]) != self.scan_shape:
                raise ValueError(f"Height scan configuration must match the checkpoint shape {self.scan_shape}")
            self.env_cfg["height_scan"] = scan
            self.env_cfg["actor_scan_period"] = native["contract"].get("actor_scan_dr", {}).get("period_steps", 1)
            if is_depth:
                from .depth import DepthPlayback

                self.depth = DepthPlayback(saved, self.weights)
                self.actor = self.depth.inference.policy.network
            else:
                self.actor = actors[config["class_name"]](29, self.scan_shape).eval()
        else:
            self.scan_shape = (21, 21)
            self.actor = TerrainActor().eval()
        self.scan_width = self.scan_shape[0] * self.scan_shape[1]
        if self.depth is None:
            if self.weights == "ema":
                state = saved["scan187"]["actor_ema"]
            else:
                state = {
                    k.removeprefix("actor."): v for k, v in saved["model_state_dict"].items() if k.startswith("actor.")
                }
            self.actor.load_state_dict(state, strict=True)
        normalizer = saved["policy_normalizer_state_dict"]
        self.mean, self.std = normalizer["_mean"], normalizer["_std"]
        self.scan_order = torch.randperm(self.scan_width, generator=torch.Generator().manual_seed(42))
        self.gate = float(self.actor.terrain_gate)
        self.update = saved["iter"]
        command = self.env_cfg["commands"]["motion"]
        if self.cnn and self.scan_shape == (17, 11):
            command.setdefault("spawn_height_mode", "collision")
        command.update(
            body_names=list(BODY_NAMES),
            future_step_num=list(range(11)),
            velocity_gain=1.0,
            velocity_cap=0.5,
            velocity_gate_speed=0.2,
        )
        self.provenance = dict(
            checkpoint=str(self.path),
            update=self.update,
            actor=type(self.actor).__name__,
            weights=self.weights,
            normalization="D0 frozen + z64" if self.depth else "frozen; raw height map bypass",
            parameters=sum(p.numel() for p in self.actor.parameters()),
        )

    def evaluate_sim(self, sim, obs, mode="real"):
        if self.depth is not None:
            return self.depth.evaluate(sim, obs, mode)
        return self.evaluate(obs, sim.flat_height, sim.action_scale, mode=mode)

    def normalize(self, obs):
        if self.depth is not None:
            raise ValueError("Depth playback requires evaluate_sim with the current MuJoCo state")
        x = torch.cat([obs[key] for key in ("prop", "rbt_cmd_mf", "terrain")], -1)
        normalized = (x - self.mean) / (self.std + 0.01)
        return torch.cat((normalized[:, :1678], x[:, 1678:]), -1)

    def _forward(self, obs, *, terrain_off=False):
        x = self.normalize(obs)
        actor = self.actor
        if isinstance(actor, CnnActor):
            return dict(actions=actor.action_from_inputs(*actor.inputs(x), terrain_off=terrain_off))
        if self.cnn:
            if terrain_off:
                state, scan = actor.inputs(x)
                features = torch.zeros_like(actor.encode(scan))
                return dict(actions=actor.action_head(torch.cat((state, features), -1)))
            return dict(actions=actor(x))

        history = unpack_terms(x[:, :930], actor.prop_widths, 10)
        reference = unpack_terms(x[:, 930:1678], actor.reference_widths, 11)
        heights = x[:, 1678:]
        tokens = actor.state_embedding(history)
        state, history_weights = actor.history_attention(tokens[:, -1:], tokens, return_weights=True)
        centers = 0.8 * actor.terrain_selector(
            torch.cat((heights, state[:, 0], reference.flatten(1)), -1)
        ).tanh().reshape(-1, 4, 2)
        grid = centers[:, :, None, None] + actor.patch_offsets[None, None]
        patches = F.grid_sample(
            heights.reshape(-1, 1, 21, 21), grid.reshape(-1, 20, 5, 2), padding_mode="border", align_corners=True
        ).reshape(-1, 4, 25)
        terrain = actor.terrain_encoder(torch.cat((patches, centers), -1))
        source = torch.cat((state, actor.command_embedding(reference), terrain), 1)
        bias = x.new_zeros(1, 16)
        bias[:, -4:] = actor.terrain_gate.log()
        positions = torch.cat((actor.key_positions, actor.key_positions.new_zeros(4)))
        intent, weights = actor.intent_attention(
            state, source, actor.query_positions, positions, attention_bias=bias, return_weights=True
        )
        actions = actor.action_head(torch.cat((history[:, -1], intent[:, 0]), -1))
        return dict(
            actions=actions,
            history_weights=history_weights,
            intent_weights=weights,
            glimpse_centers=centers,
            glimpse_patches=patches,
        )

    @torch.inference_mode()
    def evaluate(self, observations, flat_height, scale, diagnose=False, mode="real"):
        obs = {k: torch.as_tensor(v, dtype=torch.float32).reshape(1, -1) for k, v in observations.items()}
        if {k: v.shape[-1] for k, v in obs.items()} != {"prop": 930, "rbt_cmd_mf": 748, "terrain": self.scan_width}:
            raise ValueError(f"Expected PGMT observations with widths 930/748/{self.scan_width}")
        if not all(torch.isfinite(v).all() for v in obs.values()):
            raise FloatingPointError("Nonfinite PGMT observations")
        outputs = {}
        real = self._forward(obs)
        outputs["real"] = real
        if mode in ("flat", "shuffled") or diagnose:
            for name in ("flat", "shuffled") if diagnose else (mode,):
                modified = {k: v.clone() for k, v in obs.items()}
                if name == "flat":
                    modified["terrain"].fill_(float(np.clip(flat_height, -5, 5)))
                else:
                    modified["terrain"] = modified["terrain"][:, self.scan_order]
                outputs[name] = self._forward(modified)
        if mode == "off" or diagnose:
            if self.cnn:
                outputs["off"] = self._forward(obs, terrain_off=True)
            else:
                try:
                    self.actor.terrain_gate.zero_()
                    outputs["off"] = self._forward(obs)
                finally:
                    self.actor.terrain_gate.fill_(self.gate)
        result = {k: v[0].numpy() for k, v in outputs[mode].items()}
        result["counterfactual"] = {}
        for name, output in outputs.items():
            if name == "real":
                continue
            diff = (output["actions"] - real["actions"])[0].numpy() * scale
            result["counterfactual"][name] = dict(
                target_rmse_rad=float(np.sqrt(np.mean(diff**2))), target_max_rad=float(np.abs(diff).max())
            )
        if not np.isfinite(result["actions"]).all():
            raise FloatingPointError("Nonfinite action")
        return result
