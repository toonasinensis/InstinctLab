"""A variants. One physical step per control tick, one latent target per camera event."""

import copy
import torch
from torch import nn

from ..pgmt_models import RunningMoments
from .pgmt_delayed_validation import DelayedValidation
from .pgmt_wm_learner import PGMTRollout, PGMTWorldModelLearner


def enable_joint(model, cfg):
    """Extend after the common initialization and FootPatch, preserving H's input ordering."""
    old = model.trunk[0]
    device = old.weight.device
    first = nn.Linear(old.in_features + 65, old.out_features, device=device)
    with torch.no_grad():
        first.weight[:, : old.in_features].copy_(old.weight)
        first.bias.copy_(old.bias)
    model.trunk[0] = first
    model.z_head = nn.Linear(old.out_features, 64, device=device)
    nn.init.zeros_(model.z_head.weight)
    nn.init.zeros_(model.z_head.bias)
    model.z_norm = RunningMoments(64, epsilon=1e-3).to(device)
    model.dz_norm = RunningMoments(64, epsilon=1e-3).to(device)
    model.depth_cfg = cfg


def advance(z, age, delta, period):
    age = (age + 1) % period
    return torch.where(age == 0, z + delta, z), age


def joint(model, state, action, previous, heights, context, z, age):
    x = model.input_norm(model.inputs(state, action, previous, heights, context))
    end = x.shape[-1] - model.context_width
    start = end - (model.foot_patch.width if model.foot_patch is not None else 0)
    period = model.depth_cfg.period
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.execution.bf16 and x.is_cuda):
        features = (
            x[:, :start],
            x[:, end:],
            model.terrain_encoder(heights),
            x[:, start:end],
            model.z_norm(z),
            age / period,
        )
        hidden = model.trunk(torch.cat(features, -1))
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=model.execution.bf16_heads and model.execution.bf16 and x.is_cuda
    ):
        hidden = hidden.float()
        delta, logits = model.predict_heads(hidden)
        dz = model.z_head(hidden).float()
    physical = model.representation.integrate(state, delta * model.delta_norm.std() + model.delta_norm.mean)
    latent, phase = advance(z, age, dz * model.dz_norm.std(), period)
    return physical, logits, latent, phase


class JointSteps:
    def prediction_initial(self, data):
        return data["state"][:, 0], data["z"][:, 0].float()

    def prediction_step(self, state, carry, data, step, heights):
        phase = (data["episode_step"][:, :1] + step) % self.dynamics.depth_cfg.period
        successor, logits, z, _ = joint(
            self.dynamics,
            state,
            data["action"][:, step],
            data["previous_action"][:, step],
            heights,
            self.context[data["env_id"]],
            carry,
            phase.float(),
        )
        return successor, logits, z


class FrozenJoint(JointSteps, PGMTRollout):
    pass


class JointValidation(DelayedValidation):
    fields = DelayedValidation.fields + ("z", "episode_step")

    def __init__(self, learner, rank):
        self.cfg, self.rank = learner.cfg, rank
        model = learner.dynamics
        shared = {id(model.terrain): model.terrain, id(model.foot_patch): model.foot_patch}
        snapshot = copy.deepcopy(model, shared).eval().requires_grad_(False)
        self.predictor = FrozenJoint(snapshot, learner.context)
        self.pending = None


def latent_mask(data, physical_mask):
    # Include the real terminal successor. After an invalid observation, a recurrent target is ambiguous.
    observed = data["image_valid"][:, :1] & data["next_image_valid"].cumprod(1).bool()
    return physical_mask * observed * data["fresh"]


def recent_targets(start_versions, successor_versions, current, limit):
    # A starts from the cached first z. Only real successors supervise its open-loop predictions.
    if limit is None:
        # Full replay still uses the causal, valid-image and refresh masks in latent_mask.
        return torch.ones_like(successor_versions, dtype=torch.bool)
    cutoff = current - limit
    return (start_versions[..., :1] >= cutoff) & (successor_versions >= cutoff)


class JointLearner(JointSteps, PGMTWorldModelLearner):
    training_fields = PGMTWorldModelLearner.training_fields + (
        "z",
        "next_z",
        "episode_step",
        "fresh",
        "image_valid",
        "next_image_valid",
        "z_version",
        "next_z_version",
    )
    encoder_version = 0

    def training_batches(self, replay, env_ids, generator):
        batches = super().training_batches(replay, env_ids, generator)
        batches["recent"] = recent_targets(
            batches.pop("z_version"),
            batches.pop("next_z_version"),
            self.encoder_version,
            self.dynamics.depth_cfg.max_latent_age,
        )
        return batches

    @torch.no_grad()
    def update_normalization(self, replay, env_ids, **kwargs):
        ids = self.cfg.training_ids(env_ids)
        rows = replay.rows(torch.arange(len(replay) - replay.added, len(replay), device=ids.device))
        idx = rows[:, None], ids
        data = replay.data
        mask = data["fresh"][idx] & data["image_valid"][idx] & data["next_image_valid"][idx]
        x = data["z"][idx][mask].float()
        y = data["next_z"][idx][mask].float()
        self.dynamics.z_norm.update(y, ema=True)
        self.dynamics.dz_norm.update(y - x, ema=True)
        return super().update_normalization(replay, env_ids, **kwargs)

    def loss(self, data):
        result = self.predict(data, self.cfg.horizon)
        physical, bce = self.prediction_loss(result, data)
        weights = latent_mask(data, result["mask"])
        stale = (weights * ~data["recent"]).sum() / weights.sum().clamp_min(1)
        weights = weights * data["recent"]
        error = (result["auxiliary_states"] - data["next_z"].detach().float()).square().mean(-1)
        mse = (weights * error).sum() / weights.sum().clamp_min(1)
        normalized = mse / self.dynamics.z_norm.std().square().mean().clamp_min(1e-6)
        loss = physical + self.dynamics.depth_cfg.latent_weight * normalized
        return loss, torch.stack((bce, mse.detach(), weights.sum(), stale))

    def _batch_loss(self, td):
        return self.loss_forward(td.to_dict())

    def _summarize(self, stats, norms):
        return super()._summarize(stats, norms) | {
            "Depth/joint_mse": stats[-1][2],
            "Depth/fresh_targets": stats[-1][3],
            "Depth/stale_fraction": stats[-1][4],
        }
