"""Temporal E0 uses the observed state and proprioception at the same exposure."""

import torch

from ..envs.temporal_env import TemporalEnv
from ..perception.d0 import actor_observation
from ..perception.temporal_learner import TemporalLearner, TemporalReplay
from ..perception.temporal_live import FeatureJournal, TemporalConfig, TemporalInference, advance, empty_memory
from ..pgmt_sim_context import ordinary
from .d0_runner import D0Runner
from .pgmt_runner import PGMTSuperMimicRunner


class TemporalRunner(D0Runner):
    config_type = TemporalConfig
    frames_type = TemporalReplay
    visual_type = TemporalLearner
    imagination_type = TemporalEnv

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self.memory = empty_memory(self.depth, len(self.ids), self.device)
        steps = self.options.collection.replay_steps
        if self.depth.architecture == "t4":
            self.wm_env.journal = FeatureJournal(steps, len(self.ids), self.device)
        self.probes = TemporalProbes(steps, min(len(self.ids), 4), self.device, self.depth.prefix)

    def collection_actor_input(self, state, record):
        step = record["episode_step"]
        reset = (step == 0) | ~self.exposed
        ids = self.ids[reset | (step % self.depth.period == 0)]
        for group in ids.split(self.depth.chunk):
            if not len(group):
                continue
            fresh = reset[group]
            pose = state[group]
            raw = self.renderer(pose)
            prop = record["history"][group, -5:]
            self.frames.insert_exposure(group, raw, pose, self.terrain, self.collection_steps, prop, fresh)
            old = self.memory[group]
            old = torch.where(fresh.view(-1, *([1] * (old.ndim - 1))), 0, old)
            held = torch.where(fresh[:, None], 0, self.held[group])
            z, new = advance(self.depth, self.visual.active, raw, prop, old, held, blur_batch=self.depth.chunk)
            if self.depth.architecture == "t4":
                self.wm_env.journal.write(group, self.frames.count[group], new[:, -1])
            self.held[group] = z
            self.memory[group] = new
            self.exposed[group] = True
            self.version[group] = self.visual.version
            self.valid[group] = (raw > 0).any((1, 2))
            value = torch.where(self.valid[group, None], z.float(), 0.0)
            self.z_sums[:64].add_(value.sum(0))
            self.z_sums[64:128].add_(value.square().sum(0))
            self.z_sums[-1].add_(self.valid[group].sum())
        record.update(
            z=ordinary(self.memory if self.depth.architecture == "t6" else self.held),
            image_valid=ordinary(self.valid),
            z_version=ordinary(self.version),
        )
        if self.depth.architecture == "t4":
            record["frame_count"] = ordinary(self.frames.count)
        self.probes.record(self, self.observation)
        return actor_observation(self.observation, self.held)

    def _capture_transition(self, dt):
        # Preserve true physical successors. C does not train on terminal visual successors.
        PGMTSuperMimicRunner._capture_transition(self, dt)

    def checkpoint_extra_contract(self):
        return super().checkpoint_extra_contract() | dict(
            depth_schema="temporal-e0-ln-v2", temporal_replay="packed-8-v1"
        )

    def restore_depth(self, saved):
        super().restore_depth(saved)
        self.memory.zero_()
        if self.depth.architecture == "t4":
            self.wm_env.journal.rows.zero_()

    def get_inference_policy(self, device=None):
        return TemporalInference(
            self.policy.eval(),
            self.visual.active,
            self.depth,
            self.env.unwrapped,
            self.renderer,
        )


class TemporalProbes:
    """Sample causal prefixes and compare replay drift separately from EMA lag."""

    def __init__(self, capacity, width, device, prefix):
        self.steps, self.capacity = 0, capacity
        self.ids = torch.arange(width, device=device)
        length = 32 if prefix == 16 else prefix + 1
        self.raw = torch.empty(capacity, width, length, 32, 48, device=device, dtype=torch.int16)
        self.prop = torch.empty(capacity, width, length, 5, 93, device=device, dtype=torch.half)
        self.versions = torch.empty(capacity, width, device=device, dtype=torch.int32)
        self.z = torch.empty(capacity, width, 64, device=device, dtype=torch.half)
        self.obs = torch.empty(capacity, width, 1678, device=device)

    def record(self, runner, observation):
        row = self.steps % self.capacity
        ids = (self.ids + 7 * self.steps) % len(runner.ids)
        raw, prop, _, _ = runner.frames.sequence(ids, torch.zeros_like(ids), self.raw.shape[2])
        self.raw[row] = raw
        if runner.frames.prop is not None:
            self.prop[row] = prop
        self.versions[row] = runner.version[ids]
        self.z[row] = runner.held[ids]
        self.obs[row] = observation[ids, :1678]
        self.steps += 1

    @torch.no_grad()
    def measure(self, runner):
        metrics = {}
        for name, age in (
            ("new", 0),
            ("mid", self.capacity // 2),
            ("old", self.capacity - 1),
        ):
            if self.steps <= age:
                continue
            row = (self.steps - 1 - age) % self.capacity

            def recompute(encoder, n):
                raw = self.raw[row, :, -n:]
                prop = self.prop[row, :, -n:]
                valid = (raw > 0).any((-1, -2))
                with runner.visual.amp(raw):
                    x = encoder.features(raw, prop)
                    if encoder.gru is None:
                        return encoder.stack(x, valid, n - 1)[:, -1].float()
                    h = encoder.recurrent(x, valid)[:, -1]
                    return torch.nn.functional.layer_norm(h.float(), (64,))

            def action(z):
                return runner.policy.collect(actor_observation(self.obs[row], z))

            length = self.raw.shape[2]
            current = recompute(runner.visual.active, length)
            cached = self.z[row].float()
            metrics[f"Depth/{name}_versions"] = (runner.visual.version - self.versions[row]).float().mean()
            metrics[f"Depth/{name}_z_rms"] = (cached - current).square().mean().sqrt()
            metrics[f"Depth/{name}_action_rms"] = (action(cached) - action(current)).square().mean().sqrt()
            if age == 0:
                other = runner.visual.target if runner.depth.source == "online" else runner.visual.online.encoder
                metrics["Depth/ema_action_rms"] = (
                    (action(recompute(other, length)) - action(current)).square().mean().sqrt()
                )
                if runner.depth.architecture == "t6":
                    metrics["Depth/truncation_action_rms"] = (
                        (action(recompute(runner.visual.active, 16)) - action(current)).square().mean().sqrt()
                    )
        return metrics
