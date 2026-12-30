"""Temporal E0 uses the observed state and proprioception at the same exposure."""

import hashlib
import torch
import torch.distributed as dist
from pathlib import Path

from ..envs.temporal_env import TemporalEnv
from ..perception import hoi_curriculum, hoi_depth
from ..perception.d0 import actor_observation
from ..perception.hoi_depth import RAMP, START, HOIDepth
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
        self.hoi_scratch = train_cfg.get("hoi_scratch", False)
        if self.hoi_scratch:
            if self.depth.hoi in ("disabled", "r0") or train_cfg.get("hoi_migrate"):
                raise ValueError("Scratch requires an augmented HOI arm without migration")
        elif self.depth.hoi in ("r1-cl", "r1-ada"):
            raise ValueError("CL and Ada are scratch-only arms")
        self.hoi_source = "scratch" if self.hoi_scratch else None
        self.ada = None
        self.hoi_preflight = train_cfg.get("hoi_preflight", False)
        if self.hoi_preflight and self.depth.hoi == "disabled":
            raise ValueError("HOI preflight requires a selected arm")
        if self.depth.hoi == "disabled" and train_cfg.get("hoi_migrate"):
            raise ValueError("Choose an HOI arm before requesting migration")
        if self.depth.hoi != "disabled":
            if not self.hoi_scratch:
                self.refill_steps = steps
            self.hoi_digest = hashlib.sha256(Path(hoi_depth.__file__).read_bytes()).hexdigest()
            if self.hoi_scratch:
                self.hoi_digest = hashlib.sha256(
                    Path(hoi_depth.__file__).read_bytes()
                    + Path(hoi_curriculum.__file__).read_bytes()
                    + Path(__file__).read_bytes()
                ).hexdigest()
        if self.depth.hoi == "r1-ada":
            self.ada = hoi_curriculum.AdaptiveMask(
                self.command.stratum_visits, len(self.ids), self.device, self.hoi_preflight
            )
        if self.depth.hoi not in ("disabled", "r0"):
            self.hoi = self.wm_env.hoi = HOIDepth(self.depth.hoi, train_cfg["seed"], self.rank, self.device)
            self.hoi_episode = torch.zeros(len(self.ids), 3, device=self.device, dtype=torch.int32)
            self.hoi_counts = torch.zeros(11, device=self.device)
            if self.hoi_preflight:
                self.wm_env.hoi_audit = torch.zeros(4, device=self.device)
        if self.depth.architecture == "t4":
            self.wm_env.journal = FeatureJournal(steps, len(self.ids), self.device)
        self.probes = TemporalProbes(steps, min(len(self.ids), 4), self.device, self.depth.prefix)

    def collection_actor_input(self, state, record):
        step = record["episode_step"]
        reset = (step == 0) | ~self.exposed
        ids = self.ids[reset | (step % self.depth.period == 0)]
        ada = getattr(self, "ada", None)
        if ada is not None:
            progress = ada.begin(reset, record, self.current_learning_iteration)
        elif getattr(self, "hoi_scratch", False):
            tick = hoi_curriculum.clock(self.depth.hoi, self.current_learning_iteration, self.hoi_preflight)
            progress = hoi_curriculum.schedule(self.depth.hoi, tick)
            if self.hoi_preflight:
                spec = (-progress - 1) // 8192
                self.hoi_targets = {"HOI/target_rate": (spec % 512) / 1000, "HOI/target_cap": spec // 512}
        elif getattr(self, "hoi", None) is not None:
            progress = (
                RAMP
                if getattr(self, "hoi_preflight", False)
                else min(RAMP, max(0, self.current_learning_iteration - START))
            )
        for group in ids.split(self.depth.chunk):
            if not len(group):
                continue
            fresh = reset[group]
            pose = state[group]
            if getattr(self, "hoi", None) is not None:
                episode = self.hoi_episode[group]
                episode[:, 0] = group
                episode[:, 1] = torch.where(fresh, self.collection_steps, episode[:, 1])
                code = progress[group] if torch.is_tensor(progress) else progress
                episode[:, 2] = torch.where(fresh, code, episode[:, 2])
                self.hoi_episode[group] = episode
                raw, params, changed = self.hoi.render(self.renderer, pose, episode, step[group] // self.depth.period)
                if ada is not None:
                    ada.assign(group, fresh, params[:, 12] > 0)
                area, kind = params[:, 15], params[:, 17]
                self.hoi_counts += torch.stack(
                    (
                        torch.ones_like(area),
                        (params[:, 11] > 0).float(),
                        (area > 0).float(),
                        area / 1536,
                        changed.float().mean((1, 2)),
                        ((area > 0) & (area <= 230)).float(),
                        ((area > 230) & (area <= 460)).float(),
                        (area > 460).float(),
                        (kind == 1).float(),
                        (kind == 3).float(),
                        ((params[:, 11] == 0) & (area > 0)).float(),
                    )
                ).sum(1)
            else:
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
        if getattr(self, "hoi", None) is not None:
            record["hoi_episode"] = ordinary(self.hoi_episode)
        self.probes.record(self, self.observation)
        return actor_observation(self.observation, self.held)

    def check_hoi_source(self, payload, path, expected):
        """Allow only the explicit 50k depth protocol change. Keep the common strict comparison."""
        saved = payload["contract"]
        migrate = self.train_cfg.get("hoi_migrate", False)
        if getattr(self, "hoi_scratch", False):
            if saved.get("hoi_protocol", {}).get("source") != "scratch" or migrate:
                raise ValueError("Scratch can only resume a matching scratch checkpoint")
            return saved  # pgmt_checkpoint compares the complete contract next.
        if migrate:
            if (
                "hoi_protocol" in saved
                or "hoi" in saved["depth"]
                or "depth_mode" in saved["depth"]
                or payload["iteration"] != START
                or not payload["warmup_complete"]
                or saved["depth_schema"] != "temporal-e0-ln-v2"
            ):
                raise ValueError("HOI migration needs an original v2 50k temporal checkpoint")
            # D0Runner seeds rank 0's CUDA depth generator with the run seed + 8137.
            depth_rng = payload["rank_states"][0]["generators"]["depth"]
            if self.train_cfg["seed"] + 8137 != depth_rng[:8].cpu().view(torch.int64).item():
                raise ValueError("HOI seed differs from the v2 depth generator")
            with open(path, "rb") as handle:
                source = hashlib.file_digest(handle, "sha256").hexdigest()
            protocol = expected["hoi_protocol"] | dict(source=source)
            depth = saved["depth"] | dict(hoi=self.depth.hoi, depth_mode="near")
            saved = saved | dict(depth=depth, hoi_protocol=protocol)
            if self.rank == 0:
                print(f"HOI migration {source} -> {self.depth.hoi}, near, no blur, start {START}")
        else:
            source = saved.get("hoi_protocol", {}).get("source")
            if source == "scratch":
                raise ValueError("Scratch checkpoints cannot resume in migration mode")
            # Only this exact pair is v2-compatible. The new branch consumes negative codes only.
            old = "840e5eeadc4ed0ee272d823a7edd8ab8f5a28130d515cce6676196013969a9ec"
            new = "cb997cb1d6f3f94f6f4e4419ac70318c0cef47421a762823e638bc96a0e3c518"
            proto = saved.get("hoi_protocol", {})
            if proto.get("augmentation_sha256") == old and expected["hoi_protocol"].get("augmentation_sha256") == new:
                saved = saved | dict(hoi_protocol=proto | dict(augmentation_sha256=new))
            if not source or payload["iteration"] < START:
                raise ValueError("Use agent.hoi_migrate=true only for the first migration from v2")
        expected["hoi_protocol"]["source"] = source
        if saved == expected:
            self.hoi_source = source
        return saved

    def _prepare_training(self):
        if self.depth.hoi != "disabled" and self.hoi_source is None:
            raise ValueError("HOI requires --resume from a migrated run or explicit agent.hoi_migrate=true from v2")
        if self.hoi_preflight:
            start = 0 if self.hoi_scratch else START
            expected = 60 if self.current_learning_iteration == start else 30
            if self.current_learning_iteration not in (start, start + 60) or self._remaining_iterations != expected:
                raise ValueError("HOI preflight requires exactly 60 updates followed by 30")
        super()._prepare_training()

    def _finish_collection(self):
        super()._finish_collection()
        if getattr(self, "hoi", None) is not None:
            names = (
                "nominal",
                "mask",
                "requested_area",
                "effective_area",
                "small",
                "medium",
                "large",
                "short",
                "whole",
                "mask_only",
            )
            if dist.is_initialized():
                dist.all_reduce(self.hoi_counts)
            fractions = self.hoi_counts[1:] / self.hoi_counts[0].clamp_min(1)
            self.hoi_metrics = dict(zip(("HOI/" + name for name in names), fractions.unbind(), strict=True))
            self.hoi_metrics["HOI/exposures"] = self.hoi_counts[0].clone()
            self.hoi_counts.zero_()

    def _combine_metrics(self, metrics, wm, policy):
        result = super()._combine_metrics(metrics, wm, policy) | getattr(self, "hoi_metrics", {})
        result.update(getattr(self, "hoi_targets", {}))
        if self.ada is not None and self.warmup_complete:
            tick = self.current_learning_iteration + 1
            # Leave a partial window at update 60 to exercise rank-local pending counts on resume.
            interval = 11 if self.hoi_preflight else hoi_curriculum.INTERVAL
            if (self.hoi_preflight or tick > hoi_curriculum.NOMINAL_RAMP) and tick % interval == 0:
                result.update(self.ada.adjust())
        if hasattr(self.wm_env, "hoi_audit"):
            counts = self.wm_env.hoi_audit
            if dist.is_initialized():
                dist.all_reduce(counts)
            result["HOI/imagined_mask"] = counts[1] / counts[0].clamp_min(1)
            result["HOI/imagined_area"] = counts[2] / (1536 * counts[0].clamp_min(1))
            result["HOI/imagined_nominal"] = counts[3] / counts[0].clamp_min(1)
            counts.zero_()
        return result

    def _capture_transition(self, dt):
        # Preserve true physical successors. C does not train on terminal visual successors.
        PGMTSuperMimicRunner._capture_transition(self, dt)
        if self.ada is not None:
            self.ada.terminal(self.env.unwrapped.termination_manager, self.command)

    def checkpoint_extra_contract(self):
        contract = super().checkpoint_extra_contract()
        if self.depth.hoi == "disabled":
            contract["depth"].pop("hoi")
        else:
            contract["hoi_protocol"] = dict(
                version=3 if self.hoi_scratch else 2,
                start=0 if self.hoi_scratch else START,
                ramp=hoi_curriculum.NOMINAL_RAMP if self.hoi_scratch else (1 if self.hoi_preflight else RAMP),
                preflight=self.hoi_preflight,
                augmentation_sha256=self.hoi_digest,
                seed=self.train_cfg["seed"],
                source=self.hoi_source,
            )
        if self.depth.depth_mode == "v2":
            # Keep exact contract equality for explicit resumes of unversioned v2 checkpoints.
            contract["depth"].pop("depth_mode")
        return contract | dict(depth_schema="temporal-e0-ln-v2", temporal_replay="packed-8-v1")

    def restore_depth(self, saved):
        super().restore_depth(saved)
        if self.hoi_scratch:
            self.refill_steps = self.options.collection.replay_steps
            self.world_model_learner.hoi_stream_refill = True
        self.memory.zero_()
        if getattr(self, "hoi", None) is not None:
            self.hoi_episode.zero_()
            self.hoi_counts.zero_()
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
