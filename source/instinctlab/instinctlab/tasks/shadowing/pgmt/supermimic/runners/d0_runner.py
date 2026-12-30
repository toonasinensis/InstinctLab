"""Height187 training contract with online depth collection and split GPU replay."""

import torch
from dataclasses import asdict

from ...config.g1.pgmt_head_camera_cfg import head_camera_mount
from ..envs.d0_env import D0Env
from ..learners.d0_joint import JointLearner, JointValidation, enable_joint
from ..perception.d0 import D0Config, FrameReplay, JointReconstruction, PolicyVision, VisualLearner, actor_observation
from ..perception.d0_camera import DepthRenderer
from ..pgmt_sim_context import ordinary
from . import pgmt_checkpoint
from .pgmt_runner import PGMTSuperMimicRunner


class D0Runner(PGMTSuperMimicRunner):
    depth_actor = True
    imagination_type = D0Env
    config_type = D0Config
    visual_type = VisualLearner
    frames_type = FrameReplay

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.depth = self.config_type(**train_cfg["depth"])
        if train_cfg.get("initialize_checkpoint") or train_cfg.get("actor_scan_dr", {}).get("enabled"):
            raise ValueError("D0 is single-stage and has no Height187 actor sensor")
        if self.depth.mode == "A":
            self.validation_type = JointValidation
        super().__init__(env, train_cfg, log_dir, device)
        # Isaac Lab's seeding re-enables autotuning. Per-reset and per-phase CNN batches
        # have different sizes, so benchmarking every new shape stalls collection.
        torch.backends.cudnn.benchmark = False
        if abs(env.unwrapped.step_dt - 0.02) > 1e-6:
            raise ValueError("D0 requires 50 Hz control")
        urdf = self.command.reference.cfg.robot_model_path
        self.mount = head_camera_mount(urdf)
        self.renderer = DepthRenderer(urdf, self.command.robot.joint_names, self.command.terrain.mesh, self.device)
        n = len(self.ids)
        self.z_sums = torch.zeros(129, device=self.device)
        self.held = torch.zeros(n, 64, dtype=torch.half, device=self.device)
        self.valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.exposed = torch.zeros_like(self.valid)
        if self.depth.mode == "D":
            self.visual = PolicyVision(self.policy.network, self.depth, self.device)
            # Root pose, six unused velocities and 29 joint angles match the renderer layout.
            self.camera_pose = torch.zeros(n, 42, device=self.device)
        else:
            with torch.random.fork_rng(devices=[self.device]):
                torch.manual_seed(train_cfg["seed"] + 71527)
                self.visual = self.visual_type(
                    self.depth, self.device, capture=self._capture_actor and self.device.type == "cuda"
                )
            if self.visual.captured_step is not None and self.options.execution.stream_updates:
                # Each reconstruction's stats are cloned on the replay stream.
                # The EMA and the next rollout are ordered on that same stream.
                self.visual.captured_step.synchronize_on_replay = False
            self.generators["depth"] = torch.Generator(device=self.device).manual_seed(
                train_cfg["seed"] + self.rank + 8137
            )
            self.frames = self.frames_type(n, self.depth, self.device)
            self.version = torch.zeros(n, dtype=torch.int32, device=self.device)
            self.probes = DriftProbes(self.options.collection.replay_steps, min(n, 4), self.device)
        if self.depth.joint_reconstruction:
            with torch.random.fork_rng(devices=[self.device]):
                torch.manual_seed(train_cfg["seed"] + 71527)
                self.aux = JointReconstruction(self.depth, self.device)
            self.frames = self.frames_type(n, self.depth, self.device)
            self.generators["depth"] = torch.Generator(device=self.device).manual_seed(
                train_cfg["seed"] + self.rank + 8137
            )
        self.wm_env.renderer, self.wm_env.visual = self.renderer, self.visual

    def _build_world_model(self):
        wm = super()._build_world_model()
        if self.depth.mode == "A":
            with torch.random.fork_rng(devices=[self.device]):
                torch.manual_seed(self.train_cfg["seed"] + 71021)
                enable_joint(wm.dynamics, self.depth)
        return wm

    def _build_wm_learner(self):
        if self.depth.mode == "A":
            return JointLearner(
                self._dynamics,
                self.context,
                self.options.world_model,
                self.options.wm_optimizer,
                self.options.execution,
            )
        return super()._build_wm_learner()

    def _compile_dynamics(self, dynamics):
        if self.depth.mode != "A":
            super()._compile_dynamics(dynamics)
        # A is compiled in the joint WM loss and D0Env.transition.

    @torch.no_grad()
    def _refresh(self, state, ids, *, reset=False):
        for group in ids.split(self.depth.chunk):
            if not len(group):
                continue
            pose = state[group]
            image = self.renderer(pose)
            self.exposed[group] = True
            if self.depth.mode == "D":
                self.camera_pose[group] = pose[:, :42]
                if self.depth.joint_reconstruction:
                    self.frames.insert(
                        group, image, pose, self.terrain, tick=self.collection_steps + int(not reset), reset=reset
                    )
            else:
                self.frames.insert(
                    group, image, pose, self.terrain, tick=self.collection_steps + int(not reset), reset=reset
                )
                self.version[group] = self.visual.version
            self.held[group] = self.visual.encode(image).half()
            self.valid[group] = (image > 0).any((1, 2))
            z = torch.where(self.valid[group, None], self.held[group].float(), 0.0)
            self.z_sums[:64].add_(z.sum(0))
            self.z_sums[64:128].add_(z.square().sum(0))
            self.z_sums[-1].add_(self.valid[group].sum())

    def collection_actor_input(self, state, record):
        step = record["episode_step"]
        self._refresh(state, self.ids[(step == 0) | ~self.exposed], reset=True)
        self.due = (step + 1) % self.depth.period == 0
        if self.depth.mode == "D":
            # Own the row before _capture_transition overwrites the next exposure.
            record["camera_pose"] = ordinary(self.camera_pose)
        else:
            record.update(z=ordinary(self.held), image_valid=ordinary(self.valid), z_version=ordinary(self.version))
            self.probes.record(self, self.observation)
        return actor_observation(self.observation, self.held)

    def _capture_transition(self, dt):
        super()._capture_transition(dt)
        # Native observer runs before reset, even for a timeout or failure.
        self._refresh(self.terminal["next_state"], self.ids if self.depth.period == 1 else self.ids[self.due])
        if self.depth.mode == "A":
            self.terminal.update(
                next_z=ordinary(self.held),
                next_image_valid=ordinary(self.valid),
                next_z_version=ordinary(self.version),
                fresh=ordinary(self.due),
            )

    def _finish_collection(self):
        super()._finish_collection()
        if self.depth.ln:
            count = self.z_sums[-1].clamp_min(1)
            self.z_std = (
                ((self.z_sums[64:128] / count) - (self.z_sums[:64] / count).square()).clamp_min(0).sqrt().mean()
            )
            self.z_sums.zero_()
        else:
            self.policy.network.height_encoder.update(self.z_sums)
            self.z_std = self.policy.network.height_encoder.std.mean()

    def _update_policy(self, train_actor):
        if train_actor and self.depth.joint_reconstruction:
            eligible = self.options.world_model.training_ids(self.ids)
            self.depth_metrics.update(
                self.aux.prepare(self.policy_learner, self.frames, eligible, self.generators["depth"])
            )
        return super()._update_policy(train_actor)

    def _sample_wm_batches(self):
        if self.depth.mode == "D":
            self.depth_metrics = {"Depth/actor_z_std": self.z_std}
            return super()._sample_wm_batches()
        eligible = self.options.world_model.training_ids(self.ids)
        self.depth_metrics = self.visual.update(self.frames, eligible, self.generators["depth"])
        self.depth_metrics["Depth/actor_z_std"] = self.z_std
        if self.depth.mode == "A":
            self.world_model_learner.encoder_version = self.visual.version
        if self.learner_round % 100 == 0:
            self.depth_metrics.update(self.probes.measure(self))
        return super()._sample_wm_batches()

    def _combine_metrics(self, metrics, wm, policy):
        if self.depth.mode in ("C", "D") and hasattr(self.wm_env, "graph_overflow"):
            self.depth_metrics["Depth/phase_overflow"] = float(self.wm_env.graph_overflow)
            self.depth_metrics["Depth/max_phase_batch"] = self.wm_env.max_phase_batch
        return super()._combine_metrics(metrics, wm, policy) | self.depth_metrics

    def checkpoint_extra_contract(self):
        return super().checkpoint_extra_contract() | dict(
            depth=asdict(self.depth),
            camera=self.mount | dict(fov_deg=(87, 58), resolution=(64, 36), crop_xy=(8, 2), far_m=2.5),
            depth_schema=(
                ("d0-policy-ln-v1" if self.depth.mode == "D" else "d0-e0-ln-v1")
                if self.depth.ln
                else ("d0-policy-cnn-v1" if self.depth.mode == "D" else "d0-elu-mm-32x48-e0-v2")
            ),
        )

    def _cleanup(self):
        if self.depth.mode != "D":
            self.visual.reset_graph()
        super()._cleanup()

    def save(self, path):
        depth = {} if self.depth.mode == "D" else self.visual.state_dict()
        if self.depth.joint_reconstruction:
            depth["aux"] = self.aux.state_dict()
        pgmt_checkpoint.save(self, path, depth=depth)

    def get_inference_policy(self, device=None):
        from ..perception.d0_inference import D0Inference

        encoder = self.policy.network.encoder if self.depth.mode == "D" else self.visual.target
        return D0Inference(self.policy.eval(), encoder, self.depth, self.env.unwrapped, self.renderer)

    def restore_depth(self, saved):
        self.exposed.zero_()
        if self.depth.mode == "D":
            self.camera_pose.zero_()
            if self.depth.joint_reconstruction:
                self.aux.load_state_dict(saved["aux"])
                self.frames.count.zero_()
                self.frames.episode.zero_()
        else:
            self.visual.load_state_dict(saved)
            self.frames.count.zero_()
            self.frames.episode.zero_()
            self.probes.steps = 0
            self.version.zero_()
        self.z_sums.zero_()
        self.held.zero_()
        self.valid.zero_()
        if self.delayed is not None:
            self.delayed.pending = None


class DriftProbes:
    """A sparse journal of the held raw frames, paired with exactly the physical actor inputs at that time."""

    def __init__(self, capacity, width, device):
        self.steps, self.capacity = 0, capacity
        self.ids = torch.arange(width, device=device)
        self.raw = torch.empty(capacity, width, 32, 48, device=device, dtype=torch.int16)
        self.versions = torch.empty(capacity, width, device=device, dtype=torch.int32)
        self.z = torch.empty(capacity, width, 64, device=device, dtype=torch.float16)
        self.obs = torch.empty(capacity, width, 1678, device=device)

    def record(self, runner, observation):
        row = self.steps % self.capacity
        ids = (self.ids + 7 * self.steps) % len(runner.ids)
        last = (runner.frames.count[ids] - 1) % runner.frames.capacity
        self.raw[row] = runner.frames.image[last, ids]
        self.versions[row] = runner.version[ids]
        self.z[row] = runner.held[ids]
        self.obs[row] = observation[ids, :1678]
        self.steps += 1

    @torch.no_grad()
    def measure(self, runner):
        metrics = {}
        for name, age in (("new", 0), ("mid", self.capacity // 2), ("old", self.capacity - 1)):
            if self.steps <= age:
                continue
            row = (self.steps - 1 - age) % self.capacity
            current = runner.visual.encode(self.raw[row])
            cached = self.z[row].float()
            before = runner.policy.collect(actor_observation(self.obs[row], cached))
            after = runner.policy.collect(actor_observation(self.obs[row], current))
            metrics[f"Depth/{name}_versions"] = (runner.visual.version - self.versions[row]).float().mean()
            metrics[f"Depth/{name}_z_rms"] = (cached - current).square().mean().sqrt()
            metrics[f"Depth/{name}_action_rms"] = (before - after).square().mean().sqrt()
        return metrics
