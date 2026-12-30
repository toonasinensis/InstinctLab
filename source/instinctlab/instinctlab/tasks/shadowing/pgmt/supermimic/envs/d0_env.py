"""D0 imagination retains H's privileged critic and differentiable physical path."""

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint

from ..learners.d0_joint import joint
from ..perception.d0 import actor_observation, local_geometry, pose_input
from .pgmt_world_model_env import PGMTWorldModelEnv, match_rollout


class D0Env(PGMTWorldModelEnv):
    def prepare(self, data, generator, *, defer_contexts=False):
        inputs = super().prepare(data, generator, defer_contexts=defer_contexts)
        if self.visual.cfg.mode in ("C", "D"):
            inputs["camera_ids"], inputs["camera_valid"] = self.camera_groups(data["episode_step"][:, 0])
        return inputs

    def camera_groups(self, step):
        cfg = self.visual.cfg
        phase = (-step) % cfg.period
        counts = torch.stack([(phase == i).sum() for i in range(cfg.period)])
        peak = counts.max()
        # Capture decisions must match across ranks, including when one rank is imbalanced.
        if dist.is_initialized():
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        self.max_phase_batch = int(peak)
        self.graph_overflow = self.max_phase_batch > cfg.chunk
        width = self.max_phase_batch if self.graph_overflow else min(len(step), cfg.chunk)
        offsets = counts.cumsum(0) - counts
        columns = torch.arange(width, device=step.device)
        ids = phase.argsort()[(offsets[:, None] + columns) % len(step)]
        return ids, columns < counts[:, None]

    def _on_reset(self, inputs):
        super()._on_reset(inputs)
        cfg = self.visual.cfg
        self.phase = self.data["episode_step"][:, :1] % cfg.period
        if cfg.mode == "D":
            # The replay row can be up to four steps after the last exposure.
            # Render that exposure, never the current pose or a stale actor latent.
            self.frames = []
            self.frame_rows = []
            self.frame_count = 0
            pose = self.data["camera_pose"][:, 0]
            z = torch.cat([self._encode_frame(part) for part in pose.split(cfg.chunk)])
            self.frame_rows.append(torch.arange(len(pose), device=pose.device))
        else:
            z = self.data["z"][:, 0].float()
        self.visual_path = [z]
        if cfg.mode == "A":
            self.observation = torch.cat((self.observation, z, self.phase.float()), -1)
        if cfg.mode in ("C", "D"):
            self.groups = (inputs["camera_ids"], inputs["camera_valid"])

    def _encode_frame(self, pose):
        raw = self.renderer(pose.detach())
        self.frames.append(raw)
        self.frame_count += len(raw)
        if torch.is_grad_enabled():
            return checkpoint(self.visual.encode, raw, use_reentrant=False, preserve_rng_state=False)
        return self.visual.encode(raw)

    def release_rollout(self):
        super().release_rollout()
        if self.visual.cfg.mode == "D":
            self.frames = self.frame_rows = self.survival_z = None

    def get_observations(self):
        actor = actor_observation(self.observation, self.visual_path[-1], policy_gradient=self.visual.cfg.mode == "D")
        return TensorDict(dict(actor=actor, critic=self.current_features), batch_size=[len(self.ids)])

    def survival_observation(self, obs, rows, step):
        # B/C use exactly the original detached visual values. A must replay the indirect z -> physics path.
        z = self.visual_path[step][rows].detach()
        if self.visual.cfg.mode == "D":
            # Primary backward has consumed its graph. Re-encode only selected rows
            # from the exact same held images and match the original numerical path.
            if step == 0:
                index = torch.stack(self.frame_rows)[:, rows]
                raw = torch.cat(self.frames)[index.flatten()]
                self.survival_z = self.visual.encode(raw).view(*index.shape, 64)
            replay = match_rollout(z, self.survival_z[step])
            return obs, actor_observation(obs, replay, policy_gradient=True)
        if self.visual.cfg.mode == "A":
            if step == 0:
                obs = torch.cat((obs, z, self.phase[rows].float()), -1)
            else:
                obs = torch.cat((obs[:, :-65], match_rollout(z, obs[:, -65:-1]), obs[:, -1:]), -1)
        return obs, actor_observation(obs, z)

    def external_latent(self, state, step, history=None):
        cfg = self.visual.cfg
        previous = self.visual_path[-1]
        if step == self.horizon:
            return previous  # critic-only bootstrap
        if cfg.mode == "B":
            return self._predict_latent(state, step, previous)
        if cfg.mode == "D":
            frame_rows = self.frame_rows[-1].clone()
        phase = step % cfg.period
        fresh, valid = self.groups[0][phase], self.groups[1][phase]
        z = previous.clone()
        for ids, mask in zip(fresh.split(cfg.chunk), valid.split(cfg.chunk), strict=True):
            if cfg.mode == "D":
                offset = self.frame_count
                proposal = self._encode_frame(state[ids])
                indices = offset + torch.arange(len(ids), device=ids.device)
                frame_rows[ids] = torch.where(mask, indices, frame_rows[ids])
            else:
                # Warp inspects requires_grad even on views under no_grad. Keep
                # the raycast out of autograd without detaching the dynamics.
                proposal = self.visual.encode(self.renderer(state.detach()[ids]))
            z[ids] = torch.where(mask[:, None], proposal, previous[ids])
        if cfg.mode == "D":
            self.frame_rows.append(frame_rows)
        return z

    @torch.no_grad()
    def _predict_latent(self, state, step, previous):
        cfg = self.visual.cfg
        heights, _ = local_geometry(self.dynamics.terrain, state)
        with self.visual.amp(state):
            proposal = self.visual.predictor(pose_input(state, heights)).float()
        return torch.where((self.phase + step) % cfg.period == 0, proposal, previous)

    def record_transition(self, result, *, represent=True):
        next_z = (
            result[5][:, -65:-1]
            if self.visual.cfg.mode == "A"
            else self.external_latent(result[0], len(self.visual_path), result[1])
        )
        if self.visual.cfg.mode == "A":
            next_z = next_z.detach().clone()
        elif self.visual.cfg.mode != "D":
            next_z = next_z.detach()
        self.visual_path.append(next_z)
        return super().record_transition(result, represent=represent)

    def transition(
        self,
        state,
        history,
        support,
        previous_action,
        action,
        observation,
        context,
        ids,
        proprio_noise,
        observation_noise,
        replay=None,
        clearance=None,
    ):
        if self.visual.cfg.mode != "A":
            return super().transition(
                state,
                history,
                support,
                previous_action,
                action,
                observation,
                context,
                ids,
                proprio_noise,
                observation_noise,
                replay,
                clearance=clearance,
            )
        if clearance is not None:
            raise ValueError("The joint depth model computes its own foot patch")
        if replay is not None:
            rows, actions, states, supports = replay
            action = match_rollout(actions[rows], action)
        args = (
            self.dynamics,
            state,
            action,
            previous_action,
            observation[:, self.mdp.observation_layout["terrain"]].contiguous(),
            self.xi[ids],
            observation[:, -65:-1].contiguous(),
            observation[:, -1:].contiguous(),
        )
        if replay is None and self.execution.wm_recompute and torch.is_grad_enabled():
            successor, logits, z, phase = checkpoint(
                joint, *args, use_reentrant=False, preserve_rng_state=False, early_stop=False
            )
        else:
            successor, logits, z, phase = joint(*args)
        if replay is not None:
            successor = match_rollout(states[rows], successor)
        result = self.finish_transition(
            successor,
            logits,
            history,
            support,
            action,
            context,
            ids,
            proprio_noise,
            observation_noise,
            replay_support=None if replay is None else supports[rows],
        )
        return (*result[:5], torch.cat((result[5], z, phase), -1), *result[6:])
