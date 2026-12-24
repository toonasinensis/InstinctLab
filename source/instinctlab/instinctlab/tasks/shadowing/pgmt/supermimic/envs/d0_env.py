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
        if self.visual.cfg.mode == "C":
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
        z = self.data["z"][:, 0].float()
        self.visual_path = [z]
        if cfg.mode == "A":
            self.observation = torch.cat((self.observation, z, self.phase.float()), -1)
        if cfg.mode == "C":
            self.groups = (inputs["camera_ids"], inputs["camera_valid"])

    def get_observations(self):
        actor = actor_observation(self.observation, self.visual_path[-1])
        return TensorDict(dict(actor=actor, critic=self.current_features), batch_size=[len(self.ids)])

    def survival_observation(self, obs, rows, step):
        # B/C use exactly the original detached visual values. A must replay the indirect z -> physics path.
        z = self.visual_path[step][rows].detach()
        if self.visual.cfg.mode == "A":
            if step == 0:
                obs = torch.cat((obs, z, self.phase[rows].float()), -1)
            else:
                obs = torch.cat((obs[:, :-65], match_rollout(z, obs[:, -65:-1]), obs[:, -1:]), -1)
        return obs, actor_observation(obs, z)

    @torch.no_grad()
    def external_latent(self, state, step):
        cfg = self.visual.cfg
        previous = self.visual_path[-1]
        if step == self.horizon:
            return previous  # critic-only bootstrap
        if cfg.mode == "B":
            heights, _ = local_geometry(self.dynamics.terrain, state)
            with self.visual.amp(state):
                proposal = self.visual.predictor(pose_input(state, heights)).float()
            return torch.where((self.phase + step) % cfg.period == 0, proposal, previous)
        phase = step % cfg.period
        fresh, valid = self.groups[0][phase], self.groups[1][phase]
        z = previous.clone()
        for ids, mask in zip(fresh.split(cfg.chunk), valid.split(cfg.chunk), strict=True):
            proposal = self.visual.encode(self.renderer(state[ids]))
            z[ids] = torch.where(mask[:, None], proposal, previous[ids])
        return z

    def record_transition(self, result):
        next_z = (
            result[5][:, -65:-1]
            if self.visual.cfg.mode == "A"
            else self.external_latent(result[0], len(self.visual_path))
        )
        self.visual_path.append(next_z.detach().clone() if self.visual.cfg.mode == "A" else next_z.detach())
        return super().record_transition(result)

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
            )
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
