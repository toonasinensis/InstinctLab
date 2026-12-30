"""Re-evaluate only the selected survival terms, on the original imagined path."""

import torch

from ..envs.pgmt_world_model_env import match_rollout
from .pgmt_learner_utils import compile_function


def survival_rows(risk):
    """Select 1/32 of the windows per block, prioritizing uncertain survival."""
    width = 2048 if len(risk) % 2048 == 0 else len(risk)
    scores = (risk * (1 - risk)).view(-1, width)
    offsets = torch.arange(len(scores), device=risk.device)[:, None] * width
    return (scores.topk(width // 32, sorted=False).indices + offsets).flatten()


class SurvivalReplay:
    def __init__(self, wm, device, compile_enabled):
        self.wm = wm
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.step = compile_function(self._step, compile_enabled)
        self.survival = compile_function(wm.mdp.soft_survival, compile_enabled)

    def _step(
        self, state, history, support, previous, action, obs, context, ids, prop_noise, obs_noise, path, clearance
    ):
        result = self.wm.transition(
            state,
            history,
            support,
            previous,
            action,
            obs,
            context,
            ids,
            prop_noise,
            obs_noise,
            replay=path,
            clearance=clearance,
        )
        state, history, support, action, _, obs, _, _ = result[:8]
        return state, history, support, obs, action, result[8] if clearance is not None else None

    def __call__(self, learner, inputs, clip):
        rows = clip["rows"]
        wm = self.wm
        state, history, support, previous = (
            inputs["data", key][rows, 0] for key in ("state", "history", "support", "previous_action")
        )
        ids = inputs["data", "env_id"][rows]
        contexts = inputs["contexts"][:, rows]
        obs_noise = inputs["observation_noise"][:, rows]
        prop_noise = inputs["proprio_noise"][:, rows]
        obs, _ = wm.mdp.observations(state, history, support, contexts[0].to_dict(), obs_noise[0].to_dict())
        energy = torch.zeros_like(rows, dtype=torch.float32)
        threshold = clip["threshold"][rows]
        states, supports = [], []
        scan = wm.actor_scan
        clearance = wm.dynamics.foot_patch(state) if wm.share_foot_fk else None
        if scan is not None:
            scan_inputs, held = inputs["scan"][rows], None
        for i in range(learner.cfg.horizon):
            actor_obs = obs
            if hasattr(wm, "survival_observation"):
                obs, actor_obs = wm.survival_observation(obs, rows, i)
            if scan is not None:
                held = scan.rollout(scan_inputs, state, i, held)
                actor_obs = scan.observation(obs, held)
            action = learner.policy(actor_obs)
            action.register_hook(learner._suffix_hook(threshold, energy))
            state, history, support, obs, previous, clearance = self.step(
                state,
                history,
                support,
                previous,
                action,
                obs,
                contexts[i + 1].to_dict(),
                ids,
                prop_noise[i].to_dict(),
                obs_noise[i + 1].to_dict(),
                wm.replay_path(i, rows),
                clearance,
            )
            states.append(state)
            supports.append(support)
        keys = ("ref_position", "ref_rotation", "ref_body_position", "family", "level")
        ctx = {k: contexts[k][1:].transpose(0, 1).flatten(0, 1) for k in keys}
        ids = ids[:, None].expand(-1, learner.cfg.horizon).flatten()
        states = torch.stack(states, 1).flatten(0, 1)
        bodies = wm.bodies_forward(states, ids)
        surv = self.survival(states, torch.stack(supports, 1).flatten(), ctx, bodies)
        surv = surv.view(len(rows), -1)
        before, end = learner._discount_products(match_rollout(clip["survival"], surv))
        # Normalize by the entire batch. Only p(survive) is differentiated here.
        loss = -((before * clip["rewards"]).sum() + end.dot(clip["terminal"])) / len(clip["energy"])
        return loss, energy, (surv.detach() - clip["survival"]).abs().amax()
