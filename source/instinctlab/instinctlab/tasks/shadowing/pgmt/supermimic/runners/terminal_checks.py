"""Preserve the effects of Height187 bootstrap observations in SuperMimic."""

import math
import torch


def stateless_native_critic(env):
    """Allow collecting policy observations alone only for the standard stateless critic."""
    from ...mdp import terrain_observations as terrain

    terms = env.observation_manager._group_obs_term_cfgs.get("critic", ())
    return (
        len(terms) == 1
        and terms[0].func is terrain.critic_state
        and not terms[0].history_length
        and not terms[0].modifiers
        and terms[0].noise is None
        and not env.recorder_manager.active_terms
        and not env.monitor_manager.active_terms
    )


def height187_terminal_checks(env):
    """Only replace the standard, stateless Height187 observation terms.

    SuperMimic reads the terminal state in a pre-reset callback. The second
    history and flattened critic observation used by PPO are discarded.
    Custom terms and delay buffers fall back to the full observation manager.
    """
    from isaaclab.envs.mdp import observations as obs
    from isaaclab.utils.noise.noise_model import uniform_noise

    from ...mdp import terrain_observations as terrain

    allowed = {
        obs.projected_gravity,
        obs.base_ang_vel,
        obs.joint_pos_rel,
        obs.joint_vel_rel,
        obs.last_action,
        obs.generated_commands,
        terrain.orientation,
        terrain.clearance,
        terrain.velocity,
        terrain.bilinear_elevation,
        terrain.critic_state,
    }
    manager = env.observation_manager
    if set(manager.active_terms) != {"policy", "critic"} or any(manager._group_obs_term_delay_buffer.values()):
        return None
    shapes = []
    scans = 0
    for group, terms in manager._group_obs_term_cfgs.items():
        for cfg, dims in zip(terms, manager.group_obs_term_dim[group], strict=True):
            if cfg.func not in allowed or cfg.modifiers:
                return None
            if cfg.func is terrain.bilinear_elevation:
                scans += 1
            noise = cfg.noise
            if noise is None:
                continue
            # Config classes may retain a callable string reference.
            if noise.func is not uniform_noise and noise.func != "isaaclab.utils.noise.noise_model:uniform_noise":
                return None
            if not isinstance(noise.n_min, float) or not isinstance(noise.n_max, float):
                return None
            if noise.operation == "add" and noise.n_min == noise.n_max == 0:
                continue
            # uniform_noise draws one rand_like tensor *before* appending
            # history. Preserve each draw separately, including its full size.
            width, remainder = divmod(math.prod(dims), max(1, cfg.history_length))
            if remainder:
                return None
            shapes.append((env.num_envs, width))
    if scans != 1:
        return None

    def check():
        for shape in shapes:
            torch.rand(shape, dtype=torch.float32, device=env.device)
        # A terminal robot outside the atlas must still fail before reset.
        terrain.bilinear_elevation(env)

    return check
