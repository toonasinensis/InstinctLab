"""Atomic checkpoints with explicit ownership and a legacy inference export."""

import torch
from dataclasses import asdict
from pathlib import Path

from instinctlab.tasks.shadowing.pgmt.selection import TERRAIN_FAMILIES, rename_legacy_stair_columns

SCHEMA = "pgmt-supermimic-upstream-v2"


def environment_state(runner):
    c, terrain = runner.command, runner.env.unwrapped.scene.terrain
    return dict(
        failures=c.stratum_failure,
        visits=c.stratum_visits,
        levels=terrain.terrain_levels,
        types=terrain.terrain_types,
        original_types=c.original_types,
        original_levels=c.original_levels,
        original_curriculum=c.original_curriculum,
        original_randomize=c.original_randomize,
        flat_warmup_active=c.flat_warmup_active,
    )


def restore_environment(runner, state, *, restart_box_levels=False):
    c, terrain = runner.command, runner.env.unwrapped.scene.terrain
    c.stratum_failure.copy_(state["failures"])
    c.stratum_visits.copy_(state["visits"])
    terrain.terrain_levels.copy_(state["levels"])
    terrain.terrain_types.copy_(state["types"])
    c.original_types.copy_(state["original_types"])
    c.original_levels.copy_(state["original_levels"])
    if restart_box_levels:
        column = c.terrain.column_names.index("boxes")
        terrain.terrain_levels[terrain.terrain_types == column] = 0
        c.original_levels[c.original_types == column] = 0
        family = TERRAIN_FAMILIES["boxes"]
        c.stratum_failure[family].zero_()
        c.stratum_visits[family].zero_()
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    for name in ("original_curriculum", "original_randomize", "flat_warmup_active"):
        setattr(c, name, state[name])
    c.cfg.enable_terrain_curriculum = c.original_curriculum and not c.flat_warmup_active
    c.cfg.randomize_terrain_on_reset = c.original_randomize and not c.flat_warmup_active
    c.metrics["flat_warmup"].fill_(float(c.flat_warmup_active))
    c.started.zero_()
    runner.env.unwrapped.termination_manager.terminated.zero_()
    runner.observation, _ = runner.env.reset()
    runner.logger.episode_rewards.running.zero_()
    runner.replay_buffer.clear()


def contract(runner):
    return dict(
        **runner.checkpoint_extra_contract(),
        options=asdict(runner.options),
        policy=runner.train_cfg["policy"],
        num_envs=runner.env.num_envs,
        sampling=runner.command.sampling_contract,
        rewards=runner.rewards.contract,
        contact=runner.train_cfg["foot_contact"],
        analytic=runner.train_cfg["analytic_foot"],
        flat_warmup_updates=runner.train_cfg["flat_warmup_updates"],
        termination_softness=runner.train_cfg["termination_softness"],
    )


def save(runner, path, **extra):
    path = Path(path)
    payload = dict(
        schema=SCHEMA,
        contract=contract(runner),
        policy=runner.policy_learner.state_dict(),
        world_model=runner.world_model_learner.state_dict(),
        environment=environment_state(runner),
        normalizers={key: module.state_dict() for key, module in runner.normalizers.items()},
        generators={key: generator.get_state() for key, generator in runner.generators.items()},
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(runner.device),
        iteration=runner.current_learning_iteration,
        learner_round=runner.learner_round,
        warmup_complete=runner.warmup_complete,
        collection_steps=runner.collection_steps,
        step_accumulator=runner.step_accumulator,
        normalize_during_warmup=runner.normalize_during_warmup,
    )
    # Existing evaluation/play readers can extract the raw or EMA actor as before.
    output = dict(
        supermimic=payload,
        **extra,
        iter=runner.current_learning_iteration,
        model_state_dict={"actor." + key: value for key, value in runner.actor.state_dict().items()},
        **{key + "_normalizer_state_dict": normalizer.state_dict() for key, normalizer in runner.normalizers.items()},
        infos=dict(
            schema=runner.env.unwrapped.cfg.mdp_schema,
            sampling_contract=runner.command.sampling_contract,
            user=dict(foot_contact=runner.train_cfg["foot_contact"], analytic_foot=runner.train_cfg["analytic_foot"]),
        ),
        scan187=dict(
            actor_ema=runner.policy_learner.ema.state_dict(),
            ema_updates=runner.policy_learner.actor_updates,
            scan=runner.env.unwrapped.cfg.height_scan,
            heightfield_resolution=runner.env.unwrapped.cfg.heightfield_resolution,
        ),
        bptt=dict(
            actor_updates=runner.policy_learner.actor_updates,
            critic_updates=runner.policy_learner.critic_updates,
            value=runner.value.state_dict(),
        ),
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(output, temporary)
    temporary.replace(path)


def validate_resume_contract(saved, current, *, allow_flat_transition=False, both_in_flat_warmup=False):
    original = rename_legacy_stair_columns(saved["sampling"], current["sampling"])
    source, target = dict(original), dict(current["sampling"])
    transition = (
        allow_flat_transition and "flat_transition_terrain" in target and "flat_transition_terrain" not in source
    )
    if transition:
        layout = target.pop("flat_transition_terrain")
        if "boxes" in layout:
            old_columns, new_columns = source["terrain_columns"], target["terrain_columns"]
            if "boxes" not in old_columns and new_columns.count("boxes") == 1:
                previous_columns = ["rough" if name == "boxes" else name for name in new_columns]
                if previous_columns == old_columns:
                    target["terrain_columns"] = old_columns
        for sampling in (source, target):
            sampling.pop("off_platform_half_width", None)
            sampling["platform_spawn"] = {
                key: value for key, value in sampling["platform_spawn"].items() if key != "center_region_width"
            }
    if both_in_flat_warmup:
        source.pop("curriculum_motion_end_min_s", None)
        target.pop("curriculum_motion_end_min_s", None)
    saved = {**saved, "sampling": source}
    current = {**current, "sampling": target}
    if "zero_height_scan" in current["policy"]:
        saved["policy"] = {"zero_height_scan": False, **saved["policy"]}
    if saved != current:
        raise ValueError("Resume configuration differs; use explicit weight initialization for a changed experiment")
    return transition


def load(runner, path):
    payload = torch.load(path, map_location=runner.device, weights_only=True)["supermimic"]
    if payload["schema"] != SCHEMA:
        raise ValueError("Unsupported PGMT SuperMimic checkpoint schema")
    saved, current = payload["contract"], contract(runner)
    transition = validate_resume_contract(
        saved,
        current,
        allow_flat_transition=runner.train_cfg.get("resume_with_flat_transition_terrain", False),
        both_in_flat_warmup=payload["environment"]["flat_warmup_active"] and runner.command.flat_warmup_active,
    )
    runner.policy_learner.load_state_dict(payload["policy"])
    runner.world_model_learner.load_state_dict(payload["world_model"])
    for name, state in payload["normalizers"].items():
        runner.normalizers[name].load_state_dict(state)
    for name, state in payload["generators"].items():
        runner.generators[name].set_state(state.cpu())
    torch.set_rng_state(payload["torch_rng"].cpu())
    torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), runner.device)
    runner.current_learning_iteration = payload["iteration"]
    runner.learner_round = payload["learner_round"]
    runner.warmup_complete = payload["warmup_complete"]
    runner.collection_steps = payload["collection_steps"]
    runner.step_accumulator = payload["step_accumulator"]
    runner.normalize_during_warmup = payload["normalize_during_warmup"]
    restart_box_levels = (
        transition
        and "boxes" in current["sampling"]["terrain_columns"]
        and "boxes" not in saved["sampling"]["terrain_columns"]
    )
    restore_environment(runner, payload["environment"], restart_box_levels=restart_box_levels)
    if transition:
        print(
            f"[PGMT] Resumed on flat-transition terrain from iteration {runner.current_learning_iteration}", flush=True
        )
    # Simulator episodes/replay restart; model, optimizer, clocks and curriculum continue.


def initialize_legacy_weights(runner, path):
    """Explicit weight initialization; does not claim optimizer/replay continuation."""
    saved = torch.load(path, map_location=runner.device, weights_only=True)
    source = {
        key.removeprefix("actor."): value
        for key, value in saved["model_state_dict"].items()
        if key.startswith("actor.")
    }
    stage_one = saved.get("infos", {}).get("schema") == "pgmt-lafan-native-v1"
    if stage_one:
        target = runner.policy.network.state_dict()
        for key, value in target.items():
            if key in source:
                if key == "command_embedding.weight":
                    value.zero_()
                    value[:, : source[key].shape[-1]].copy_(source[key])
                else:
                    value.copy_(source[key])
            elif not key.startswith(("terrain_", "patch_offsets")):
                raise ValueError(f"Stage-one actor tensor missing: {key}")
        source = target
    runner.policy.network.load_state_dict(source)
    for name, normalizer in runner.normalizers.items():
        source = saved[name + "_normalizer_state_dict"]
        if stage_one and name == "policy":
            target = normalizer.state_dict()
            for key, value in target.items():
                if value.ndim and value.shape != source[key].shape:
                    value[..., : source[key].shape[-1]].copy_(source[key])
                else:
                    value.copy_(source[key])
            source = target
        normalizer.load_state_dict(source)
    runner.normalize_during_warmup = False
    if saved.get("supermimic", {}).get("schema") == SCHEMA:
        runner._dynamics.load_state_dict(saved["supermimic"]["world_model"]["model"])
    elif "supervised_wm" in saved:
        source = saved["supervised_wm"]["model"]
        mapped = {}
        for key, value in runner._dynamics.state_dict().items():
            old_key = key.removeprefix("representation.")
            if old_key == "nominal_error":
                mapped[key] = value
            elif old_key in source:
                mapped[key] = source[old_key]
            elif old_key == "root_com":
                mapped[key] = value
            else:
                raise ValueError(f"Legacy WM is missing {old_key}")
        runner._dynamics.load_state_dict(mapped)
    if "bptt" in saved:
        runner.value.load_state_dict(saved["bptt"]["value"])
    runner.policy_learner.ema.load_state_dict(saved.get("scan187", {}).get("actor_ema", runner.actor.state_dict()))
