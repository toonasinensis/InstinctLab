"""Atomic checkpoints with explicit ownership and a legacy inference export."""

import torch
import torch.distributed as dist
from dataclasses import asdict
from pathlib import Path

from ..config import DISTRIBUTED_CUDA_GRAPH_FLAGS, PolicyLearnerCfg

SCHEMA = "pgmt-supermimic-upstream-v2"


def environment_state(runner):
    c, terrain = runner.command, runner.env.unwrapped.scene.terrain
    return dict(
        **(c.return_sampler.state_dict() if getattr(c, "return_sampler", None) is not None else {}),
        **(dict(start_ema=runner.start_ema) if hasattr(runner, "start_ema") else {}),
        **({f"hoi_ada_{k}": v for k, v in runner.ada.state_dict().items()} if getattr(runner, "ada", None) else {}),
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


def restore_terrain_assignment(c, terrain, state):
    c.stratum_failure.copy_(state["failures"])
    c.stratum_visits.copy_(state["visits"])
    terrain.terrain_levels.copy_(state["levels"])
    terrain.terrain_types.copy_(state["types"])
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    c.original_types.copy_(state["original_types"])
    c.original_levels.copy_(state["original_levels"])
    for name in ("original_curriculum", "original_randomize", "flat_warmup_active"):
        setattr(c, name, state[name])
    c.cfg.enable_terrain_curriculum = c.original_curriculum and not c.flat_warmup_active
    c.cfg.randomize_terrain_on_reset = c.original_randomize and not c.flat_warmup_active
    c.metrics["flat_warmup"].fill_(float(c.flat_warmup_active))
    c.started.zero_()


@torch.inference_mode()
def restore_environment(runner, state):
    # Collection may have replaced terrain sampler buffers inside inference_mode.
    if getattr(runner, "ada", None):
        runner.ada.load_state_dict({k: state[f"hoi_ada_{k}"] for k in runner.ada.state_dict()})
    restore_terrain_assignment(runner.command, runner.env.unwrapped.scene.terrain, state)
    if getattr(runner.command, "return_sampler", None) is not None:
        runner.command.return_sampler.load_state_dict(state)
    if hasattr(runner, "start_ema"):
        runner.start_ema.copy_(state["start_ema"])
    runner.env.unwrapped.termination_manager.terminated.zero_()
    runner.observation, _ = runner.env.reset()
    runner.logger.episode_rewards.running.zero_()
    runner.replay_buffer.clear()


def contract(runner):
    options = asdict(runner.options)
    # Keep the previous checkpoint contract when these features are disabled.
    if not options["dynamics"]["foot_patch"]:
        del options["dynamics"]["foot_patch"]
    if not options["collection"]["freeze_after"]:
        del options["collection"]["freeze_after"]
    # These flags change how updates are launched, so they need not match on resume.
    for flag in DISTRIBUTED_CUDA_GRAPH_FLAGS:
        options["execution"].pop(flag, None)
    # Existing actor evaluators unpack execution into the older policy config.
    # Keep the existing options schema for older players and unmodified runs.
    precision = {
        flag: True for flag in ("wm_bf16", "actor_bf16", "critic_bf16") if options["execution"].pop(flag, False)
    }
    sparse = options["policy"]["window_clip_dynamic"] or options["policy"]["window_clip_split_survival"]
    settings = dict(
        **({"window_clip_fast": True} if sparse else {}),
        **runner.checkpoint_extra_contract(),
        options=options,
        policy=runner.train_cfg["policy"],
        num_envs=runner.env.num_envs,
        sampling=runner.command.sampling_contract,
        rewards=runner.rewards.contract,
        contact=runner.train_cfg["foot_contact"],
        analytic=runner.train_cfg["analytic_foot"],
        flat_warmup_updates=runner.train_cfg["flat_warmup_updates"],
        termination_softness=runner.train_cfg["termination_softness"],
    )
    settings.update(precision)
    return settings


def save(runner, path, **extra_state):
    path = Path(path)
    local = dict(
        environment=environment_state(runner),
        generators={key: generator.get_state() for key, generator in runner.generators.items()},
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(runner.device) if runner.device.type == "cuda" else None,
    )
    rank_states = None
    if runner.world_size > 1:
        local["environment"] = {
            key: value.cpu() if torch.is_tensor(value) else value for key, value in local["environment"].items()
        }
        rank_states = [None] * runner.world_size if runner.rank == 0 else None
        dist.gather_object(local, rank_states, dst=0)
        if runner.rank != 0:
            return
    payload = dict(
        schema=SCHEMA,
        contract=contract(runner),
        policy=runner.policy_learner.state_dict(),
        world_model=runner.world_model_learner.state_dict(),
        **local,
        normalizers={key: module.state_dict() for key, module in runner.normalizers.items()},
        terrain_input_samples=runner.terrain_input_samples,
        iteration=runner.current_learning_iteration,
        learner_round=runner.learner_round,
        warmup_complete=runner.warmup_complete,
        collection_steps=runner.collection_steps,
        step_accumulator=runner.step_accumulator,
        normalize_during_warmup=runner.normalize_during_warmup,
    )
    if rank_states is not None:
        payload["rank_states"] = rank_states
    # Existing evaluation/play readers can extract the raw or EMA actor as before.
    output = dict(
        supermimic=payload,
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
            heightfield_scan_mode=getattr(runner.env.unwrapped.cfg, "heightfield_scan_mode", "bilinear"),
            heightfield_grad_sigma=getattr(runner.env.unwrapped.cfg, "heightfield_grad_sigma", 0.0),
        ),
        bptt=dict(
            actor_updates=runner.policy_learner.actor_updates,
            critic_updates=runner.policy_learner.critic_updates,
            value=runner.value.state_dict(),
        ),
        **extra_state,
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(output, temporary)
    temporary.replace(path)


def load(runner, path):
    saved = torch.load(path, map_location=runner.device, weights_only=True)
    payload = saved["supermimic"]
    rank_states = payload.get("rank_states", [payload])
    if len(rank_states) != runner.world_size:
        raise ValueError(f"Checkpoint used {len(rank_states)} ranks; resume requires the same world size")
    saved_contract = payload["contract"]
    # Pre-clipping checkpoints used the default policy gradient without these fields.
    saved_policy = saved_contract["options"].get("policy", {})
    # Earlier R6 checkpoints stored the sparse algorithm marker in the policy config.
    if saved_policy.pop("window_clip_fast", False):
        saved_contract["window_clip_fast"] = True
    for key, default in asdict(PolicyLearnerCfg()).items():
        if key.startswith("window_clip") or key == "terminal_value_gradient":
            saved_policy.setdefault(key, default)
    expected_contract = contract(runner)
    # Old runs used the WM stride for both learners. Never silently resume into a different split.
    old_wm = saved_contract["options"].get("world_model", {})
    old_wm.setdefault("wm_holdout", True)
    old_wm.setdefault("delayed_validation", False)
    if "ssr" in saved_contract:
        saved_contract["ssr"].setdefault("holdout_stride", old_wm["holdout_stride"])
    # Activation checkpointing only changes which intermediates survive the forward pass.
    for settings in (saved_contract, expected_contract):
        execution = settings.get("options", {}).get("execution", {})
        for flag in (*DISTRIBUTED_CUDA_GRAPH_FLAGS, "actor_recompute", "wm_recompute"):
            execution.pop(flag, None)
        # Early WM-only checkpoints stored the flag beside the policy precision.
        if execution.pop("wm_bf16", False):
            settings["wm_bf16"] = True
    if expected_contract.get("wm_bf16", False):
        saved_contract["wm_bf16"] = True
    if "hoi_protocol" in expected_contract:
        saved_contract = runner.check_hoi_source(payload, path, expected_contract)
    if payload["schema"] != SCHEMA or saved_contract != expected_contract:
        raise ValueError("Resume configuration differs; use explicit weight initialization for a changed experiment")
    runner.policy_learner.load_state_dict(payload["policy"])
    runner.world_model_learner.load_state_dict(payload["world_model"])
    if hasattr(runner, "restore_depth"):
        runner.restore_depth(saved["depth"])
    for name, state in payload["normalizers"].items():
        runner.normalizers[name].load_state_dict(state)
    local = rank_states[runner.rank]
    for name, state in local["generators"].items():
        runner.generators[name].set_state(state.cpu())
    torch.set_rng_state(local["torch_rng"].cpu())
    if runner.device.type == "cuda":
        torch.cuda.set_rng_state(local["cuda_rng"].cpu(), runner.device)
    runner.terrain_input_samples = payload["terrain_input_samples"] if runner.options.collection.freeze_after else 0
    runner.current_learning_iteration = payload["iteration"]
    runner.learner_round = payload["learner_round"]
    runner.warmup_complete = payload["warmup_complete"]
    runner.collection_steps = payload["collection_steps"]
    runner.step_accumulator = payload["step_accumulator"]
    runner.normalize_during_warmup = payload["normalize_during_warmup"]
    restore_environment(runner, local["environment"])
    # Simulator episodes/replay restart; model, optimizer, clocks and curriculum continue.
    return saved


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
    if "supervised_wm" in saved:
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
