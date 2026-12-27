"""Run fixed protocol starts in the native training environment; store raw first-episode records."""

import hashlib
import json
import numpy as np
import platform
import re
import subprocess
import time
import torch
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import noise, spec, starts

TERRAINS = tuple(spec.GEOMETRY)
ERROR_FIELDS = (
    "err_upper_cm",
    "err_lower_cm",
    "err_all_cm",
    "world_upper_cm",
    "world_lower_cm",
    "world_all_cm",
    "root_cm",
    "root_xy_cm",
    "anchor_cm",
    "world_anchor_cm",
)
# Reference-only command terms whose resampling does nothing (ShadowingCommandBase._resample_command is a
# no-op) but whose timers draw from the global generator: the evaluator pins their timers after each reset.
REFERENCE_TIMER_TERMS = ("joint_pos_ref_command", "joint_vel_ref_command")


def environment_overrides(num_envs, seed, spawn_height_mode=None):
    """Protocol terrain atlas: one column per evaluated terrain, ten level rows, fixed episode length."""
    from ..config import EnvironmentOverrides

    return EnvironmentOverrides(
        num_envs=num_envs,
        episode_length_s=spec.HORIZON_STEPS / spec.CONTROL_HZ,
        seed=seed,
        terrain_columns=len(TERRAINS),
        terrain_proportions={name: 1.0 / len(TERRAINS) for name in TERRAINS},
        terrain_sampling_weights={},
        finish_flat_warmup=True,
        spawn_height_mode=spawn_height_mode,
    )


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def fingerprint(cfg):
    """Hashes of the configuration that defines scoring and observations, independent of file paths."""
    from ..config import canonical

    c = canonical(cfg)
    parts = dict(
        rewards=c.get("rewards"),
        terminations=c.get("terminations"),
        actions=c.get("actions"),
        observations=c.get("observations"),
        decimation=c.get("decimation"),
        sim=c.get("sim"),
        episode_length_s=c.get("episode_length_s"),
        terrain=c.get("scene", {}).get("terrain"),
    )
    # Legacy runs retain their original fingerprint. Do not pair different placement algorithms.
    spawn = c["commands"]["motion"].get("spawn_height_mode", "legacy")
    if spawn != "legacy":
        parts["spawn_height_mode"] = spawn
    return _sha(parts), _sha(c.get("rewards"))


def _hash(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def system_info(device):
    """Software and hardware identity recorded with every run and required to match in comparisons."""
    import importlib.metadata as md

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    def cmd(*args):
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    repo = Path(__file__).resolve().parents[9]
    dirty = cmd("git", "-C", str(repo), "status", "--porcelain", "--", "source/instinctlab/instinctlab/tasks")
    try:
        import warp

        warp_version = warp.__version__
    except ImportError:
        warp_version = None
    index = torch.device(device).index or 0
    try:
        uuid = str(torch.cuda.get_device_properties(index).uuid)
    except (AttributeError, RuntimeError, AssertionError):
        uuid = None
    driver = (cmd("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader") or "").splitlines()
    return dict(
        gpu=torch.cuda.get_device_name(index) if torch.cuda.is_available() else "cpu",
        gpu_uuid=uuid,
        driver=driver[0] if driver else None,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        warp=warp_version,
        newton=version("newton"),
        isaaclab=version("isaaclab"),
        python=platform.python_version(),
        host=platform.node(),
        code_commit=cmd("git", "-C", str(repo), "rev-parse", "HEAD"),
        code_dirty=bool(dirty),
    )


def training_info(checkpoint, saved):
    """Training seed and run identity from the checkpoint's own run directory (never from the command line)."""
    run_dir = Path(checkpoint).resolve().parent
    env_yaml = run_dir / "params" / "env.yaml"
    seed = config_sha = None
    if env_yaml.exists():
        text = env_yaml.read_text()
        match = re.search(r"^seed:\s*(-?\d+)\s*$", text, re.M)
        seed = int(match.group(1)) if match else None
        config_sha = hashlib.sha256(text.encode()).hexdigest()
    contract = saved.get("supermimic", {}).get("contract", {}).get("options", {}).get("seeds")
    return dict(
        training_seed=seed, training_component_seeds=contract, run_dir=str(run_dir), run_config_sha256=config_sha
    )


def load_any_policy(saved, num_actions, device, native=None, *, actor_weights="ema", encoder_weights="ema"):
    """SuperMimic checkpoints load through the training policy classes. Other formats need a loader here."""
    if "supermimic" in saved and "scan187" in saved:
        from ..policy import load_policy

        return load_policy(saved, num_actions, device, actor_weights, native=native, encoder_weights=encoder_weights)[0]
    raise NotImplementedError(
        "Only SuperMimic (scan187) checkpoints have a loader. Add one returning an object with "
        "collect(observation) -> action for PPO checkpoints."
    )


def _check_geometry(cfg):
    generator = cfg.scene.terrain.terrain_generator
    terrains = generator.sub_terrains
    for name in ("stairs_up", "stairs_down"):
        sub = terrains[name]
        span = min(generator.size) - 2 * sub.border_width
        rings = int((span - sub.platform_width) // (2 * sub.step_width)) + 1
        if abs(span - 2 * rings * sub.step_width - spec.STAIRS_PLATEAU_WIDTH_M) > 1e-9:
            raise ValueError(f"{name}: generated plateau differs from the protocol")
        if (
            abs(sub.platform_width - spec.STAIRS_PLATFORM_WIDTH_M) > 1e-9
            or abs(sub.step_width - spec.STAIRS_STEP_WIDTH_M) > 1e-9
        ):
            raise ValueError(
                f"{name}: platform {sub.platform_width} m / step width {sub.step_width} m differ from the protocol"
            )


def prepare(env, rows):
    """Checks and evaluation-only hooks shared by evaluate() and selfcheck(). Returns a context dict."""
    native = env.unwrapped
    c = native.command_manager.get_term("motion")
    terrain = native.scene.terrain
    if not c.cfg.randomize_platform_spawn:
        raise ValueError("Protocol spawn offsets require randomize_platform_spawn=True in the pinned task")
    if c.flat_warmup_active:
        c.finish_flat_warmup()
    _check_geometry(native.cfg)
    columns = {}
    for j, name in enumerate(c.terrain.column_names):
        columns.setdefault(name, j)
    missing = set(TERRAINS) - columns.keys()
    if missing:
        raise ValueError(f"Terrain atlas lacks columns {sorted(missing)}")
    files = [Path(p).name.removesuffix(".named.npz") for p in c.motion._all_motion_files]
    motion_index = {name: i for i, name in enumerate(files)}
    unknown = {r["clip"] for r in rows} - motion_index.keys()
    if unknown:
        raise ValueError(f"Clips missing from the task's motion buffer: {sorted(unknown)[:5]}")
    terms = list(native.termination_manager.active_terms)
    expected = set(spec.FAILURE_TERMS) | set(spec.TRUNCATION_TERMS)
    if set(terms) != expected:  # also proves initial_time_out is off
        raise ValueError(f"Active termination terms {sorted(terms)} differ from the protocol set {sorted(expected)}")
    for name in terms:
        if native.termination_manager._term_cfgs[terms.index(name)].time_out != (name in spec.TRUNCATION_TERMS):
            raise ValueError(f"{name}: wrong time_out flag for the protocol")
    for name in REFERENCE_TIMER_TERMS:
        native.command_manager.get_term(name)  # raises if absent
    context = noise.NoiseContext()
    installed = noise.install(native.observation_manager, context)
    current = [None]
    native.add_transition_observer(lambda dt: current[0] is not None and current[0](dt))
    return dict(
        native=native,
        c=c,
        terrain=terrain,
        columns=columns,
        motion_index=motion_index,
        terms=terms,
        noise=context,
        noise_terms=installed,
        current=current,
    )


def chunks_of(rows, n):
    """Deterministic batching: consecutive cases, the last batch padded by repeating its first case."""
    out = []
    for k in range(0, len(rows), n):
        real = list(range(k, min(k + n, len(rows))))
        out.append((real, real + [real[0]] * (n - len(real))))
    return out


def batch_layout_hash(rows, n):
    return starts.order_hash([rows[i]["case_id"] for _, ids in chunks_of(rows, n) for i in ids])


def reset_batch(env, ctx, rows, ids, eval_seed, record_steps):
    """Force the batch's starts, reseed, reset, pin reference timers. Returns the initial-state hash."""
    native, c, terrain, columns = ctx["native"], ctx["c"], ctx["terrain"], ctx["columns"]
    device = native.device
    sel = [rows[i] for i in ids]
    types = torch.tensor([columns[r["terrain"]] for r in sel], device=device)
    levels = torch.tensor([r["level"] for r in sel], device=device)
    terrain.terrain_types.copy_(types)
    terrain.terrain_levels.copy_(levels)
    terrain.env_origins.copy_(terrain.terrain_origins[levels, types])
    motion = torch.tensor([ctx["motion_index"][r["clip"]] for r in sel], device=device)
    frame = torch.tensor([r["frame"] for r in sel], device=device)
    c.forced_starts = dict(
        motion=motion,
        frame=frame,
        yaw=torch.tensor([r["yaw"] for r in sel], device=device, dtype=torch.float32),
        spawn_xy=torch.tensor([[r["spawn_x"], r["spawn_y"]] for r in sel], device=device, dtype=torch.float32),
    )
    c.started.zero_()
    ctx["noise"].begin(torch.tensor([r["case_id"] for r in sel], device=device, dtype=torch.int64), record_steps)
    native.seed(eval_seed)
    observation, _ = env.reset()
    for name in REFERENCE_TIMER_TERMS:
        term = native.command_manager.get_term(name)
        term.time_left.fill_(float(term.cfg.resampling_time_range[1]))
    if not torch.equal(c.frame_ids, c.label_starts[motion] + frame):
        raise AssertionError("Forced start frames were not applied")
    if not (torch.equal(terrain.terrain_types, types) and torch.equal(terrain.terrain_levels, levels)):
        raise AssertionError("Terrain assignment changed during reset")
    robot = native.scene["robot"].data
    state = (
        robot.root_state_w.torch,
        c.robot_joint_pos,
        c.robot_joint_vel,
        c.offset,
        c.rotation,
        c.terrain.support_z,
        observation,
    )
    return observation, state


def evaluate(
    env, rows, checkpoints, outputs, eval_seed, run_meta, log=print, *, actor_weights="ema", encoder_weights="ema"
):
    """Evaluate every checkpoint on rows (one replicate, table order). run_meta: table and subset identity."""
    from ..metrics import EpisodeMetrics

    ctx = prepare(env, rows)
    native, c, terms = ctx["native"], ctx["c"], ctx["terms"]
    n, device = native.num_envs, native.device
    batches = chunks_of(rows, n)
    config_fp, reward_fp = fingerprint(native.cfg)
    system = system_info(device)
    results = []
    for path, out in zip(checkpoints, outputs):
        out = Path(out)
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} is not empty: every execution writes a fresh directory")
        # Identity of this physical execution (distinct from the checkpoint identity).
        execution_id = uuid.uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        with open(path, "rb") as f:
            checkpoint_sha = hashlib.file_digest(f, "sha256").hexdigest()
        record = {
            k: np.zeros(len(rows))
            for k in ("steps", "reward", "failed", "noise_checksum", "action0_checksum", *ERROR_FIELDS)
        }
        record.update({"flag_" + t: np.zeros(len(rows), bool) for t in terms})
        record["case_id"] = np.array([r["case_id"] for r in rows])
        initial = []
        started = time.monotonic()
        for real, ids in batches:
            observation, state = reset_batch(env, ctx, rows, ids, eval_seed, spec.HORIZON_STEPS)
            k = len(real)
            initial.append(_hash(t[:k] for t in state))
            policy = load_any_policy(
                saved, env.num_actions, device, native, actor_weights=actor_weights, encoder_weights=encoder_weights
            )
            metric = EpisodeMetrics(native, record_trace=False)
            ctx["current"][0] = metric
            with torch.inference_mode():
                for step in range(1, spec.HORIZON_STEPS + 1):
                    action = policy.collect(observation)
                    if not torch.isfinite(action).all():
                        raise FloatingPointError("Nonfinite action")
                    if step == 1:
                        weights = torch.arange(1, action.shape[1] + 1, device=device, dtype=torch.float64)
                        action0 = (action.double() * weights).sum(-1)
                    ctx["noise"].step = step
                    observation, *_ = env.step(action)
                    if metric.finished.all():
                        break
            ctx["current"][0] = None
            # time_out ends every episode at 500 steps, so nothing can still be running.
            if not metric.finished.all():
                raise AssertionError("Some episodes did not finish within the horizon")
            take = np.asarray(real)
            record["steps"][take] = metric.steps[:k].cpu().numpy()
            record["reward"][take] = metric.reward[:k].cpu().numpy()
            record["failed"][take] = metric.failed[:k].cpu().numpy()
            record["noise_checksum"][take] = ctx["noise"].record[:, :k].sum(0).cpu().numpy()
            record["action0_checksum"][take] = action0[:k].cpu().numpy()
            means = (metric.sums / metric.steps.clamp_min(1)[:, None]).cpu().numpy()
            for j, name in enumerate(ERROR_FIELDS):
                record[name][take] = means[:k, j]
            for j, t in enumerate(metric.terms):
                record["flag_" + t][take] = metric.flags[:k, j].cpu().numpy()
            log(f"PROTOCOL {Path(path).name} cases {take[0]}-{take[-1]} done")
        c.forced_starts = None
        valid = int(
            np.sum(np.isfinite(record["reward"]) & (record["steps"] >= 1) & (record["steps"] <= spec.HORIZON_STEPS))
        )
        if valid != len(rows):
            raise AssertionError(f"Only {valid}/{len(rows)} cases produced a valid record")
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "episodes.npz", execution_id=np.array(execution_id), **record)
        with open(out / "episodes.npz", "rb") as f:
            episodes_sha = hashlib.file_digest(f, "sha256").hexdigest()
        meta = dict(
            version=spec.VERSION,
            spec_sha256=spec.spec_hash(),
            execution_spec_sha256=spec.execution_spec_hash(),
            execution_id=execution_id,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc).isoformat(),
            outputs={"episodes.npz": episodes_sha},
            **run_meta,
            run_rows_sha256=starts.table_hash(rows),
            order_sha256=starts.order_hash([r["case_id"] for r in rows]),
            batch_layout_sha256=batch_layout_hash(rows, n),
            cases=len(rows),
            valid_cases=valid,
            checkpoint=str(path),
            checkpoint_sha256=checkpoint_sha,
            iteration=int(saved.get("iter", -1)),
            weights=actor_weights,
            encoder_weights=encoder_weights if "target" in saved.get("depth", {}) else None,
            **training_info(path, saved),
            eval_seed=eval_seed,
            num_envs=n,
            config_fingerprint=config_fp,
            reward_config_sha256=reward_fp,
            reward_normalizer=spec.REWARD_NORMALIZER,
            initial_time_out="disabled",
            initial_state_sha256=hashlib.sha256("".join(initial).encode()).hexdigest(),
            noise_mode=noise.MODE,
            noise_terms=ctx["noise_terms"],
            reference_timers_pinned=list(REFERENCE_TIMER_TERMS),
            terms=terms,
            seconds=time.monotonic() - started,
            system=system,
        )
        (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        results.append(meta)
    return results


def selfcheck(env, rows, plan, eval_seed, steps, inject, output, log=print):
    """Noise and first-action invariance across model order, batches and an injected early reset.

    plan: list of (label, checkpoint, noise_mode). inject: (run index, env index, step) or None.
    Saves per run: initial-state hash, first actions, per-step noise checksums. Physics may still diverge.
    """
    ctx = prepare(env, rows)
    native, device = ctx["native"], ctx["native"].device
    n = native.num_envs
    real, ids = chunks_of(rows, n)[0]
    results = {}
    for index, (label, path, mode) in enumerate(plan):
        ctx["noise"].mode = mode
        saved = torch.load(path, map_location="cpu", weights_only=True)
        observation, state = reset_batch(env, ctx, rows, ids, eval_seed, steps)
        init = _hash(state)
        policy = load_any_policy(saved, env.num_actions, device, native)
        with torch.inference_mode():
            for step in range(1, steps + 1):
                action = policy.collect(observation)
                if step == 1:
                    first = action.double().cpu().numpy()
                if inject and inject[0] == index and step == inject[2]:
                    native._reset_idx(torch.tensor([inject[1]], device=device))  # consumes the global RNG
                ctx["noise"].step = step
                observation, *_ = env.step(action)
        results[label] = dict(initial=init, first_action=first, noise=ctx["noise"].record.cpu().numpy(), mode=mode)
        log(f"SELFCHECK {label} ({mode}) done")
    ctx["c"].forced_starts = None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "selfcheck.npz", **{f"{k}.{f}": v[f] for k, v in results.items() for f in ("first_action", "noise")}
    )
    (output / "selfcheck.json").write_text(
        json.dumps(
            dict(
                plan=[(l, str(p), m) for l, p, m in plan],
                inject=inject,
                steps=steps,
                num_envs=n,
                initial={k: v["initial"] for k, v in results.items()},
            ),
            indent=2,
        )
        + "\n"
    )
    return results
