"""Run fixed protocol starts in the native training environment; store raw first-episode records."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import spec

TERRAINS = tuple(spec.GEOMETRY)
ERROR_FIELDS = (
    "err_upper_cm", "err_lower_cm", "err_all_cm", "world_upper_cm", "world_lower_cm", "world_all_cm",
    "root_cm", "root_xy_cm", "anchor_cm", "world_anchor_cm",
)


def environment_overrides(num_envs, seed):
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
    )


def fingerprint(cfg):
    """Hash of the configuration that defines scoring, independent of file paths."""
    from ..config import canonical

    c = canonical(cfg)
    parts = dict(
        rewards=c.get("rewards"),
        terminations=c.get("terminations"),
        actions=c.get("actions"),
        decimation=c.get("decimation"),
        dt=c["sim"]["dt"],
        episode_length_s=c.get("episode_length_s"),
    )
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _hash(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_any_policy(saved, num_actions, device):
    """SuperMimic checkpoints load through the training policy classes. Other formats need a loader here."""
    if "supermimic" in saved and "scan187" in saved:
        from ..policy import load_policy

        return load_policy(saved, num_actions, device, "ema")[0]
    raise NotImplementedError(
        "Only SuperMimic (scan187) checkpoints have a loader. Add one returning an object with "
        "collect(observation) -> action for PPO checkpoints."
    )


def evaluate(env, rows, checkpoints, outputs, seed, clips=None, log=print):
    """Evaluate every checkpoint on every case. env: InstinctRlVecEnvWrapper over the protocol config."""
    from ..metrics import EpisodeMetrics

    native = env.unwrapped
    c = native.command_manager.get_term("motion")
    terrain = native.scene.terrain
    if not c.cfg.randomize_platform_spawn:
        raise ValueError("Protocol spawn offsets require randomize_platform_spawn=True in the pinned task")
    if c.flat_warmup_active:
        c.finish_flat_warmup()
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
    n = native.num_envs
    device = native.device
    terms = list(native.termination_manager.active_terms)
    expected = set(spec.FAILURE_TERMS) | set(spec.TRUNCATION_TERMS)
    if set(terms) != expected:
        raise ValueError(f"Active termination terms {sorted(terms)} differ from the protocol set {sorted(expected)}")
    for name in spec.FAILURE_TERMS:
        if native.termination_manager._term_cfgs[terms.index(name)].time_out:
            raise ValueError(f"{name} must be a failure (time_out=False)")
    current = [None]
    native.add_transition_observer(lambda dt: current[0] is not None and current[0](dt))
    chunks = [list(range(k, min(k + n, len(rows)))) for k in range(0, len(rows), n)]
    results = []
    for path, out in zip(checkpoints, outputs):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        with open(path, "rb") as f:
            checkpoint_sha = hashlib.file_digest(f, "sha256").hexdigest()
        record = {k: np.zeros(len(rows)) for k in ("steps", "reward", "failed", *ERROR_FIELDS)}
        record.update({"flag_" + t: np.zeros(len(rows), bool) for t in terms})
        initial = []
        started = time.monotonic()
        for chunk in chunks:
            ids = chunk + [chunk[0]] * (n - len(chunk))  # padding repeats a real case and is discarded
            sel = [rows[i] for i in ids]
            types = torch.tensor([columns[r["terrain"]] for r in sel], device=device)
            levels = torch.tensor([r["level"] for r in sel], device=device)
            terrain.terrain_types.copy_(types)
            terrain.terrain_levels.copy_(levels)
            terrain.env_origins.copy_(terrain.terrain_origins[levels, types])
            motion = torch.tensor([motion_index[r["clip"]] for r in sel], device=device)
            frame = torch.tensor([r["frame"] for r in sel], device=device)
            c.forced_starts = dict(
                motion=motion,
                frame=frame,
                yaw=torch.tensor([r["yaw"] for r in sel], device=device, dtype=torch.float32),
                spawn_xy=torch.tensor([[r["spawn_x"], r["spawn_y"]] for r in sel], device=device, dtype=torch.float32),
            )
            c.started.zero_()
            native.seed(seed)
            observation, _ = env.reset()
            if not torch.equal(c.frame_ids, c.label_starts[motion] + frame):
                raise AssertionError("Forced start frames were not applied")
            if not (torch.equal(terrain.terrain_types, types) and torch.equal(terrain.terrain_levels, levels)):
                raise AssertionError("Terrain assignment changed during reset")
            real = len(chunk)
            robot = native.scene["robot"].data
            initial.append(
                _hash(
                    t[:real]
                    for t in (robot.root_state_w.torch, c.robot_joint_pos, c.robot_joint_vel, c.offset, c.rotation, c.terrain.support_z)
                )
            )
            policy = load_any_policy(saved, env.num_actions, device)
            metric = EpisodeMetrics(native, record_trace=False)
            current[0] = metric
            with torch.inference_mode():
                for _ in range(spec.HORIZON_STEPS):
                    action = policy.collect(observation)
                    if not torch.isfinite(action).all():
                        raise FloatingPointError("Nonfinite action")
                    observation, *_ = env.step(action)
                    if metric.finished.all():
                        break
            current[0] = None
            # Episodes still running after the horizon cannot exist: time_out ends every episode at 500 steps.
            if not metric.finished.all():
                raise AssertionError("Some episodes did not finish within the horizon")
            take = np.asarray(chunk)
            record["steps"][take] = metric.steps[:real].cpu().numpy()
            record["reward"][take] = metric.reward[:real].cpu().numpy()
            record["failed"][take] = metric.failed[:real].cpu().numpy()
            means = (metric.sums / metric.steps.clamp_min(1)[:, None]).cpu().numpy()
            for k, name in enumerate(ERROR_FIELDS):
                record[name][take] = means[:real, k]
            for j, t in enumerate(metric.terms):
                record["flag_" + t][take] = metric.flags[:real, j].cpu().numpy()
            log(f"PROTOCOL {Path(path).name} cases {take[0]}-{take[-1]} done")
        c.forced_starts = None
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "episodes.npz", **record)
        meta = dict(
            version=spec.VERSION,
            spec_sha256=spec.spec_hash(),
            checkpoint=str(path),
            checkpoint_sha256=checkpoint_sha,
            iteration=int(saved.get("iter", -1)),
            config_fingerprint=fingerprint(native.cfg),
            initial_state_sha256=hashlib.sha256("".join(initial).encode()).hexdigest(),
            num_envs=n,
            seed=seed,
            clips=sorted(clips) if clips else None,
            cases=len(rows),
            terms=terms,
            seconds=time.monotonic() - started,
            device=torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        )
        (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        results.append(meta)
    return results
