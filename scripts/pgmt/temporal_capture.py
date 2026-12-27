"""Frozen C10-LN data collection and paired encoder evaluation. No policy updates."""

import argparse
import hashlib
import json
import random
import torch
from collections import defaultdict
from functools import partial

from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import __main__ as cli
from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import run, spec


def select(rows, count):
    """Match starts across terrain cells where the nested start table permits it."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["clip"], r["terrain"], r["level"]].append(r)
    selected = []
    for (clip, _, _), group in groups.items():
        common = [r for r in group if r["in_s1"]]
        selected.extend(random.Random(clip + "42").sample(common, count))
    return selected


def expanded(rows):
    """80 distinct frames per clip, each paired across three seen cells and one L8 cell."""
    clips = defaultdict(dict)
    for row in rows:
        clips[row["clip"]][row["start_index"]] = row
    seen = [c for c in spec.S1_CELLS if c.level != 8]
    held = [c for c in spec.S1_CELLS if c.level == 8]
    result = []
    for clip in sorted(clips):
        rng = random.Random("R8-" + clip)
        sources = rng.sample(list(clips[clip].values()), 80)
        for i, src in enumerate(sources):
            choices = [seen[(i + offset) % len(seen)] for offset in (0, 3, 6)] + [held[i % len(held)]]
            for c in choices:
                result.append(
                    dict(
                        src,
                        terrain=c.terrain,
                        level=c.level,
                        geometry=spec.GEOMETRY[c.terrain],
                        source_id=src["case_id"],
                        case_id=1000000 + len(result),
                        in_s1=False,
                        in_s2=False,
                    )
                )
    assert len({(r["clip"], r["frame"]) for r in result}) == 3200
    return result


def collect(env, rows, checkpoints, outputs, seed, meta, *, count, actor_weights, encoder_weights):
    from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
    from instinctlab.tasks.shadowing.pgmt.models.cross_attention import unpack_terms
    from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.metrics import EpisodeMetrics
    from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_geometry import geometry

    if count == 0:
        rows = expanded(rows)[int(outputs[0].parent.name) :: 4]
        meta["sampling"] = "R8-expanded-80x4"
    else:
        rows = select(rows, count)[int(outputs[0].parent.name) :: 2]
    out = outputs[0]
    out.mkdir(parents=True, exist_ok=False)
    ctx = run.prepare(env, rows)
    native, cmd = ctx["native"], ctx["c"]
    device = native.device
    saved = torch.load(checkpoints[0], map_location="cpu", weights_only=True)
    policy = run.load_any_policy(
        saved, env.num_actions, device, native, actor_weights=actor_weights, encoder_weights=encoder_weights
    )
    assert policy.cfg.variant == "C10LN" and policy.cfg.period == 5
    field = getattr(native, "pgmt_heightfield", None)
    if field is None:
        field = HeightField.from_context(
            cmd.terrain,
            native.cfg.heightfield_resolution,
            scan_mode=getattr(native.cfg, "heightfield_scan_mode", "bilinear"),
        ).to(device)
    assert field.local_xy.shape == (187, 2)
    paths = []
    for batch, (real, ids) in enumerate(run.chunks_of(rows, native.num_envs)):
        obs, _ = run.reset_batch(env, ctx, rows, ids, seed, spec.HORIZON_STEPS)
        metric = EpisodeMetrics(native, record_trace=False)
        ctx["current"][0] = metric
        values = defaultdict(list)
        with torch.inference_mode():
            for step in range(spec.HORIZON_STEPS):
                if step % 5 == 0:
                    state = torch.cat(
                        (
                            cmd.robot_anchor_pos_w,
                            cmd.robot_anchor_quat_w,
                            obs.new_zeros(len(obs), 6),
                            cmd.robot_joint_pos,
                        ),
                        -1,
                    )
                    raw, robot = policy.renderer(state, with_mask=True)
                    latent = torch.cat([policy.encode(x) for x in raw.split(policy.cfg.chunk)])
                    hist = unpack_terms(obs[:, :930], (3, 3, 29, 29, 29), 10)[:, -5:]
                    feet = cmd.robot_body_pos_w[:, cmd.foot_indices, :2]
                    frame = geometry(field, policy.renderer, state, feet)
                    frame.update(raw=raw, robot=robot, prop=hist.half(), state=state, feet=feet, live=~metric.finished)
                    for name, tensor in frame.items():
                        values[name].append(tensor[: len(real)].clone())
                action = policy.act(obs[:, :1678], latent)
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Nonfinite action")
                ctx["noise"].step = step + 1
                obs, *_ = env.step(action)
                if metric.finished.all():
                    break
        ctx["current"][0] = None
        data = {k: torch.stack(v, 1).cpu() for k, v in values.items()}
        data["rows"] = [rows[i] for i in real]
        data["intrinsics"] = (policy.renderer.fx, policy.renderer.fy)
        data["steps"] = metric.steps[: len(real)].cpu()
        assert torch.equal(data["live"].sum(1), (data["steps"].long() + 4) // 5)
        assert torch.isfinite(data["prop"][data["live"]]).all()
        filename = f"batch-{batch:02d}.pt"
        torch.save(data, out / filename)
        paths.append(filename)
        print("Captured", filename, len(real), int(data["live"].sum()), "valid exposures", flush=True)
    with open(checkpoints[0], "rb") as f:
        meta["checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    meta.update(shards=paths, cases=len(rows), scan=field.scan_mode, resolution=field.resolution, seed=seed)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "online", "ema"))
    for key in ("checkpoint", "env-config", "starts", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--per-cell", type=int, default=8)
    args = parser.parse_args()
    cli.main(
        [
            "run",
            "--task",
            "Instinct-PGMT-SuperMimic-G1-Newton-v0",
            "--env-config",
            args.env_config,
            "--starts",
            args.starts,
            "--num-envs",
            "800" if args.per_cell == 0 else ("600" if args.mode == "capture" else "4160"),
            "--device",
            "cuda:0",
            "--eval-seed",
            "42",
            "--replicate",
            "0",
            "--checkpoint",
            args.checkpoint,
            "--labels",
            args.mode,
            "--output",
            args.output,
            "--actor-weights",
            "ema",
            "--encoder-weights",
            "online" if args.mode == "online" else "ema",
        ],
        evaluator=partial(collect, count=args.per_cell) if args.mode == "capture" else None,
    )


if __name__ == "__main__":
    main()
