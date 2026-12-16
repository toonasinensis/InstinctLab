"""Deterministic, reference-only start table: equal starts per clip and terrain cell."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import spec

FIELDS = (
    "case_id", "clip", "category", "frame", "frames", "start_index", "terrain", "level", "geometry",
    "yaw", "replicate", "spawn_x", "spawn_y", "in_s1", "in_s2", "max_extent_m", "steps_crossed", "leaves_platform",
    "yaw_retries",
)


def cells_with_starts():
    """Unique cells with their start counts; every S2 cell is also an S1 cell."""
    s1, s2 = set(spec.S1_CELLS), set(spec.S2_CELLS)
    if not s2 <= s1:
        raise ValueError("S2 cells must be nested in S1")
    return [(cell, spec.S2_STARTS if cell in s2 else spec.S1_STARTS) for cell in spec.S1_CELLS]


def root_path(named_dir, name):
    with np.load(Path(named_dir) / name, allow_pickle=False) as data:
        names = data["body_names"].tolist()
        return data["body_pos_w"][:, names.index("pelvis"), :2].astype(np.float64)


def path_fits(path, frame, yaw, limit):
    """Max-norm of the yaw-rotated root path relative to the start over the horizon (+safety)."""
    segment = path[frame : frame + spec.HORIZON_STEPS + spec.SAFETY_STEPS + 1] - path[frame]
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * segment[:, 0] - s * segment[:, 1]
    y = s * segment[:, 0] + c * segment[:, 1]
    extent = float(np.maximum(np.abs(x), np.abs(y)).max())
    return extent <= limit, extent


def clip_starts(name, frames, path, rng, pair_rng):
    """Stratified starts in [0, frames - min_frames_after_start]. S1 keeps one stratum of each adjacent pair,
    drawn from pair_rng (independent of the frame and yaw draws)."""
    last = frames - spec.min_frames_after_start()
    if last + 1 < spec.S2_STARTS:
        raise ValueError(f"{name}: {frames} frames cannot hold {spec.S2_STARTS} distinct valid starts")
    width = (last + 1) / spec.S2_STARTS
    limit = spec.TILE_SIZE_M / 2 - spec.TILE_MARGIN_M
    rows = []
    for j in range(spec.S2_STARTS):
        frame = min(last, int(math.floor((j + rng.random()) * width)))
        for retry in range(256):
            yaw = float(rng.uniform(-math.pi, math.pi))
            ok, extent = path_fits(path, frame, yaw, limit)
            if ok:
                break
        else:
            raise ValueError(f"{name}: no yaw keeps frame {frame} inside the tile (extent {extent:.2f} m)")
        angle = float(rng.uniform(-math.pi, math.pi))
        rows.append(dict(start_index=j, frame=frame, yaw=yaw, yaw_retries=retry, extent=extent, angle=angle))
    picks = pair_rng.integers(0, 2, spec.S2_STARTS // 2)
    for k, row in enumerate(rows):
        row["in_s1"] = bool(k % 2 == picks[k // 2])
    return rows


def build(manifest_path, named_dir=None):
    manifest = json.loads(Path(manifest_path).read_text())
    named_dir = Path(named_dir or Path(manifest_path).parent / "named")
    files = manifest["files"]
    clips = [f["name"].removesuffix(".named.npz") for f in files]
    counts = {c: 0 for c in spec.CATEGORIES}
    for clip in clips:
        counts[spec.category_of(clip)] += 1
    if counts != spec.CLIP_COUNTS:
        raise ValueError(f"Clip counts {counts} differ from the frozen v1 counts {spec.CLIP_COUNTS}")
    rng = np.random.default_rng(spec.TABLE_SEED)
    pair_rng = np.random.default_rng(spec.S1_PAIR_SEED)
    rows, case_id = [], 0
    for entry, clip in zip(files, clips):
        path = root_path(named_dir, entry["name"])
        if len(path) != entry["frames"]:
            raise ValueError(f"{clip}: manifest frames {entry['frames']} != data {len(path)}")
        starts = clip_starts(clip, entry["frames"], path, rng, pair_rng)
        for cell, count in cells_with_starts():
            for start in [s for s in starts if s["in_s1"]] if count < spec.S2_STARTS else starts:
                for replicate, offset in enumerate(spec.REPLICATE_OFFSETS_M):
                    rows.append(
                        dict(
                            case_id=case_id, clip=clip, category=spec.category_of(clip), frame=start["frame"],
                            frames=entry["frames"], start_index=start["start_index"], terrain=cell.terrain,
                            level=cell.level, geometry=spec.GEOMETRY[cell.terrain], yaw=start["yaw"],
                            replicate=replicate, spawn_x=offset * math.cos(start["angle"]),
                            spawn_y=offset * math.sin(start["angle"]), in_s1=start["in_s1"],
                            in_s2=cell in spec.S2_CELLS, max_extent_m=round(start["extent"], 6),
                            steps_crossed=spec.steps_crossed(round(start["extent"], 6)),
                            leaves_platform=spec.steps_crossed(round(start["extent"], 6)) >= spec.HS_CROSS_MIN_STEPS,
                            yaw_retries=start["yaw_retries"],
                        )
                    )
                    case_id += 1
    validate(rows)
    meta = dict(
        version=spec.VERSION,
        spec_sha256=spec.spec_hash(),
        execution_spec_sha256=spec.execution_spec_hash(),
        manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        clip_output_sha256={f["name"]: f.get("output_sha256") for f in files},
        cases=len(rows),
    )
    meta["table_sha256"] = table_hash(rows)
    return rows, meta


def table_hash(rows):
    canonical = [[r[k] if not isinstance(r[k], float) else round(r[k], 9) for k in FIELDS] for r in rows]
    return hashlib.sha256(json.dumps(canonical).encode()).hexdigest()


def validate(rows):
    """Structural invariants every table must satisfy; raises on violation."""
    need = spec.min_frames_after_start()
    keys = set()
    for r in rows:
        if r["frame"] < 0 or r["frames"] - r["frame"] < need:
            raise ValueError(f"case {r['case_id']}: start {r['frame']} leaves < {need} frames")
        key = (r["clip"], r["frame"], r["terrain"], r["level"], r["replicate"])
        if key in keys:
            raise ValueError(f"duplicate case {key}")
        keys.add(key)
    ids = [r["case_id"] for r in rows]
    if ids != list(range(len(rows))):
        raise ValueError("case ids must be 0..n-1 in order")
    per = {}
    for r in rows:
        if r["replicate"] == 0:
            per.setdefault((r["clip"], r["terrain"], r["level"]), []).append(r)
    s1_frames = {}
    for (clip, terrain, level), group in per.items():
        cell = spec.Cell(terrain, level)
        s1 = sorted(r["start_index"] for r in group if r["in_s1"])
        if len(s1) != spec.S1_STARTS:
            raise ValueError(f"{clip} {cell.key}: {len(s1)} S1 starts")
        if sorted(k // 2 for k in s1) != list(range(spec.S2_STARTS // 2)):
            raise ValueError(f"{clip} {cell.key}: S1 must take exactly one stratum of each adjacent pair")
        if s1_frames.setdefault(clip, s1) != s1:
            raise ValueError(f"{clip}: S1 starts differ between terrain cells")
        if cell in spec.S2_CELLS and sorted(r["start_index"] for r in group) != list(range(spec.S2_STARTS)):
            raise ValueError(f"{clip} {cell.key}: S2 cells need all {spec.S2_STARTS} strata")
    for r in rows:
        if r["leaves_platform"] != (spec.steps_crossed(r["max_extent_m"]) >= spec.HS_CROSS_MIN_STEPS):
            raise ValueError(f"case {r['case_id']}: leaves_platform disagrees with its reference extent")
    return True


def write(rows, meta, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "starts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in FIELDS})
    (out / "starts_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def read(path):
    path = Path(path)
    rows = []
    with (path / "starts.csv").open() as f:
        for r in csv.DictReader(f):
            for k in ("case_id", "frame", "frames", "start_index", "level", "replicate", "yaw_retries", "steps_crossed"):
                r[k] = int(r[k])
            for k in ("yaw", "spawn_x", "spawn_y", "max_extent_m"):
                r[k] = float(r[k])
            for k in ("in_s1", "in_s2", "leaves_platform"):
                r[k] = r[k] == "True"
            rows.append(r)
    meta = json.loads((path / "starts_meta.json").read_text())
    if meta["version"] == spec.VERSION:
        if meta.get("execution_spec_sha256") != spec.execution_spec_hash():
            raise ValueError("Start table was generated under a different execution specification")
    elif spec.TABLE_COMPATIBLE.get(meta["version"]) != meta["table_sha256"]:
        raise ValueError("Start table belongs to a different protocol version")
    if table_hash(rows) != meta["table_sha256"]:
        raise ValueError("Start table content does not match its recorded hash")
    validate(rows)
    return rows, meta


def subset(rows, clips=None, replicate=None):
    """Rows evaluated by one run: one replicate, optionally whole clips (screening only), table order kept."""
    if clips:
        unknown = set(clips) - {r["clip"] for r in rows}
        if unknown:
            raise ValueError(f"Unknown clips {sorted(unknown)}")
        rows = [r for r in rows if r["clip"] in set(clips)]
    if replicate is not None:
        if replicate not in {r["replicate"] for r in rows}:
            raise ValueError(f"Replicate {replicate} is not in the table")
        rows = [r for r in rows if r["replicate"] == replicate]
    return rows


def order_hash(case_ids):
    """Hash of the exact evaluation order (and so the batching for a given num_envs)."""
    return hashlib.sha256(json.dumps([int(i) for i in case_ids]).encode()).hexdigest()
