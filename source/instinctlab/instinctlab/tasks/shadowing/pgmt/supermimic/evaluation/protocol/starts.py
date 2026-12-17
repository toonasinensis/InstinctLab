"""Deterministic, reference-only start table: equal starts per clip and terrain cell."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import spec

LEGACY_FIELDS = (
    "case_id", "clip", "category", "frame", "frames", "start_index", "terrain", "level", "geometry",
    "yaw", "replicate", "spawn_x", "spawn_y", "in_s1", "in_s2", "max_extent_m", "steps_crossed", "leaves_platform",
    "yaw_retries",
)
FIELDS = LEGACY_FIELDS + ("fall_cycle",)


def cells_with_starts():
    """Unique cells with their start counts; every S2 cell is also an S1 cell."""
    s1, s2 = set(spec.S1_CELLS), set(spec.S2_CELLS)
    if not s2 <= s1:
        raise ValueError("S2 cells must be nested in S1")
    return [(c, spec.HS_STARTS if c in spec.HS_CELLS else spec.S2_STARTS if c in s2 else spec.S1_STARTS)
            for c in spec.S1_CELLS]


def root_path(named_dir, name):
    with np.load(Path(named_dir) / name, allow_pickle=False) as data:
        names = data["body_names"].tolist()
        return data["body_pos_w"][:, names.index("pelvis"), :].astype(np.float64)


def path_fits(path, frame, yaw, limit):
    """Max-norm of the yaw-rotated root path relative to the start over the horizon (+safety)."""
    segment = path[frame : frame + spec.HORIZON_STEPS + spec.SAFETY_STEPS + 1] - path[frame]
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * segment[:, 0] - s * segment[:, 1]
    y = s * segment[:, 0] + c * segment[:, 1]
    extent = float(np.maximum(np.abs(x), np.abs(y)).max())
    return extent <= limit, extent


def fall_cycle(z):
    """Reference pelvis goes high, low, then high within the evaluated window."""
    high = z > spec.FALL_HIGH_M
    down = np.maximum.accumulate(high) & (z < spec.FALL_LOW_M)
    return bool(np.any(np.maximum.accumulate(down) & high))


def clip_starts(name, frames, path, rng, pair_rng):
    """Sample unique frames in disjoint time strata, then nest S1 inside S2 inside HS."""
    valid = frames - spec.min_frames_after_start() + 1
    if valid < spec.HS_STARTS:
        raise ValueError(f"{name}: {frames} frames cannot hold {spec.HS_STARTS} distinct valid starts")
    edges = np.arange(spec.HS_STARTS + 1) * valid // spec.HS_STARTS
    def pick(indices, count):
        blocks = indices.reshape(count, -1)
        return blocks[np.arange(count), pair_rng.integers(blocks.shape[1], size=count)]

    s2 = pick(np.arange(spec.HS_STARTS), spec.S2_STARTS)
    s1 = pick(s2, spec.S1_STARTS)
    limit = spec.TILE_SIZE_M / 2 - spec.TILE_MARGIN_M
    rows = []
    for j in range(spec.HS_STARTS):
        frame = int(rng.integers(edges[j], edges[j + 1]))
        for retry in range(256):
            yaw = float(rng.uniform(-math.pi, math.pi))
            ok, extent = path_fits(path, frame, yaw, limit)
            if ok:
                break
        else:
            raise ValueError(f"{name}: no yaw keeps frame {frame} inside the tile (extent {extent:.2f} m)")
        angle = float(rng.uniform(-math.pi, math.pi))
        cycle = spec.category_of(name) == "Fall Recovery" and fall_cycle(path[frame:frame + spec.HORIZON_STEPS + 1, 2])
        rows.append(dict(start_index=j, frame=frame, yaw=yaw, yaw_retries=retry, extent=extent,
                         angle=angle, in_s1=j in s1, in_s2=j in s2, fall_cycle=cycle))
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
            for start in starts:
                if count == spec.S1_STARTS and not start["in_s1"]:
                    continue
                if count == spec.S2_STARTS and not start["in_s2"]:
                    continue
                for replicate, offset in enumerate(spec.REPLICATE_OFFSETS_M):
                    rows.append(
                        dict(
                            case_id=case_id, clip=clip, category=spec.category_of(clip), frame=start["frame"],
                            frames=entry["frames"], start_index=start["start_index"], terrain=cell.terrain,
                            level=cell.level, geometry=spec.GEOMETRY[cell.terrain], yaw=start["yaw"],
                            replicate=replicate, spawn_x=offset * math.cos(start["angle"]),
                            spawn_y=offset * math.sin(start["angle"]), in_s1=start["in_s1"],
                            in_s2=cell in spec.S2_CELLS and start["in_s2"], fall_cycle=start["fall_cycle"],
                            max_extent_m=round(start["extent"], 6),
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
    fields = FIELDS if rows and "fall_cycle" in rows[0] else LEGACY_FIELDS
    canonical = [[r[k] if not isinstance(r[k], float) else round(r[k], 9) for k in fields] for r in rows]
    return hashlib.sha256(json.dumps(canonical).encode()).hexdigest()


def validate(rows, *, width=spec.STAIRS_PLATEAU_WIDTH_M):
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
    dense = "fall_cycle" in rows[0]
    n1, n2, nh = (spec.S1_STARTS, spec.S2_STARTS, spec.HS_STARTS) if dense else (8, 16, 16)
    s1_frames, s2_frames = {}, {}
    for (clip, terrain, level), group in per.items():
        cell = spec.Cell(terrain, level)
        s1 = sorted(r["start_index"] for r in group if r["in_s1"])
        if sorted(k // (nh // n1) for k in s1) != list(range(n1)):
            raise ValueError(f"{clip} {cell.key}: S1 needs one start per stratum")
        if s1_frames.setdefault(clip, s1) != s1:
            raise ValueError(f"{clip}: S1 starts differ between terrain cells")
        if cell in spec.S2_CELLS:
            s2 = sorted(r["start_index"] for r in group if r["in_s2"])
            if sorted(k // (nh // n2) for k in s2) != list(range(n2)) or not set(s1) <= set(s2):
                raise ValueError(f"{clip} {cell.key}: invalid nested S2 strata")
            if s2_frames.setdefault(clip, s2) != s2:
                raise ValueError(f"{clip}: S2 starts differ between terrain cells")
        expected = nh if cell in spec.HS_CELLS else n2 if cell in spec.S2_CELLS else n1
        if len(group) != expected or (cell in spec.HS_CELLS and sorted(r["start_index"] for r in group) != list(range(nh))):
            raise ValueError(f"{clip} {cell.key}: expected {expected} starts")
    for r in rows:
        steps = spec.steps_crossed(r["max_extent_m"], width=width)
        if r["steps_crossed"] != steps or r["leaves_platform"] != (steps >= spec.HS_CROSS_MIN_STEPS):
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
            if "fall_cycle" in r:
                r["fall_cycle"] = r["fall_cycle"] == "True"
            rows.append(r)
    meta = json.loads((path / "starts_meta.json").read_text())
    if meta["version"] in (spec.VERSION, spec.V12):
        dense = meta["version"] == spec.VERSION
        expected = spec.execution_spec_hash() if dense else spec.V12_EXECUTION_HASH
        if not rows or ("fall_cycle" in rows[0]) != dense or meta.get("execution_spec_sha256") != expected:
            raise ValueError("Start table was generated under a different execution specification")
    elif spec.TABLE_COMPATIBLE.get(meta["version"]) != meta["table_sha256"]:
        raise ValueError("Start table belongs to a different protocol version")
    if table_hash(rows) != meta["table_sha256"]:
        raise ValueError("Start table content does not match its recorded hash")
    # Preserve the archived rows for per-run hash checks. Layout derives the physical crossings.
    legacy = (meta["table_sha256"] in spec.TABLE_COMPATIBLE.values()
              or meta.get("spec_sha256") == "bae33c9fc7a57e0269188eebc8879a91ef3b0d6516f791435d26eef6a6394ab7")
    validate(rows, width=spec.STAIRS_PLATFORM_WIDTH_M if legacy else spec.STAIRS_PLATEAU_WIDTH_M)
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
