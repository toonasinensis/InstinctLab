"""Protocol v1: start validity, scoring definitions, weights, paired decisions (hand-computable cases)."""

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import scoring, spec, starts

COUNTS = spec.CLIP_COUNTS
PREFIX = {name: prefix for prefix, name in spec.CATEGORY_PREFIXES}


def synthetic_dataset(tmp_path, frames=lambda i: 900 + 37 * i, path=None):
    files = []
    (tmp_path / "named").mkdir(parents=True)
    i = 0
    for cat, n in COUNTS.items():
        for k in range(n):
            name = f"{PREFIX[cat]}{k}_subject{i}"
            f = frames(i)
            t = np.arange(f) / 50
            xy = path(t) if path else np.stack([np.cos(t), np.sin(t)], -1)  # stays within 1 m
            pos = np.zeros((f, 2, 3))
            pos[:, 0, :2] = xy
            np.savez(tmp_path / "named" / f"{name}.named.npz", body_names=np.array(["pelvis", "x"]), body_pos_w=pos)
            files.append(dict(name=f"{name}.named.npz", frames=f, output_sha256=str(i)))
            i += 1
    (tmp_path / "manifest.json").write_text(json.dumps(dict(files=files)))
    return tmp_path / "manifest.json"


# ---------- motion_end / start validity ----------


def motion_end_fires(frames, start, step):
    """Same arithmetic as terrain_terminations.motion_end (float32 tensors, start time = frame/50)."""
    length = torch.tensor(frames, dtype=torch.float32) / 50 - torch.tensor(start).long() / 50
    timestamp = torch.tensor(step * 0.02, dtype=torch.float32)
    return bool(length - timestamp <= 0.2 + 1e-6)


@pytest.mark.parametrize("frames", [600, 1234, 6574])
def test_last_valid_start_never_triggers_motion_end(frames):
    last = frames - spec.min_frames_after_start()
    assert spec.min_frames_after_start() == 512
    assert not any(motion_end_fires(frames, last, k) for k in range(1, spec.HORIZON_STEPS + spec.SAFETY_STEPS + 1))
    # Three frames later the reference ends inside the horizon.
    assert any(motion_end_fires(frames, last + 3, k) for k in range(1, spec.HORIZON_STEPS + 1))


def test_table_structure_and_determinism(tmp_path):
    manifest = synthetic_dataset(tmp_path)
    rows, meta = starts.build(manifest)
    per_clip = sum(spec.S2_STARTS if c in spec.S2_CELLS else spec.S1_STARTS for c in spec.S1_CELLS)
    assert per_clip == 176
    assert len(rows) == 40 * per_clip * len(spec.REPLICATE_OFFSETS_M) == meta["cases"]
    assert all(r["frames"] - r["frame"] >= 512 for r in rows)
    assert starts.build(manifest)[1]["table_sha256"] == meta["table_sha256"]
    # S2 cells reuse the S1 starts (even strata) and add the odd strata.
    clip = rows[0]["clip"]
    hard = sorted({r["frame"] for r in rows if r["clip"] == clip and r["terrain"] == "stairs_up" and r["level"] == 8})
    s1 = sorted({r["frame"] for r in rows if r["clip"] == clip and r["terrain"] == "stairs_up" and r["level"] == 8 and r["in_s1"]})
    flat = sorted({r["frame"] for r in rows if r["clip"] == clip and r["terrain"] == "flat"})
    assert len(hard) == 16 and s1 == flat and len(flat) == 8 and set(flat) <= set(hard)
    # Replicates differ only by a 1 cm spawn offset.
    pair = [r for r in rows if r["clip"] == clip and r["terrain"] == "flat" and r["start_index"] == 0]
    assert [r["replicate"] for r in pair] == [0, 1]
    assert pair[0]["spawn_x"] == pair[0]["spawn_y"] == 0
    assert math.hypot(pair[1]["spawn_x"], pair[1]["spawn_y"]) == pytest.approx(0.01)
    starts.write(rows, meta, tmp_path / "table")
    back, _ = starts.read(tmp_path / "table")
    assert back == [{k: r[k] for k in starts.FIELDS} for r in rows]


def test_table_rejects_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="cannot hold"):
        starts.build(synthetic_dataset(tmp_path / "a", frames=lambda i: 520))
    straight = lambda t: np.stack([3.0 * t, 3.0 * t], -1)  # 42 m in 10 s: never fits a 20.4 m tile
    with pytest.raises(ValueError, match="no yaw"):
        starts.build(synthetic_dataset(tmp_path / "b", path=straight))
    rows, _ = starts.build(synthetic_dataset(tmp_path / "c"))
    bad = [dict(r) for r in rows]
    bad[5]["frame"] = bad[5]["frames"] - 511
    with pytest.raises(ValueError, match="leaves"):
        starts.validate(bad)
    dup = [dict(r) for r in rows]
    dup[1] = dict(dup[0], case_id=1)
    with pytest.raises(ValueError, match="duplicate"):
        starts.validate(dup)


def test_tampered_table_is_refused(tmp_path):
    rows, meta = starts.build(synthetic_dataset(tmp_path))
    starts.write(rows, meta, tmp_path / "t")
    text = (tmp_path / "t" / "starts.csv").read_text().splitlines()
    head, first = text[0], text[1].split(",")
    first[8] = "descend" if first[8] != "descend" else "flat"
    (tmp_path / "t" / "starts.csv").write_text("\n".join([head, ",".join(first)] + text[2:]) + "\n")
    with pytest.raises(ValueError, match="hash"):
        starts.read(tmp_path / "t")


def test_path_fits_hand_example():
    path = np.zeros((600, 2))
    path[:, 0] = np.linspace(0, 6, 600)  # 6 m along x over the clip
    ok, extent = starts.path_fits(path, 0, 0.0, 9.2)
    assert ok and extent == pytest.approx(6 * 501 / 599, rel=1e-6)
    ok, extent = starts.path_fits(path, 0, math.pi / 4, 9.2)
    assert extent == pytest.approx(6 * 501 / 599 / math.sqrt(2), rel=1e-6)


# ---------- episode definitions ----------


def raw(steps, reward, failed, tile=False, motion_end=False):
    return dict(steps=np.array([steps]), reward=np.array([reward]), failed=np.array([failed]),
                flag_tile_exit=np.array([tile]), flag_motion_end=np.array([motion_end]))


@pytest.mark.parametrize(
    "case, nr, success, ar",
    [
        (raw(500, 125.0, False), 100.0, 100.0, 100.0),  # perfect episode
        (raw(500, 100.0, False), 80.0, 100.0, 80.0),  # 80% per step for 10 s
        (raw(450, 112.5, True), 90.0, 0.0, 100.0),  # perfect for 9 s, then a fall
        (raw(500, 120.0, True), 96.0, 0.0, 96.0),  # failure on the last step beats time-out
        (raw(300, 60.0, False, tile=True), 48.0, 0.0, 80.0),  # policy leaves the tile
        (raw(480, 100.0, False, motion_end=True), 80.0, 0.0, 100 * 100 / (480 / 500 * 125)),  # reference ran out
        (raw(1, 0.25, True), 0.2, 0.0, 100.0),  # immediate failure keeps the fixed denominator
    ],
)
def test_outcome_definitions(case, nr, success, ar):
    o = scoring.outcomes(case)
    assert o["nr"][0] == pytest.approx(nr)
    assert o["success"][0] == success
    assert o["ar"][0] == pytest.approx(ar)


# ---------- weights ----------


def test_frozen_sqrt_weights():
    w = spec.CATEGORY_WEIGHTS
    assert sum(w.values()) == pytest.approx(1)
    assert w["Walk"] == pytest.approx(0.2148, abs=5e-5)
    assert w["Sprint"] == pytest.approx(0.0877, abs=5e-5)
    assert w["Walk"] / 12 / (w["Sprint"] / 2) == pytest.approx(math.sqrt(2 / 12) * 1)


def two_clip_rows(walk_starts=1):
    rows = []
    for clip, cat, n in (("walkA", "Walk", walk_starts), ("sprintB", "Sprint", 1)):
        for cell in spec.S1_CELLS:
            for k in range(n):
                rows.append(dict(clip=clip, category=cat, terrain=cell.terrain, level=cell.level, in_s1=True))
    return rows


def test_aggregate_hand_example_and_scheme_invariance():
    for walk_starts in (1, 2):
        rows = two_clip_rows(walk_starts)
        layout = scoring.Layout(rows)
        values = np.array([1.0 if r["clip"] == "walkA" else 0.0 for r in rows])
        sqrt = scoring.summarize(layout, values, "S1", "sqrt")
        assert sqrt == pytest.approx(math.sqrt(12) / (math.sqrt(12) + math.sqrt(2)))  # 0.7101, any start count
        assert scoring.summarize(layout, values, "S1", "macro") == pytest.approx(0.5)
        assert scoring.summarize(layout, values, "S1", "clip") == pytest.approx(0.5)
        assert scoring.summarize(layout, values, "S1", "micro") == pytest.approx(walk_starts / (walk_starts + 1))


def test_cell_weights_hand_example():
    rows = two_clip_rows()
    layout = scoring.Layout(rows)
    values = np.array([100.0 if r["terrain"] == "flat" else 0.0 for r in rows])
    assert scoring.summarize(layout, values, "S1", "sqrt") == pytest.approx(20.0)  # flat weighs 0.2 in S1
    values = np.array([100.0 if r["terrain"].startswith("stairs") else 0.0 for r in rows])
    assert scoring.summarize(layout, values, "S1", "sqrt") == pytest.approx(40.0)


def test_missing_cell_is_an_error():
    rows = [r for r in two_clip_rows() if not (r["clip"] == "sprintB" and r["terrain"] == "rough")]
    layout = scoring.Layout(rows)
    with pytest.raises(ValueError, match="no episodes"):
        scoring.summarize(layout, np.zeros(len(rows)), "S1", "sqrt")


# ---------- paired comparison and decision ----------


def test_paired_identical_and_shifted():
    rows = two_clip_rows()
    layout = scoring.Layout(rows)
    base = np.random.default_rng(0).uniform(0, 100, len(rows))
    same = scoring.paired(layout, [base], [base], "S1", draws=200)
    assert same["estimate"] == same["lo"] == same["hi"] == 0
    up = scoring.paired(layout, [base + 1], [base], "S1", draws=200)
    assert up["estimate"] == pytest.approx(1) and up["lo"] == pytest.approx(1) and up["p_improve"] < 0.01


def endpoint(lo, hi, p=0.5, per_seed=(1.0, 1.0)):
    return dict(estimate=(lo + hi) / 2, lo=lo, hi=hi, p_improve=p, per_seed=list(per_seed))


def test_decision_rules():
    good = {k: endpoint(0.1, 0.5, 0.001) for k in ("S1.NR", "S1.SR", "S2.SR", "HS.SR")}
    assert scoring.decide(good)["verdict"] == "adopt"
    worse = dict(good, **{"S1.SR": endpoint(-0.9, -0.4, 0.99, (-1, -1))})
    assert scoring.decide(worse)["verdict"] == "worse"
    unclear = dict(good, **{"S2.SR": endpoint(-0.8, 0.4, 0.4)})
    assert scoring.decide(unclear)["verdict"] == "insufficient"
    flat = {k: endpoint(-0.1, 0.1, 0.4) for k in good}
    assert scoring.decide(flat)["verdict"] == "insufficient"  # non-inferior but nothing improved
    split = dict(flat, **{"S1.NR": endpoint(0.2, 0.6, 0.001, (1.0, -0.2))})
    assert scoring.decide(split)["improved"] == []  # seeds disagree in sign
    assert scoring.decide(good, gates=["S1.SR", "S2.SR", "S1.NR"])["noninferiority"].keys() == {"S1.SR", "S2.SR", "S1.NR"}


def test_holm():
    assert scoring.holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05) == {"a"}
    assert scoring.holm({"a": 0.01, "b": 0.02, "c": 0.04}, 0.05) == {"a", "b", "c"}
    assert scoring.holm({"a": 0.2, "b": 0.3}, 0.05) == set()


# ---------- smoke subsets and replicate summary ----------


def test_subset_keeps_whole_clips(tmp_path):
    rows, _ = starts.build(synthetic_dataset(tmp_path))
    clip = rows[0]["clip"]
    kept = starts.subset(rows, [clip])
    assert len(kept) == 176 * 2 and {r["clip"] for r in kept} == {clip}
    assert starts.subset(rows, None) is rows
    with pytest.raises(ValueError, match="Unknown clips"):
        starts.subset(rows, ["no_such_clip"])


def test_summary_replicates_and_audit(tmp_path):
    from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import report

    rows, _ = starts.build(synthetic_dataset(tmp_path))
    n = len(rows)
    record = dict(steps=np.full(n, 500.0), reward=np.full(n, 100.0), failed=np.zeros(n, bool),
                  flag_tile_exit=np.zeros(n, bool), flag_motion_end=np.zeros(n, bool))
    for key in ("err_upper_cm", "err_lower_cm", "err_all_cm"):
        record[key] = np.ones(n)
    # One start fails in replicate 1 only; another fails in both replicates.
    first = [i for i, r in enumerate(rows) if r["terrain"] == "flat" and r["start_index"] == 0][:4]
    one, both_a, both_b = first[1], first[2], first[3]
    for i in (one, both_a, both_b):
        record["failed"][i], record["steps"][i], record["reward"][i] = True, 250.0, 50.0
    s = report.summary(scoring.Layout(rows), record)
    assert s["audit"] == dict(tile_exit_pct=0.0, motion_end_pct=0.0)
    assert s["S1"]["nr"]["sqrt"] < 80.0 and s["S2"]["nr"]["sqrt"] == pytest.approx(80.0)
    pairs = n // 2
    assert s["replicates"]["success_agreement_pct"] == pytest.approx(100 * (pairs - 1) / pairs)
    assert s["replicates"]["failure_overlap_pct"] == pytest.approx(50.0)
    assert s["S3"]["err_all_cm_completed_pooled"] == pytest.approx(1.0)
