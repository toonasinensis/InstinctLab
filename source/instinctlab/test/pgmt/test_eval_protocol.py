"""Protocol v1: start validity, scoring definitions, weights, paired decisions (hand-computable cases)."""

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import noise, report, scoring, spec, starts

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
    assert meta["version"] == spec.VERSION == "superpgmt-eval-v1.3"
    per_clip = sum(n for _, n in starts.cells_with_starts())
    assert per_clip == 832
    assert len(rows) == 40 * per_clip * len(spec.REPLICATE_OFFSETS_M) == meta["cases"]
    assert all(r["frames"] - r["frame"] >= 512 for r in rows)
    assert starts.build(manifest)[1]["table_sha256"] == meta["table_sha256"]
    patterns = set()
    for clip in {r["clip"] for r in rows}:
        mine = [r for r in rows if r["clip"] == clip and r["replicate"] == 0]
        s1_by_cell = {}
        for r in mine:
            if r["in_s1"]:
                s1_by_cell.setdefault((r["terrain"], r["level"]), set()).add(r["start_index"])
        chosen = s1_by_cell[("flat", 0)]
        # One stratum of each block of eight, identical on every terrain cell.
        assert sorted(k // 8 for k in chosen) == list(range(16))
        assert all(v == chosen for v in s1_by_cell.values()) and len(s1_by_cell) == len(spec.S1_CELLS)
        hard = {r["start_index"] for r in mine if (r["terrain"], r["level"]) == ("stairs_up", 8)}
        medium = {r["start_index"] for r in mine if r["in_s2"] and r["terrain"] == "stairs_up" and r["level"] == 8}
        assert hard == set(range(128)) and chosen <= medium <= hard
        assert sorted(k // 2 for k in medium) == list(range(64))
        patterns.add(tuple(sorted(chosen)))
    assert len(patterns) > 1  # random per clip, not always the even strata
    # Replicates differ only by a 1 cm spawn offset.
    first = next(r for r in rows if r["terrain"] == "flat")
    pair = [r for r in rows if r["clip"] == first["clip"] and r["terrain"] == "flat" and r["start_index"] == first["start_index"]]
    assert [r["replicate"] for r in pair] == [0, 1]
    assert pair[0]["spawn_x"] == pair[0]["spawn_y"] == 0
    assert math.hypot(pair[1]["spawn_x"], pair[1]["spawn_y"]) == pytest.approx(0.01)
    starts.write(rows, meta, tmp_path / "table")
    back, _ = starts.read(tmp_path / "table")
    assert back == [{k: r[k] for k in starts.FIELDS} for r in rows]


def test_s1_violations_are_refused(tmp_path):
    rows, _ = starts.build(synthetic_dataset(tmp_path))
    clip = rows[0]["clip"]
    both = [dict(r) for r in rows]
    for r in both:  # take both strata of pair 0 in every cell of one clip
        if r["clip"] == clip and r["start_index"] in (0, 1):
            r["in_s1"] = True
    with pytest.raises(ValueError, match="S1"):
        starts.validate(both)
    drift = [dict(r) for r in rows]
    flat = [r for r in drift if r["clip"] == clip and r["terrain"] == "flat" and r["replicate"] == 0]
    s1 = {r["start_index"] for r in flat if r["in_s1"]}
    k = min(s1)
    swap = next(r["start_index"] for r in rows if r["clip"] == clip and r["in_s2"] and r["start_index"] // 8 == k // 8 and not r["in_s1"])
    for r in drift:  # move one S1 start on the stairs cell only
        if r["clip"] == clip and (r["terrain"], r["level"]) == ("stairs_up", 8) and r["start_index"] in (k, swap):
            r["in_s1"] = r["start_index"] == swap
    with pytest.raises(ValueError, match="differ between terrain cells"):
        starts.validate(drift)


@pytest.mark.parametrize("extent, steps", [(0.5, 0), (0.501, 1), (0.65, 1), (0.8, 1), (0.801, 2), (2.0, 5)])
def test_steps_crossed_hand_cases(extent, steps):
    # Generated plateau 1 m, riser lines at 0.5, 0.8, 1.1, ...
    assert spec.steps_crossed(extent) == steps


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


# ---------- subsets, partial suites (HS-Cross, S3) ----------


def test_subset_by_clip_and_replicate(tmp_path):
    rows, _ = starts.build(synthetic_dataset(tmp_path))
    clip = rows[0]["clip"]
    kept = starts.subset(rows, [clip])
    assert len(kept) == 832 * 2 and {r["clip"] for r in kept} == {clip}
    main = starts.subset(rows, None, 0)
    assert len(main) == len(rows) // 2 and {r["replicate"] for r in main} == {0}
    assert [r["case_id"] for r in main] == sorted(r["case_id"] for r in main)  # table order kept
    assert starts.subset(rows) is rows
    with pytest.raises(ValueError, match="Unknown clips"):
        starts.subset(rows, ["no_such_clip"])
    with pytest.raises(ValueError, match="Replicate"):
        starts.subset(rows, None, 7)


def hs_rows(cross_walk=True, cross_sprint=False):
    rows = []
    for clip, cat, cross in (("walkA", "Walk", cross_walk), ("sprintB", "Sprint", cross_sprint)):
        for cell in spec.S1_CELLS:
            rows.append(dict(clip=clip, category=cat, terrain=cell.terrain, level=cell.level, in_s1=True,
                             leaves_platform=cross, steps_crossed=int(cross), geometry=spec.GEOMETRY[cell.terrain]))
    return rows


def test_hs_cross_selects_by_reference_and_renormalises():
    rows = hs_rows(cross_walk=True, cross_sprint=False)
    layout = scoring.Layout(rows)
    ids = layout.members("HS-Cross")
    assert all(rows[i]["clip"] == "walkA" and spec.Cell(rows[i]["terrain"], rows[i]["level"]) in spec.HS_CELLS for i in ids)
    assert len(ids) == 4
    values = np.array([80.0 if r["clip"] == "walkA" else 0.0 for r in rows])
    r = scoring.summarize(layout, values, "HS-Cross", "sqrt")
    walk = math.sqrt(12) / (math.sqrt(12) + math.sqrt(2))
    assert r["value"] == pytest.approx(80.0)  # sprint has no crossing start: dropped, not counted as 0
    assert r["coverage"] == pytest.approx(walk)
    assert len(r["missing"]) == 4 and all(m.startswith("sprintB|stairs") for m in r["missing"])
    none = scoring.Layout(hs_rows(False, False))
    assert scoring.summarize(none, values, "HS-Cross", "sqrt")["value"] is None


def unit_of(err, success):
    return {"err_all_cm": np.asarray(err, float), "all_success": np.asarray(success, bool)}


def test_s3_missing_cells_are_not_zero_filled():
    rows = two_clip_rows()
    layout = scoring.Layout(rows)
    n = len(rows)
    walk = np.array([r["clip"] == "walkA" for r in rows])
    cand = unit_of(np.where(walk, 3.0, 9.0), walk)
    base = unit_of(np.full(n, 2.0), np.ones(n, bool))
    r = scoring.both_success_tracking(layout, cand, base, "err_all_cm")
    share = math.sqrt(12) / (math.sqrt(12) + math.sqrt(2))
    assert r["value"] == pytest.approx(1.0)  # zero-filling would give 0.71
    assert r["coverage"] == pytest.approx(share)
    assert sorted(r["missing"]) == sorted(f"sprintB|{c.key}" for c in spec.S3_CELLS)
    nobody = scoring.both_success_tracking(layout, unit_of(np.ones(n), np.zeros(n, bool)), base, "err_all_cm")
    assert nobody["value"] is None and nobody["coverage"] == 0.0


def exec_raw(steps, failed, reward=None, err=None):
    steps = np.asarray(steps, float)
    failed = np.asarray(failed, bool)
    n = len(steps)
    return dict(steps=steps, reward=np.asarray(reward if reward is not None else steps * 0.2, float), failed=failed,
                flag_tile_exit=np.zeros(n, bool), flag_motion_end=np.zeros(n, bool),
                err_all_cm=np.asarray(err if err is not None else np.ones(n), float))


def test_merge_is_case_level_mean_and_all_success():
    # case 0 succeeds twice, case 1 once (fails at step 250 in execution 2), case 2 never.
    e1 = exec_raw([500, 500, 100], [0, 0, 1], reward=[100, 90, 10], err=[2.0, 3.0, 9.0])
    e2 = exec_raw([500, 250, 100], [0, 1, 1], reward=[110, 40, 20], err=[4.0, 5.0, 9.0])
    u = scoring.merge([e1, e2])
    assert u["executions"] == 2
    assert u["success"].tolist() == [100.0, 50.0, 0.0]
    assert u["nr"].tolist() == pytest.approx([84.0, 52.0, 12.0])  # mean of 100*r/125 over executions
    assert u["all_success"].tolist() == [True, False, False]
    assert u["err_all_cm"].tolist() == pytest.approx([3.0, 4.0, 9.0])
    assert u["success_var"].tolist() == pytest.approx([0.0, 5000.0, 0.0])  # unbiased: (100-0)^2/2
    single = scoring.merge([e1])
    assert single["executions"] == 1 and np.isnan(single["nr_var"]).all()


def test_s3_common_success_requires_every_execution_of_both_checkpoints():
    rows = two_clip_rows()
    layout = scoring.Layout(rows)
    n = len(rows)
    ok = exec_raw(np.full(n, 500), np.zeros(n), err=np.full(n, 2.0))
    walk = np.array([r["clip"] == "walkA" for r in rows])
    # Candidate: sprint cases complete in execution 1 only -> not common successes.
    c1 = exec_raw(np.full(n, 500), np.zeros(n), err=np.full(n, 3.0))
    c2 = exec_raw(np.where(walk, 500, 300), ~walk, err=np.full(n, 3.0))
    r = scoring.both_success_tracking(layout, scoring.merge([c1, c2]), scoring.merge([ok, ok]), "err_all_cm")
    assert r["value"] == pytest.approx(1.0) and r["coverage"] == pytest.approx(math.sqrt(12) / (math.sqrt(12) + math.sqrt(2)))


def test_case_weights_reproduce_the_aggregate():
    rows = two_clip_rows(walk_starts=2)
    layout = scoring.Layout(rows)
    values = np.random.default_rng(3).uniform(0, 100, len(rows))
    for suite in scoring.FULL_SUITES:
        for scheme in ("sqrt", "macro", "clip"):
            w = scoring.case_weights(layout, suite, scheme)
            assert w @ values == pytest.approx(scoring.summarize(layout, values, suite, scheme))
    with pytest.raises(ValueError):
        scoring.case_weights(layout, "S1", "micro")


# ---------- keyed observation noise ----------


def test_keyed_noise_is_a_pure_function_of_case_step_term():
    case = torch.tensor([5, 9, 12, 5])
    a = noise.keyed_uniform(case, 3, 1, (7,))
    assert torch.equal(a[0], a[3])  # same case, same step, same term
    perm = torch.tensor([2, 0, 1])
    b = noise.keyed_uniform(case[:3][perm], 3, 1, (7,))
    assert torch.equal(b, a[:3][perm])  # batch position does not matter
    assert not torch.equal(noise.keyed_uniform(case, 4, 1, (7,)), a)
    assert not torch.equal(noise.keyed_uniform(case, 3, 2, (7,)), a)
    assert noise.keyed_uniform(case, 3, 1, (2, 3)).shape == (4, 2, 3)


def test_keyed_noise_distribution():
    u = noise.keyed_uniform(torch.arange(4000), 17, 0, (64,)).flatten().double()
    assert u.min() >= 0 and u.max() < 1 and u.dtype == torch.float64
    assert abs(u.mean().item() - 0.5) < 0.005 and abs(u.var().item() - 1 / 12) < 0.002
    hist = torch.histc(u, bins=10, min=0, max=1) / len(u)
    assert (hist - 0.1).abs().max() < 0.005
    v = noise.keyed_uniform(torch.arange(4000), 18, 0, (64,)).flatten().double()
    assert abs(torch.corrcoef(torch.stack([u, v]))[0, 1].item()) < 0.01


def test_keyed_noise_keeps_bounds_and_operation():
    pytest.importorskip("isaaclab.utils.noise")
    from isaaclab.utils.noise import noise_cfg

    ctx = noise.NoiseContext()
    ctx.begin(torch.tensor([1, 2, 3]), steps=5)
    f = noise.KeyedUniformNoise(ctx, term=0)
    cfg = noise_cfg.UniformNoiseCfg(n_min=-0.5, n_max=0.5, operation="add")
    data = torch.zeros(3, 4)
    out = f(data, cfg)
    assert out.abs().max() <= 0.5 and torch.equal(out, f(data, cfg))
    expected = noise.keyed_uniform(ctx.case, 0, 0, (4,)) * 1.0 - 0.5
    assert torch.allclose(out, expected)
    before = ctx.record.clone()
    f(data, cfg)  # a second computation in the same step is recorded once
    assert torch.equal(ctx.record, before)
    scale = noise_cfg.UniformNoiseCfg(n_min=torch.tensor([0.9, 1.0, 1.0, 1.1]), n_max=torch.tensor([1.1, 1.0, 1.0, 1.3]), operation="scale")
    y = f(torch.full((3, 4), 2.0), scale)
    assert torch.all(y[:, 1:3] == 2.0) and torch.all((y[:, 0] >= 1.8) & (y[:, 0] <= 2.2))
    ctx.mode = "global"
    torch.manual_seed(0)
    g1 = f(data, cfg)
    torch.manual_seed(0)
    assert torch.equal(g1, f(data, cfg)) and not torch.equal(g1, out)


# ---------- execution identity, metadata, comparability, screening vs formal ----------


def fake_run(tmp_path, name, rows, table_meta, outcome=1.0, failed=None, execution_id=None, checkpoint=None, **over):
    import hashlib
    import uuid

    d = tmp_path / name
    d.mkdir(parents=True)
    n = len(rows)
    execution_id = execution_id or uuid.uuid4().hex
    raw = dict(case_id=np.array([r["case_id"] for r in rows]), steps=np.full(n, 500.0),
               reward=np.full(n, 100.0 * outcome), failed=np.zeros(n, bool) if failed is None else np.asarray(failed, bool),
               flag_tile_exit=np.zeros(n, bool), flag_motion_end=np.zeros(n, bool), **{e: np.ones(n) for e in report.ERRORS})
    np.savez(d / "episodes.npz", execution_id=np.array(execution_id), **raw)
    sha = hashlib.sha256((d / "episodes.npz").read_bytes()).hexdigest()
    meta = dict(version=spec.VERSION, spec_sha256=spec.spec_hash(), execution_spec_sha256=spec.execution_spec_hash(),
                execution_id=execution_id, started_at="2026-12-17T00:00:00+00:00", finished_at="2026-12-17T00:01:00+00:00",
                outputs={"episodes.npz": sha}, table_sha256=table_meta["table_sha256"],
                run_rows_sha256=starts.table_hash(rows), order_sha256=starts.order_hash([r["case_id"] for r in rows]),
                batch_layout_sha256="b", clips=None, replicate=0, cases=n, valid_cases=n,
                checkpoint=checkpoint or name, checkpoint_sha256=checkpoint or name, iteration=50000, training_seed=42,
                run_dir="/runs/a", eval_seed=42, num_envs=1536, config_fingerprint="c", reward_config_sha256="r",
                reward_normalizer=125.0, initial_time_out="disabled", initial_state_sha256="i", noise_mode=noise.MODE,
                system=dict(gpu="RTX 4090", gpu_uuid="u", driver="550", torch="2", cuda="12", warp="1", newton="1"))
    meta.update(over)
    (d / "protocol.json").write_text(json.dumps(meta))
    return d


@pytest.fixture()
def table(tmp_path):
    rows, meta = starts.build(synthetic_dataset(tmp_path / "data"))
    return rows, meta, starts.subset(rows, None, 0)


def test_load_run_reverifies_hashes(tmp_path, table):
    rows, meta, main = table
    m, raw, got = report.load_run(fake_run(tmp_path, "ok", main, meta), rows, meta)
    assert got == main and "execution_id" not in raw
    with pytest.raises(ValueError, match="rows/order"):
        report.load_run(fake_run(tmp_path, "rows", main, meta, run_rows_sha256="0" * 64), rows, meta)
    with pytest.raises(ValueError, match="rows/order"):  # claims replicate 1 but holds replicate 0 records
        report.load_run(fake_run(tmp_path, "rep", main, meta, replicate=1), rows, meta)
    with pytest.raises(ValueError, match="another start table"):
        report.load_run(fake_run(tmp_path, "tab", main, meta, table_sha256="f" * 64), rows, meta)
    with pytest.raises(ValueError, match="normaliser"):
        report.load_run(fake_run(tmp_path, "norm", main, meta, reward_normalizer=100.0), rows, meta)
    with pytest.raises(ValueError, match="valid"):
        report.load_run(fake_run(tmp_path, "valid", main, meta, valid_cases=len(main) - 1), rows, meta)
    old = fake_run(tmp_path, "old", main, meta, version="superpgmt-eval-v1.1")
    with pytest.raises(report.HistoricalResult):
        report.load_run(old, rows, meta)
    assert report.load_run(old, rows, meta, strict=False)[0]["historical"]


def test_execution_identity_is_verified(tmp_path, table):
    rows, meta, main = table
    d = fake_run(tmp_path, "a", main, meta)
    pj = json.loads((d / "protocol.json").read_text())
    (d / "protocol.json").write_text(json.dumps(dict(pj, execution_id="f" * 32)))  # metadata edited, npz not
    with pytest.raises(ValueError, match="execution_id"):
        report.load_run(d, rows, meta)
    e = fake_run(tmp_path, "b", main, meta)
    pj = json.loads((e / "protocol.json").read_text())
    (e / "protocol.json").write_text(json.dumps(dict(pj, outputs={"episodes.npz": "0" * 64})))
    with pytest.raises(ValueError, match="differs from the file"):
        report.load_run(e, rows, meta)


def _two(tmp_path, table, **kw):
    rows, meta, main = table
    a = report.load_run(fake_run(tmp_path, "e1", main, meta, checkpoint="ck"), rows, meta)
    b = report.load_run(fake_run(tmp_path, "e2", main, meta, checkpoint="ck", outcome=0.99), rows, meta)
    return a, b


def test_pseudo_repeats_are_refused(tmp_path, table):
    import os
    import shutil

    rows, meta, main = table
    a, b = _two(tmp_path, table)
    assert len(report.units([a, b])) == 1  # same checkpoint, two executions: allowed
    with pytest.raises(ValueError, match="path or symlink"):  # the same directory twice
        report.units([a, report.load_run(tmp_path / "e1", rows, meta)])
    os.symlink(tmp_path / "e1", tmp_path / "link")
    with pytest.raises(ValueError, match="path or symlink"):
        report.units([a, report.load_run(tmp_path / "link", rows, meta)])
    (tmp_path / "hard").mkdir()
    os.link(tmp_path / "e1" / "episodes.npz", tmp_path / "hard" / "episodes.npz")
    shutil.copy(tmp_path / "e1" / "protocol.json", tmp_path / "hard" / "protocol.json")
    with pytest.raises(ValueError, match="execution_id|hard link"):
        report.units([a, report.load_run(tmp_path / "hard", rows, meta)])
    shutil.copytree(tmp_path / "e1", tmp_path / "copy")
    with pytest.raises(ValueError, match="execution_id"):
        report.units([a, report.load_run(tmp_path / "copy", rows, meta)])
    with pytest.raises(ValueError, match="1 executions, expected 2"):
        report.units([a])
    assert len(report.units([a], executions=1)) == 1  # single-run debug mode


def test_identical_results_with_new_ids_are_refused(tmp_path, table):
    rows, meta, main = table
    d1 = fake_run(tmp_path, "x1", main, meta, checkpoint="ck", execution_id="a" * 32)
    m1 = report.load_run(d1, rows, meta)[0]
    m2 = dict(m1, execution_id="b" * 32, _episodes_path="/other", _episodes_inode=(0, 1))
    with pytest.raises(ValueError, match="byte-identical"):
        report.check_independent([m1, m2])


def test_comparable_requires_same_machine(tmp_path, table):
    a, b = _two(tmp_path, table)
    report.check_comparable([a[0], b[0]])
    with pytest.raises(ValueError, match="driver"):
        report.check_comparable([a[0], dict(b[0], system=dict(b[0]["system"], driver="535"))])
    with pytest.raises(ValueError, match="initial_state"):
        report.check_comparable([a[0], dict(b[0], initial_state_sha256="x")])


def groups(seeds=(1, 2, 3), iters=(80000, 90000, 100000), arm="b"):
    return [[dict(training_seed=s, run_dir=f"/{arm}{s}", iteration=i, clips=None, replicate=0) for i in iters] for s in seeds]


def test_formal_checks():
    report.formal_checks(groups(arm="b"), groups(arm="c"), 100000)
    bad = [
        (groups((1,)), groups((1,), arm="c"), "training seeds"),
        (groups(iters=(70000, 90000, 100000)), groups(arm="c"), "last 3"),
        (groups((1, 1, 2)), groups((1, 1, 2), arm="c"), "repeat"),
        (groups((1, 2, 3)), groups((1, 2, 4), arm="c"), "paired"),
    ]
    for b, c, msg in bad:
        with pytest.raises(ValueError, match=msg):
            report.formal_checks(b, c, 100000)
    mixed = groups()
    mixed[0][1] = dict(mixed[0][1], training_seed=9)
    with pytest.raises(ValueError, match="mixes"):
        report.formal_checks(mixed, groups(arm="c"), 100000)
    sub = groups()
    sub[1][0] = dict(sub[1][0], clips=["walk1"])
    with pytest.raises(ValueError, match="full table"):
        report.formal_checks(sub, groups(arm="c"), 100000)


def arm_units(tmp_path, table, name, outcome, failed=None, executions=2):
    rows, meta, main = table
    loaded = [report.load_run(fake_run(tmp_path, f"{name}{k}", main, meta, checkpoint=name, failed=failed,
                                       outcome=outcome - 0.001 * k), rows, meta) for k in range(executions)]
    return report.units(loaded, executions)


def test_screening_cannot_adopt_and_formal_cannot_drop_gates(tmp_path, table):
    layout = scoring.Layout(table[2])
    b = arm_units(tmp_path, table, "base", 0.9)
    c = arm_units(tmp_path, table, "cand", 1.0)
    verdict, _ = report.compare(layout, [b], [c], mode="screening")
    assert verdict["verdict"] == "screening" and verdict["screening_signal"] in ("adopt", "insufficient", "worse")
    assert verdict["executions"] == 2 and verdict["simulation_noise_sd"]["S1.NR"] == pytest.approx(0.0, abs=0.01)
    with pytest.raises(ValueError, match="gates"):
        report.compare(layout, [b], [c], mode="formal", budget=50000, gates=[])
    with pytest.raises(ValueError, match="Not a formal"):
        report.compare(layout, [b], [c], mode="formal", budget=50000)
    b1 = arm_units(tmp_path / "s", table, "base", 0.9, executions=1)
    c1 = arm_units(tmp_path / "s", table, "cand", 1.0, executions=1)
    v1, _ = report.compare(layout, [b1], [c1])
    assert "Single-execution" in v1["note"] and v1["simulation_noise_sd"] is None
    with pytest.raises(ValueError, match="executions per checkpoint"):
        report.compare(layout, [b1], [c1], mode="formal", budget=50000)
    with pytest.raises(ValueError, match="more than one place"):
        report.compare(layout, [b], [b])


def test_s3_not_evaluable_triggers_review(tmp_path, table):
    layout = scoring.Layout(table[2])
    b = arm_units(tmp_path, table, "base", 1.0)
    c = arm_units(tmp_path, table, "cand", 1.0, failed=np.ones(len(table[2]), bool))
    verdict, _ = report.compare(layout, [b], [c])
    assert not verdict["tracking_diff_cm"]["err_all_cm"]["evaluable"]
    assert any("not evaluable" in r for r in verdict["review"])


# ---------- stability diagnostics, rule, calibration ----------


def outcome_pair(counts):
    """Two executions over n cases with given counts of (both success, s->f, f->s, both fail)."""
    ss, sf, fs, ff = counts
    first = [0] * ss + [0] * sf + [1] * fs + [1] * ff
    second = [0] * ss + [1] * sf + [0] * fs + [1] * ff
    n = len(first)
    steps = lambda f: np.where(np.asarray(f, bool), 250.0, 500.0)
    return exec_raw(steps(first), first), exec_raw(steps(second), second)


@pytest.mark.parametrize("counts, both, one, ff, again, jaccard", [
    ((2488, 23, 23, 26), 2488, 46, 26, 100 * 26 / 49, 100 * 26 / 72),  # Codex HS Base split 23/23 (sum 46)
    ((2446, 40, 39, 35), 2446, 79, 35, 100 * 35 / 74, 100 * 35 / 114),  # |F1| = f->s + both fail  # Codex HS R6c split 40/39 (sum 79)
])
def test_pair_stats_hand_cases(counts, both, one, ff, again, jaccard):
    a, b = outcome_pair(counts)
    oa, ob = scoring.outcomes(a), scoring.outcomes(b)
    d = report._pair_stats(oa["success"] > 0, ob["success"] > 0, oa["nr"], ob["nr"])
    assert (d["both_success"], d["one_each"], d["both_fail"]) == (both, one, ff)
    assert d["success_to_fail"] == counts[1] and d["fail_to_success"] == counts[2]
    assert d["p_fail_again_pct"] == pytest.approx(again) and d["failure_jaccard_pct"] == pytest.approx(jaccard)
    assert d["both_success_pct"] + d["one_each_pct"] + d["both_fail_pct"] == pytest.approx(100)


def test_overall_failure_overlap_definitions():
    # Codex: Base 61 failures in execution 1, 62 in execution 2, 33 in both.
    a, b = outcome_pair((7040 - 62 - 28, 29, 28, 33))  # |F1| = 28 + 33 = 61, |F2| = 29 + 33 = 62
    oa, ob = scoring.outcomes(a), scoring.outcomes(b)
    d = report._pair_stats(oa["success"] > 0, ob["success"] > 0, oa["nr"], ob["nr"])
    assert d["failures"] == [61, 62]
    assert d["p_fail_again_pct"] == pytest.approx(100 * 33 / 61)  # 54.10
    assert d["failure_jaccard_pct"] == pytest.approx(100 * 33 / 90)  # 36.67
    assert d["nr_diff_quantiles"]["50"] == 0.0 and set(d["nr_diff_quantiles"]) == {"5", "25", "50", "75", "95"}


def test_diagnostics_cover_suites_categories_directions_levels(tmp_path, table):
    rows, meta, main = table
    layout = scoring.Layout(main)
    n = len(main)
    a, b = outcome_pair((n - 3, 1, 1, 1))
    d = report.diagnostics(layout, a, b)
    assert {"all", "suite:S1", "suite:S2", "suite:HS"} <= d.keys()
    assert any(k.startswith("category:") for k in d) and "direction:ascend" in d and "direction:descend" in d
    assert "level:L8" in d and d["all"]["n"] == n


def unit_stub(nr, sr, sha="candidate"):
    return {"checkpoint_sha256": sha, "meta": [{"replicate": 0}], "unit": {"nr": np.asarray(nr, float), "success": np.asarray(sr, float)}}


def test_stability_rule_distinguishes_material_and_noise_level_flips():
    rows = two_clip_rows()
    layout = scoring.Layout(rows)
    n = len(rows)
    base = unit_stub(np.full(n, 90.0), np.full(n, 99.0), "base")
    same = report.stability(layout, (base, unit_stub(np.full(n, 90.05), np.full(n, 99.0))),
                            (base, unit_stub(np.full(n, 89.97), np.full(n, 99.0))))
    assert same["stable"] and same["noise_level_sign_flips"] == ["S1.NR", "S2.NR", "HS.NR"] and not same["material_sign_flips"]
    tol = spec.TOLERANCE["pair"]["S1.NR"]
    flip = report.stability(layout, (base, unit_stub(np.full(n, 90 + 2 * tol), np.full(n, 99.0))),
                            (base, unit_stub(np.full(n, 90 - 2 * tol), np.full(n, 99.0))))
    assert not flip["stable"] and "S1.NR" in flip["material_sign_flips"] and "S1.NR" in flip["moved_beyond_tolerance"]


def test_calibrate_predicts_known_noise():
    rows = two_clip_rows(walk_starts=40)
    layout = scoring.Layout(rows)
    n = len(rows)
    rng = np.random.default_rng(7)
    p = np.full(n, 0.9)  # every case fails with probability 0.1 per execution
    raws = [exec_raw(np.where(f, 250.0, 500.0), f) for f in (rng.random((6, n)) > p)]
    out = report.calibrate(layout, [dict(checkpoint="m", raws=raws)])
    w = scoring.case_weights(layout, "S1", "sqrt")
    truth = math.sqrt(2 * np.sum(w**2) * 0.09 * 100**2)  # Bernoulli variance in pp^2
    pred = out["per_checkpoint"]["m"]["predicted"]["S1.SR"]["single"]
    assert pred == pytest.approx(truth, rel=0.25)
    assert out["proposal"]["single"]["S1.SR"] >= 3 * pred - 1e-9
    assert out["proposal"]["pair"] is None  # one checkpoint: no pair
    with pytest.raises(ValueError, match="at least 3"):
        report.calibrate(layout, [dict(checkpoint="m", raws=raws[:2])])


def test_json_booleans_are_real_booleans():
    text = json.dumps({"a": np.bool_(True), "b": np.int64(3), "c": np.float32(0.5), "d": np.array([True])},
                      default=report.jsonable)
    assert json.loads(text) == {"a": True, "b": 3, "c": 0.5, "d": [True]}
    assert '"True"' not in text


def test_v11_table_is_accepted_only_with_its_frozen_hash(tmp_path):
    rows, meta = starts.build(synthetic_dataset(tmp_path / "d"))
    starts.write(rows, dict(meta, version="superpgmt-eval-v1.1"), tmp_path / "t")
    with pytest.raises(ValueError, match="different protocol version"):
        starts.read(tmp_path / "t")  # synthetic table is not the frozen LAFAN40 v1.1 table
    starts.write(rows, meta, tmp_path / "ok")
    assert starts.read(tmp_path / "ok")[1]["execution_spec_sha256"] == spec.execution_spec_hash()


def test_copied_result_with_rewritten_id_is_refused(tmp_path, table):
    import hashlib
    import shutil

    rows, meta, main = table
    a, _ = _two(tmp_path, table)
    shutil.copytree(tmp_path / "e1", tmp_path / "forged")
    f = tmp_path / "forged"
    with np.load(f / "episodes.npz") as d:
        raw = {k: d[k] for k in d.files}
    raw["execution_id"] = np.array("f" * 32)
    np.savez(f / "episodes.npz", **raw)
    m = json.loads((f / "protocol.json").read_text())
    m.update(execution_id="f" * 32, outputs={"episodes.npz": hashlib.sha256((f / "episodes.npz").read_bytes()).hexdigest()})
    (f / "protocol.json").write_text(json.dumps(m))
    forged = report.load_run(f, rows, meta)  # internally consistent, so it loads
    with pytest.raises(ValueError, match="byte-identical"):
        report.units([a, forged])


def test_archived_crossings_are_derived_without_mutating_rows():
    row = dict(two_clip_rows()[0], max_extent_m=0.6, leaves_platform=False, steps_crossed=0)
    corrected = scoring.Layout([row]).rows[0]
    assert corrected["steps_crossed"] == 1 and corrected["leaves_platform"]
    assert row["steps_crossed"] == 0 and not row["leaves_platform"]


def test_stability_checks_model_order_and_replicate():
    base, cand = unit_stub([], [], "base"), unit_stub([], [])
    for second in ((cand, base), (base, unit_stub([], [], "other")), (base, base)):
        with pytest.raises(ValueError, match="distinct checkpoints"):
            report.stability(None, (base, cand), second)
    cand["meta"][0]["replicate"] = 1
    with pytest.raises(ValueError, match="unperturbed"):
        report.stability(None, (base, cand), (base, cand))


def test_perturbation_is_descriptive_only(tmp_path, table):
    from dataclasses import replace

    b = arm_units(tmp_path, table, "base", 0.9)
    c = arm_units(tmp_path, table, "cand", 1.0)
    for u in b + c:
        for m in u["meta"]:
            m["replicate"] = 1
    layout = scoring.Layout([dict(r, replicate=1) for r in table[2]])
    assert report.summary(layout, b[0]["raws"])["mode"] == "perturbation-diagnostic"
    v, tab = report.compare(layout, [b], [c], decision=replace(spec.DECISION, bootstrap=10))
    assert "HS.SR.sqrt" in tab and v["verdict"] == "perturbation-diagnostic"
    assert not v["gates_applied"] and "screening_signal" not in v


def test_hard_motion_preserves_failed_starts_for_reward_only():
    layout = scoring.Layout(hs_rows())
    n = len(layout.rows)
    walk = np.array([r["category"] == "Walk" for r in layout.rows])
    base = dict(nr=np.full(n, 90.), success=np.full(n, 100.), all_success=np.ones(n, bool),
                **{key: np.full(n, 5.) for key in report.ERRORS})
    cand = dict(nr=np.where(walk, 95., 80.), success=np.where(walk, 100., 50.), all_success=walk,
                **{key: np.where(walk, 4., 99.) for key in report.ERRORS})
    result = report.hard_motion(layout, base, cand)
    for suite, cells in (("HS", 4), ("S2", 7)):
        rows = result[suite]
        assert rows["overall"]["common"] == cells
        assert rows["overall"]["cases"] == 2 * cells
        assert rows["overall"]["err_all_cm"]["delta"] == pytest.approx(-1)
        assert rows["category"]["Sprint"]["err_all_cm"]["candidate"] is None
        assert rows["category"]["Sprint"]["success"]["delta"] == pytest.approx(-50)
        assert rows["clip"]["sprintB"]["nr"]["delta"] == pytest.approx(-10)
        assert rows["category"]["Walk"]["err_lower_cm"]["baseline"] == pytest.approx(5)


def test_dense_masks_and_reference_cycle(table):
    layout = scoring.Layout(table[2])
    assert [len(layout.members(k)) for k in ("S1", "S2", "HS", "S3")] == [9600, 17920, 20480, 1920]
    assert starts.fall_cycle(np.array([.7, .2, .7]))
    assert not starts.fall_cycle(np.array([.2, .7, .2]))
    assert not starts.fall_cycle(np.array([.65, .2, .7]))


def test_reference_cycle_keeps_failures():
    rows = [dict(r, category="Fall Recovery", fall_cycle=True) for r in hs_rows() if r["clip"] == "walkA"]
    layout = scoring.Layout(rows)
    n = len(rows)
    a = dict(nr=np.full(n, 90.), success=np.full(n, 100.), all_success=np.ones(n, bool),
             **{k: np.full(n, 5.) for k in report.ERRORS})
    b = {k: v.copy() for k, v in a.items()}
    i = layout.members("HS")[0]
    b["all_success"][i], b["success"][i], b["nr"][i], b["err_all_cm"][i] = False, 0, 50, 99
    r = report.fall_recovery(layout, b, a)
    assert r["all"]["cases"] == 4 and r["all"]["common"] == 3
    assert r["all"]["nr"]["delta"] == -10 and r["all"]["success"]["delta"] == -25
    assert r["all"]["err_all_cm"]["delta"] == 0
    assert r["descend_L6"]["err_all_cm"]["candidate"] is None


def test_motion_phases_thresholds_and_order():
    from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import phases

    v = np.zeros((501, 2))
    v[:49, 0] = 3.1
    assert not phases.classify("Sprint", {"velocity": v})["sustained"]
    v[49, 0] = 3.1
    assert phases.classify("Sprint", {"velocity": v})["sustained"]
    assert phases.classify("Run", {"velocity": v}) == {"fast": True, "turn": False}
    v[50:80, 1] = 2
    assert phases.classify("Run", {"velocity": v})["turn"]
    assert phases.classify("Dance", {"joint_rms": np.full(501, 3.2)})["dynamic"]
    assert not phases.classify("Dance", {"joint_rms": np.zeros(501)})["dynamic"]
    assert phases.classify("Fall Recovery", {"height": np.array([.7, .2, .7])})["cycle"]


def test_jump_needs_takeoff_clearance_and_landing():
    from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import phases

    ground = np.zeros((501, 2), bool)
    bottom = np.zeros((501, 2))
    signals = dict(ground=ground, bottom=bottom)
    ground[10] = True
    bottom[11:30] = .08
    assert not phases.classify("Jump", signals)["flight"]
    ground[30] = True
    assert phases.classify("Jump", signals)["flight"]
    bottom[:, 0] = 0
    assert not phases.classify("Jump", signals)["flight"]


def test_fight_and_paired_phase_coverage():
    from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol import phases

    ground = np.zeros((501, 2), bool)
    ground[:20, 0] = True
    signals = dict(ground=ground, free=~ground, yaw_rate=np.full(501, 5.),
                   foot_height=np.full((501, 2), .4), foot_speed=np.full((501, 2), 3.))
    assert all(phases.classify("Fight", signals).values())
    signals["free"][:] = False
    assert phases.classify("Fight", signals) == {"spin": True, "kick": False, "single_support": False}
    rows = [dict(r, category="Run", frame=i) for i, r in enumerate(hs_rows()) if r["clip"] == "walkA"]
    meta = dict(table_sha256="a")
    index = dict(version=phases.VERSION, table_sha256="b", clips={"walkA": {str(r["frame"]): ["fast", "turn"] for r in rows}})
    with pytest.raises(ValueError, match="different"):
        phases.attach(rows, meta, index)
    index.update(meta)
    phases.attach(rows, meta, index)
    layout = scoring.Layout(rows)
    n = len(rows)
    base = dict(nr=np.full(n, 80.), success=np.full(n, 100.), all_success=np.ones(n, bool),
                **{k: np.full(n, 5.) for k in report.ERRORS})
    cand = dict(base, success=np.zeros(n), all_success=np.zeros(n, bool))
    r = report.phase_report(layout, cand, base)["Run"]
    assert r["all"]["cases"] == r["subgroups"]["fast"]["all"]["cases"] == 4
    assert r["subgroups"]["turn"]["all"]["success"]["delta"] == -100
    assert r["all"]["err_all_cm"]["delta"] is None


def test_dense_repeat_tolerances_require_matching_validated_calibration():
    meta = dict.fromkeys(report.MATCH, "same")
    meta.update(version=spec.VERSION, system={"gpu_uuid": "test-card"}, cases=33280, clips=None, replicate=0)
    metas = [dict(meta, checkpoint_sha256=str(i // 6)) for i in range(18)]
    keys = report.ENDPOINTS
    per = dict(executions=6, predicted={k: dict(single=1.0) for k in keys},
               observed={k: dict(single_sd=1.0, scores=[1, 2, 1, 2, 1, 2]) for k in keys})
    result = dict(per_checkpoint={str(i): per for i in range(3)},
                  proposal={kind: dict.fromkeys(keys, 3.0) for kind in ("single", "double", "pair")})
    result.update(report.calibration_checks(result, metas))
    assert result["status"] == "calibrated-single-machine" and result["exceed"] == 0
    tol = report.checked_tolerances(result, [meta])
    for changes in (dict(num_envs=1234), dict(replicate=1), dict(system={"gpu_uuid": "other"}), dict(table_sha256="new")):
        with pytest.raises(ValueError, match="scope"):
            report.checked_tolerances(result, [meta, dict(meta, **changes)])
    assert report.calibration_checks(result, metas[:-1])["status"] == "provisional"
    per["observed"]["HS.SR"]["single_sd"] = 1.51
    assert report.calibration_checks(result, metas)["status"] == "provisional"
    per["observed"]["HS.SR"].update(single_sd=1.0, scores=[1, 2, 1, 2, 1, 6])
    result.update(report.calibration_checks(result, metas))
    assert result["status"] == "provisional" and result["exceed"] == 15
    with pytest.raises(ValueError, match="pre-registered"):
        report.checked_tolerances(result, [meta])

    rows = [dict(r, fall_cycle=False) for r in two_clip_rows()]
    layout = scoring.Layout(rows)
    a = exec_raw(np.full(len(rows), 500), np.zeros(len(rows), bool))
    assert report.execution_consistency(layout, [a, a])["consistent"] is None
    assert report.execution_consistency(layout, [a, a], tolerances=tol)["consistent"] is True
