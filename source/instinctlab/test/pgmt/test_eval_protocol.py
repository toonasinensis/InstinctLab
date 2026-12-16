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
    assert meta["version"] == spec.VERSION == "superpgmt-eval-v1.1"
    per_clip = sum(spec.S2_STARTS if c in spec.S2_CELLS else spec.S1_STARTS for c in spec.S1_CELLS)
    assert per_clip == 176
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
        # One stratum of each adjacent pair, identical on every terrain cell.
        assert sorted(k // 2 for k in chosen) == list(range(8))
        assert all(v == chosen for v in s1_by_cell.values()) and len(s1_by_cell) == len(spec.S1_CELLS)
        hard = {r["start_index"] for r in mine if (r["terrain"], r["level"]) == ("stairs_up", 8)}
        assert hard == set(range(16)) and chosen <= hard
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
    swap = k ^ 1
    for r in drift:  # move one S1 start on the stairs cell only
        if r["clip"] == clip and (r["terrain"], r["level"]) == ("stairs_up", 8) and r["start_index"] in (k, swap):
            r["in_s1"] = r["start_index"] == swap
    with pytest.raises(ValueError, match="differ between terrain cells"):
        starts.validate(drift)


@pytest.mark.parametrize("extent, steps", [(0.5, 0), (0.65, 0), (0.66, 1), (0.95, 1), (0.951, 2), (2.0, 5)])
def test_steps_crossed_hand_cases(extent, steps):
    # Platform 1.3 m (riser line at 0.65 m), treads 0.3 m: lines at 0.65, 0.95, 1.25, ...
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
    assert len(kept) == 176 * 2 and {r["clip"] for r in kept} == {clip}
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


def test_s3_missing_cells_are_not_zero_filled():
    rows = two_clip_rows()
    layout = scoring.Layout(rows)
    n = len(rows)
    cand = {"err_all_cm": np.array([3.0 if r["clip"] == "walkA" else 9.0 for r in rows])}
    base = {"err_all_cm": np.full(n, 2.0)}
    walk_only = np.array([100.0 if r["clip"] == "walkA" else 0.0 for r in rows])
    r = scoring.both_success_tracking(layout, cand, base, walk_only, np.full(n, 100.0), "err_all_cm")
    walk = math.sqrt(12) / (math.sqrt(12) + math.sqrt(2))
    assert r["value"] == pytest.approx(1.0)  # zero-filling would give 0.71
    assert r["coverage"] == pytest.approx(walk)
    assert sorted(r["missing"]) == sorted(f"sprintB|{c.key}" for c in spec.S3_CELLS)
    nobody = scoring.both_success_tracking(layout, cand, base, np.zeros(n), np.full(n, 100.0), "err_all_cm")
    assert nobody["value"] is None and nobody["coverage"] == 0.0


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


# ---------- run metadata, comparability, screening vs formal ----------


def fake_run(tmp_path, name, rows, table_meta, outcome=1.0, **over):
    d = tmp_path / name
    d.mkdir(parents=True)
    n = len(rows)
    raw = dict(case_id=np.array([r["case_id"] for r in rows]), steps=np.full(n, 500.0),
               reward=np.full(n, 100.0 * outcome), failed=np.zeros(n, bool), flag_tile_exit=np.zeros(n, bool),
               flag_motion_end=np.zeros(n, bool), **{e: np.ones(n) for e in report.ERRORS})
    np.savez(d / "episodes.npz", **raw)
    meta = dict(version=spec.VERSION, spec_sha256=spec.spec_hash(), table_sha256=table_meta["table_sha256"],
                run_rows_sha256=starts.table_hash(rows), order_sha256=starts.order_hash([r["case_id"] for r in rows]),
                batch_layout_sha256="b", clips=None, replicate=0, cases=n, valid_cases=n,
                checkpoint_sha256=name, iteration=50000, training_seed=42, run_dir="/runs/a", eval_seed=42,
                num_envs=1536, config_fingerprint="c", reward_config_sha256="r", reward_normalizer=125.0,
                initial_time_out="disabled", initial_state_sha256="i", noise_mode=noise.MODE,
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
    assert got == main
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
    old = fake_run(tmp_path, "old", main, meta, version="superpgmt-eval-v1")
    with pytest.raises(report.HistoricalResult):
        report.load_run(old, rows, meta)
    assert report.load_run(old, rows, meta, strict=False)[0]["historical"]


def test_comparable_requires_same_machine_and_distinct_checkpoints(tmp_path, table):
    rows, meta, main = table
    a = report.load_run(fake_run(tmp_path, "a", main, meta), rows, meta)[0]
    b = report.load_run(fake_run(tmp_path, "b", main, meta), rows, meta)[0]
    report.check_comparable([a, b])
    c = dict(b, system=dict(b["system"], driver="535"))
    with pytest.raises(ValueError, match="driver"):
        report.check_comparable([a, c])
    with pytest.raises(ValueError, match="more than once"):
        report.check_comparable([a, dict(a)])
    with pytest.raises(ValueError, match="initial_state"):
        report.check_comparable([a, dict(b, initial_state_sha256="x")])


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


def test_screening_cannot_adopt_and_formal_cannot_drop_gates(tmp_path, table):
    rows, meta, main = table
    layout = scoring.Layout(main)
    b = report.load_run(fake_run(tmp_path, "b", main, meta, outcome=0.9), rows, meta)
    c = report.load_run(fake_run(tmp_path, "c", main, meta, outcome=1.0), rows, meta)
    verdict, _ = report.compare(layout, [[b[1]]], [[c[1]]], [[b[0]]], [[c[0]]], mode="screening")
    assert verdict["verdict"] == "screening" and verdict["screening_signal"] in ("adopt", "insufficient", "worse")
    with pytest.raises(ValueError, match="gates"):
        report.compare(layout, [[b[1]]], [[c[1]]], [[b[0]]], [[c[0]]], mode="formal", budget=50000, gates=[])
    with pytest.raises(ValueError, match="Not a formal"):
        report.compare(layout, [[b[1]]], [[c[1]]], [[b[0]]], [[c[0]]], mode="formal", budget=50000)


def test_s3_not_evaluable_triggers_review(tmp_path, table):
    rows, meta, main = table
    layout = scoring.Layout(main)
    b = report.load_run(fake_run(tmp_path, "b", main, meta), rows, meta)
    c = report.load_run(fake_run(tmp_path, "c", main, meta), rows, meta)
    failing = dict(c[1], failed=np.ones(len(main), bool))  # candidate completes nothing
    verdict, _ = report.compare(layout, [[b[1]]], [[failing]], [[b[0]]], [[c[0]]])
    assert not verdict["tracking_diff_cm"]["err_all_cm"]["evaluable"]
    assert any("not evaluable" in r for r in verdict["review"])


def test_repeatability_hand_example(tmp_path, table):
    rows, meta, main = table
    layout = scoring.Layout(main)
    n = len(main)
    first = report.load_run(fake_run(tmp_path, "a", main, meta), rows, meta)[1]
    second = dict(first, failed=first["failed"].copy(), reward=first["reward"].copy())
    second["failed"][[0, 1]] = True
    third = dict(first, failed=first["failed"].copy())
    third["failed"][[1, 2]] = True
    r = report.repeatability(layout, third, second)
    assert r["success_flips"] == 2 and r["success_to_fail"] == 1 and r["fail_to_success"] == 1
    assert r["failure_overlap_pct"] == pytest.approx(100 / 3)
    same = report.repeatability(layout, first, first)
    assert same["success_flips"] == 0 and all(same["within_tolerance"].values())
    assert n > 0
