"""Loading with identity and metadata checks, summaries, paired comparisons, stability, TensorBoard.

Statistics run on units: one checkpoint's executions merged per case (scoring.merge). The main score uses
spec.MAIN_EXECUTIONS independent unperturbed executions; single-execution units are a debugging mode.
"""

import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from . import phases, scoring, spec, starts

# Every v1.2 execution records these; a result without them is historical (summaries only, never compared).
REQUIRED = (
    "version", "spec_sha256", "execution_spec_sha256", "execution_id", "started_at", "finished_at", "outputs",
    "table_sha256", "run_rows_sha256", "order_sha256", "batch_layout_sha256", "clips", "replicate", "cases",
    "valid_cases", "checkpoint_sha256", "iteration", "training_seed", "run_dir", "eval_seed", "num_envs",
    "config_fingerprint", "reward_config_sha256", "reward_normalizer", "initial_time_out",
    "initial_state_sha256", "noise_mode", "system",
)
# Must be identical across every execution of one comparison.
MATCH = (
    "table_sha256", "run_rows_sha256", "order_sha256", "batch_layout_sha256", "clips", "replicate", "cases",
    "eval_seed", "num_envs", "config_fingerprint", "reward_config_sha256", "initial_state_sha256", "noise_mode",
    "execution_spec_sha256",
)
SYSTEM_MATCH = ("gpu", "gpu_uuid", "driver", "torch", "cuda", "warp", "newton")
ERRORS = ("err_upper_cm", "err_lower_cm", "err_all_cm")
ENDPOINTS = spec.TOLERANCE_ENDPOINTS


class HistoricalResult(ValueError):
    """A run without the metadata v1.2 needs: usable for historical summaries only."""


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jsonable(obj):
    """JSON default: numpy scalars and arrays become native types (booleans stay real booleans)."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def load_run(directory, table_rows, table_meta, strict=True):
    """Load one execution and re-derive its rows from the verified start table; hashes are checked, not trusted.

    Returns (meta, raw, rows). meta gains '_episodes_path' (resolved) and '_episodes_inode'. With strict=False
    a historical run returns rows=None and meta['historical']=True.
    """
    directory = Path(directory)
    meta = json.loads((directory / "protocol.json").read_text())
    episodes = directory / "episodes.npz"
    with np.load(episodes) as data:
        raw = {k: data[k] for k in data.files}
    stored_id = str(raw.pop("execution_id")) if "execution_id" in raw else None
    missing = [k for k in REQUIRED if k not in meta]
    archived = table_meta["version"] != spec.VERSION
    version = spec.V12 if archived else spec.VERSION
    expected = spec.V12_EXECUTION_HASH if archived else spec.execution_spec_hash()
    if meta.get("version") != version or meta.get("execution_spec_sha256") != expected or missing:
        if strict:
            raise HistoricalResult(f"{directory}: version {meta.get('version')}, missing {missing}; historical only")
        meta["historical"] = True
        return meta, raw, None
    if stored_id != meta["execution_id"]:
        raise ValueError(f"{directory}: execution_id in episodes.npz does not match protocol.json")
    if _sha256(episodes) != meta["outputs"].get("episodes.npz"):
        raise ValueError(f"{directory}: episodes.npz differs from the file this execution wrote")
    if meta["table_sha256"] != table_meta["table_sha256"]:
        raise ValueError(f"{directory}: evaluated another start table ({meta['table_sha256'][:12]})")
    rows = starts.subset(table_rows, meta["clips"], meta["replicate"])
    if (
        len(rows) != meta["cases"]
        or starts.table_hash(rows) != meta["run_rows_sha256"]
        or starts.order_hash([r["case_id"] for r in rows]) != meta["order_sha256"]
    ):
        raise ValueError(f"{directory}: recorded rows/order do not match the table subset it claims")
    n = len(rows)
    if any(len(v) != n for v in raw.values()):
        raise ValueError(f"{directory}: record lengths differ from {n} cases")
    if not np.array_equal(raw["case_id"], [r["case_id"] for r in rows]):
        raise ValueError(f"{directory}: case ids in episodes.npz do not follow the table order")
    if meta["valid_cases"] != n or not np.isfinite(raw["reward"]).all():
        raise ValueError(f"{directory}: {meta['valid_cases']}/{n} valid cases")
    if meta["reward_normalizer"] != spec.REWARD_NORMALIZER or meta["initial_time_out"] != "disabled":
        raise ValueError(f"{directory}: reward normaliser or initial_time_out differs from the protocol")
    stat = os.stat(episodes)
    meta["_results_sha256"] = results_hash(raw)
    meta["_episodes_path"] = os.path.realpath(episodes)
    meta["_episodes_inode"] = (stat.st_dev, stat.st_ino)
    return meta, raw, rows


def results_hash(raw):
    """sha256 of the per-episode arrays without the execution_id: a copied result with a rewritten id keeps it."""
    h = hashlib.sha256()
    for k in sorted(raw):
        a = np.ascontiguousarray(raw[k])
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def check_comparable(metas):
    """Same table, order, batching, configuration, noise and machine for every execution."""
    for key in MATCH:
        values = {json.dumps(m[key], sort_keys=True) for m in metas}
        if len(values) != 1:
            raise ValueError(f"Executions differ in {key}; results are not comparable")
    for key in SYSTEM_MATCH:
        values = {str(m["system"].get(key)) for m in metas}
        if len(values) != 1:
            raise ValueError(f"Executions differ in system.{key} {sorted(values)}; compare on one machine and GPU only")


def check_independent(metas):
    """Distinct physical executions: no shared execution_id, directory, file, link or copied result."""
    for key, label in (("_episodes_path", "result file (path or symlink)"), ("_episodes_inode", "result file (hard link)"),
                       ("execution_id", "execution_id")):
        values = [json.dumps(m[key]) for m in metas]
        if len(set(values)) != len(values):
            raise ValueError(f"The same {label} is used by more than one execution")
    shas = [m.get("_results_sha256") or m["outputs"]["episodes.npz"] for m in metas]
    if len(set(shas)) != len(shas):
        raise ValueError("Two executions have byte-identical results: a copied result cannot count as a repeat")


def by_checkpoint(loaded):
    groups = {}
    for item in loaded:
        groups.setdefault(item[0]["checkpoint_sha256"], []).append(item)
    return groups


def units(loaded, executions=spec.MAIN_EXECUTIONS):
    """Merge exactly `executions` independent runs of each checkpoint."""
    out = []
    for sha, items in by_checkpoint(loaded).items():
        if len(items) != executions:
            raise ValueError(f"checkpoint {items[0][0]['checkpoint']}: {len(items)} executions, expected {executions}")
        metas = [m for m, _, _ in items]
        raws = [r for _, r, _ in items]
        check_independent(metas)
        out.append(dict(meta=metas, raws=raws, rows=items[0][2], unit=scoring.merge(raws),
                        checkpoint_sha256=sha, iteration=metas[0]["iteration"], checkpoint=metas[0]["checkpoint"]))
    return sorted(out, key=lambda u: u["iteration"])


def _group_by(layout, keyfn):
    groups = {}
    for i, r in enumerate(layout.rows):
        groups.setdefault(keyfn(r), []).append(i)
    return groups


DIMENSIONS = {
    "category": lambda r: r["category"],
    "cell": lambda r: f"{r['terrain']}@L{r['level']}",
    "direction": lambda r: r["geometry"],
    "level": lambda r: f"L{r['level']}",
    "direction_level": lambda r: f"{r['geometry']}@L{r['level']}",
    "clip": lambda r: r["clip"],
    "category_hs": lambda r: r["category"] if spec.Cell(r["terrain"], r["level"]) in spec.HS_CELLS else None,
}


def _subsets(layout):
    """Case subsets for diagnostics: suites, categories, directions, levels."""
    out = {f"suite:{s}": layout.members(s) for s in scoring.FULL_SUITES}
    for dim in ("category", "direction", "level", "direction_level", "cell"):
        for key, idx in sorted(_group_by(layout, DIMENSIONS[dim]).items(), key=lambda kv: str(kv[0])):
            out[f"{dim}:{key}"] = np.asarray(idx)
    return out


def breakdown(layout, unit):
    """Unweighted descriptive tables over all evaluated cases of a unit: NR, SR, all-success tracking error."""
    out = {}
    for dim, fn in DIMENSIONS.items():
        table = {}
        for key, idx in sorted(_group_by(layout, fn).items(), key=lambda kv: str(kv[0])):
            if key is None:
                continue
            idx = np.asarray(idx)
            done = idx[unit["all_success"][idx]]
            table[key] = dict(
                n=int(len(idx)), nr=float(unit["nr"][idx].mean()), success=float(unit["success"][idx].mean()),
                failures_mean=float(unit["failed"][idx].sum() / 100.0),
                **{e: (float(np.mean(unit[e][done])) if len(done) else None) for e in ERRORS},
            )
        out[dim] = table
    return out


def hs_cross_coverage(layout):
    hs = layout.members("HS")
    cross = set(layout.members("HS-Cross").tolist())
    per = {}
    for i in hs:
        r = layout.rows[i]
        c = per.setdefault(r["category"], dict(hs=0, cross=0, steps={}))
        c["hs"] += 1
        c["cross"] += int(i in cross)
        c["steps"][str(r["steps_crossed"])] = c["steps"].get(str(r["steps_crossed"]), 0) + 1
    for c in per.values():
        c["share"] = c["cross"] / c["hs"] if c["hs"] else None
    return dict(cases=len(cross), share=len(cross) / max(len(hs), 1), by_category=per)


def endpoint_values(layout, outcome):
    return {f"{s}.{n}": scoring.summarize(layout, outcome[m], s, "sqrt")
            for s in scoring.FULL_SUITES for m, n in (("nr", "NR"), ("success", "SR"))}


def _phase_scores(rows, ids, selected, unit, baseline):
    """Micro averages on reference-selected HS cases. Failures count for NR and SR."""
    result = {}
    groups = {"all": selected}
    for cell in spec.HS_LIST:
        groups[f"{spec.GEOMETRY[cell.terrain]}_L{cell.level}"] = [
            i for i in selected if rows[i]["terrain"] == cell.terrain and rows[i]["level"] == cell.level
        ]
    common = unit["all_success"].copy()
    if baseline is not None:
        common &= baseline["all_success"]
    for name, group in groups.items():
        keep = [i for i in group if common[i]]
        row = dict(cases=len(group), common=len(keep))
        for metric in ("nr", "success", *ERRORS):
            sample = keep if metric in ERRORS else group
            value = float(np.mean(unit[metric][sample])) if sample else None
            if baseline is None:
                row[metric] = value
            else:
                ref = float(np.mean(baseline[metric][sample])) if sample else None
                row[metric] = dict(baseline=ref, candidate=value, delta=value - ref if sample else None)
        result[name] = row
    return dict(eligible_hs=len(ids), **result)


def phase_report(layout, unit, baseline=None):
    """Per-category union and overlapping subgroups. Never used for gates."""
    rows = layout.rows
    labeled = "motion_phases" in rows[0]
    if not labeled and "fall_cycle" not in rows[0]:
        return {}
    hs = layout.members("HS")
    result = {}
    for cat, labels in phases.LABELS.items():
        if not labeled and cat != "Fall Recovery":
            continue
        ids = [i for i in hs if rows[i]["category"] == cat]
        if not ids:
            continue
        selected = [i for i in ids if rows[i]["motion_phases"]] if labeled else [i for i in ids if rows[i]["fall_cycle"]]
        scores = _phase_scores(rows, ids, selected, unit, baseline)
        if len(labels) > 1:
            scores["subgroups"] = {
                label: _phase_scores(rows, ids, [i for i in selected if label in rows[i]["motion_phases"]], unit, baseline)
                for label in labels
            }
        result[cat] = scores
    return result


def fall_recovery(layout, unit, baseline=None):
    return phase_report(layout, unit, baseline).get("Fall Recovery")


def summary(layout, raws, *, tolerances=None):
    """Main (case-level mean over executions) scores, per-execution scores and, for two executions, diagnostics."""
    unit = scoring.merge(raws)
    out = dict(executions=len(raws), mode="main" if len(raws) == spec.MAIN_EXECUTIONS else "single-debug"
               if len(raws) == 1 else f"{len(raws)}-execution")
    if layout.rows[0].get("replicate", 0) != spec.MAIN_REPLICATE:
        out["mode"] = "perturbation-diagnostic"
    out["motion_phases_hs"] = phase_report(layout, unit)
    out["fall_recovery_hs"] = out["motion_phases_hs"].get("Fall Recovery")
    out["audit"] = dict(
        tile_exit_pct=float(unit["tile_exit"].mean()),
        motion_end_pct=float(unit["motion_end"].mean()),
        failed_pct=float(unit["failed"].mean()),
        first_step_failures=float(np.mean([np.count_nonzero((r["steps"] == 1) & r["failed"].astype(bool))
                                           for r in raws])),
        cases=len(layout.rows),
    )
    for suite in scoring.FULL_SUITES:
        out[suite] = {
            metric: {scheme: scoring.summarize(layout, unit[metric], suite, scheme) for scheme in scoring.SCHEMES}
            for metric in ("nr", "success", "ar")
        }
        out[suite]["category"] = {
            metric: scoring.category_scores(layout, layout.cell_means(unit[metric], suite)[0], suite)
            for metric in ("nr", "success")
        }
    cross = {metric: scoring.summarize(layout, unit[metric], "HS-Cross", "sqrt") for metric in ("nr", "success")}
    out["HS-Cross"] = dict(
        nr=cross["nr"]["value"], success=cross["success"]["value"], weight_coverage=cross["nr"]["coverage"],
        missing=cross["nr"]["missing"], selection=hs_cross_coverage(layout),
    )
    out["S3"] = {}
    for key in ERRORS:
        r = scoring.summarize(layout, unit[key], "S3", "sqrt", mask=unit["all_success"])
        out["S3"][key] = dict(value=r["value"], coverage=r["coverage"], missing=r["missing"],
                              evaluable=r["value"] is not None,
                              definition="cases completed in every execution; error = mean over executions")
    out["per_execution"] = [endpoint_values(layout, scoring.outcomes(r)) for r in raws]
    if len(raws) == 2:
        out["consistency"] = execution_consistency(layout, raws, tolerances=tolerances)
        out["stability"] = diagnostics(layout, raws[0], raws[1])
    out["breakdown"] = breakdown(layout, unit)
    return out


def calibration_scope(meta):
    """Reuse a calibration only for the same input table, batch layout, device and simulator stack."""
    system = {key: meta["system"].get(key) for key in (*SYSTEM_MATCH, "isaaclab")}
    return dict(system=system, **{key: meta[key] for key in ("version", *MATCH)})


def calibration_checks(result, metas):
    """Apply the pre-registered v1.3 rule to validated, comparable and independent executions."""
    per = list(result["per_checkpoint"].values())
    scope = calibration_scope(metas[0])
    full_cases = sum(spec.CLIP_COUNTS.values()) * sum(n for _, n in starts.cells_with_starts())
    eligible = (
        scope["version"] == spec.VERSION and scope["system"]["gpu_uuid"] and scope["replicate"] == 0
        and scope["clips"] is None and scope["cases"] == full_cases and len(metas) == 18
        and len({m["checkpoint_sha256"] for m in metas}) == len(per) == 3
        and all(r["executions"] == 6 for r in per)
    )
    ratios, exceed = {}, 0
    for key in ENDPOINTS:
        squared = []
        for r in per:
            observed, predicted = r["observed"][key], r["predicted"][key]["single"]
            if predicted > 0:
                squared.append((observed["single_sd"] / predicted) ** 2)
            exceed += sum(abs(a - b) > result["proposal"]["single"][key]
                          for a, b in combinations(observed["scores"], 2))
        ratios[key] = float(np.sqrt(np.mean(squared))) if len(squared) == len(per) else None
    passed = eligible and exceed <= 3 and all(v is not None and 0.6 <= v <= 1.5 for v in ratios.values())
    return dict(scope=scope, pooled_ratio=ratios, exceed=exceed,
                status=spec.CALIBRATED_STATUS if passed else "provisional")


def checked_tolerances(calibration, metas):
    if calibration.get("status") != spec.CALIBRATED_STATUS:
        raise ValueError("Calibration did not pass the pre-registered checks")
    for meta in metas:
        if meta["version"] != spec.VERSION or calibration.get("scope") != calibration_scope(meta):
            raise ValueError("Calibration scope differs from the evaluation table, execution settings or hardware")
    tol = calibration["proposal"]
    for kind in ("single", "double", "pair"):
        if not tol.get(kind) or set(tol[kind]) != set(ENDPOINTS) or not all(
            np.isfinite(v) and v > 0 for v in tol[kind].values()
        ):
            raise ValueError(f"Invalid calibration tolerance for {kind}")
    return tol


def _tolerances(layout, calibration):
    return calibration if "fall_cycle" in layout.rows[0] else spec.TOLERANCE


def execution_consistency(layout, raws, *, tolerances=None):
    """|execution 1 - execution 2| per endpoint against the single-execution tolerance."""
    a, b = (endpoint_values(layout, scoring.outcomes(r)) for r in raws[:2])
    diff = {k: b[k] - a[k] for k in ENDPOINTS}
    tol = _tolerances(layout, tolerances)
    if tol is None:
        return dict(diff=diff, tolerance=None, tolerance_status=spec.TOLERANCE_STATUS,
                    within_tolerance=None, consistent=None)
    within = {k: bool(abs(diff[k]) <= tol["single"][k]) for k in ENDPOINTS}
    return dict(diff=diff, tolerance=tol["single"], tolerance_status=spec.CALIBRATED_STATUS,
                within_tolerance=within, consistent=all(within.values()))


def _pair_stats(s1, s2, nr1, nr2):
    f1, f2 = ~s1, ~s2
    n = len(s1)
    both_fail = int((f1 & f2).sum())
    union = int((f1 | f2).sum())
    d = nr2 - nr1
    pct = lambda x: 100.0 * x / n if n else None
    return dict(
        n=n,
        both_success=int((s1 & s2).sum()), both_success_pct=pct((s1 & s2).sum()),
        both_fail=both_fail, both_fail_pct=pct(both_fail),
        one_each=int((s1 != s2).sum()), one_each_pct=pct((s1 != s2).sum()),
        success_to_fail=int((s1 & f2).sum()), fail_to_success=int((f1 & s2).sum()),
        failures=[int(f1.sum()), int(f2.sum())],
        # P(fail in execution 2 | fail in execution 1) = |F1 & F2| / |F1|.
        p_fail_again_pct=100.0 * both_fail / f1.sum() if f1.sum() else None,
        # Jaccard overlap of the two failure sets = |F1 & F2| / |F1 | F2|.
        failure_jaccard_pct=100.0 * both_fail / union if union else None,
        nr_diff_mean=float(d.mean()) if n else None,
        nr_absdiff_mean=float(np.abs(d).mean()) if n else None,
        nr_diff_quantiles={str(q): float(np.percentile(d, q)) for q in (5, 25, 50, 75, 95)} if n else None,
    )


def diagnostics(layout, first, second):
    """Execution-to-execution agreement of one checkpoint (diagnostic only, never a gate)."""
    a, b = scoring.outcomes(first), scoring.outcomes(second)
    s1, s2 = a["success"] > 0, b["success"] > 0
    out = {"all": _pair_stats(s1, s2, a["nr"], b["nr"])}
    for name, idx in _subsets(layout).items():
        out[name] = _pair_stats(s1[idx], s2[idx], a["nr"][idx], b["nr"][idx])
    return out


def _per_seed(arm, metric):
    """arm: list over seeds of lists of units. Per seed: mean over checkpoints of the unit metric."""
    return [np.mean([u["unit"][metric] for u in group], 0) for group in arm]


def noise_floor(layout, baseline, candidate):
    """SD of each endpoint difference due to simulation noise alone, from within-unit execution variance."""
    out = {}
    for suite in scoring.FULL_SUITES:
        w = scoring.case_weights(layout, suite, "sqrt")
        for metric, name in (("nr", "NR"), ("success", "SR")):
            var = 0.0
            seeds = len(baseline)
            for bg, cg in zip(baseline, candidate):
                c = len(bg)
                for bu, cu in zip(bg, cg):
                    vb = bu["unit"][metric + "_var"] / bu["unit"]["executions"]
                    vc = cu["unit"][metric + "_var"] / cu["unit"]["executions"]
                    var = var + float(np.sum(w**2 * (vb + vc))) / (seeds * c) ** 2
            out[f"{suite}.{name}"] = float(np.sqrt(var)) if np.isfinite(var) else None
    return out


def formal_checks(baseline_metas, candidate_metas, budget):
    """baseline_metas/candidate_metas: list over seed groups of lists of unit metas (first execution of each)."""
    problems = []
    expected = [budget - spec.CHECKPOINT_SPACING * k for k in reversed(range(spec.FORMAL_CHECKPOINTS))]
    seeds = {}
    for arm, groups in (("baseline", baseline_metas), ("candidate", candidate_metas)):
        if len(groups) < spec.FORMAL_MIN_SEEDS:
            problems.append(f"{arm}: {len(groups)} training seeds < {spec.FORMAL_MIN_SEEDS}")
        arm_seeds = []
        for g in groups:
            s = {m["training_seed"] for m in g}
            runs = {m["run_dir"] for m in g}
            if None in s or len(s) != 1 or len(runs) != 1:
                problems.append(f"{arm}: a group mixes training seeds {s} or runs {runs}")
            if sorted(m["iteration"] for m in g) != expected:
                problems.append(f"{arm}: iterations {sorted(m['iteration'] for m in g)} are not the last "
                                f"{spec.FORMAL_CHECKPOINTS} checkpoints {expected} of budget {budget}")
            if any(m["clips"] is not None for m in g) or any(m["replicate"] != spec.MAIN_REPLICATE for m in g):
                problems.append(f"{arm}: formal results need the full table and the unperturbed replicate")
            arm_seeds.append(next(iter(s)) if len(s) == 1 else None)
        if len(set(arm_seeds)) != len(arm_seeds):
            problems.append(f"{arm}: training seeds repeat across groups {arm_seeds}")
        seeds[arm] = arm_seeds
    if seeds["baseline"] != seeds["candidate"]:
        problems.append(f"seed groups are not paired in the same order: {seeds['baseline']} vs {seeds['candidate']}")
    if problems:
        raise ValueError("Not a formal comparison: " + "; ".join(problems))


def compare(layout, baseline, candidate, mode="screening", budget=None, gates=None, decision=spec.DECISION, *, tolerances=None):
    """baseline/candidate: list over matched training seeds of lists of units (see units())."""
    if len(baseline) != len(candidate):
        raise ValueError("Baseline and candidate need the same number of seed groups")
    all_units = [u for g in baseline + candidate for u in g]
    check_comparable([m for u in all_units for m in u["meta"]])
    shas = [u["checkpoint_sha256"] for u in all_units]
    if len(set(shas)) != len(shas):
        raise ValueError("The same checkpoint appears in more than one place of the comparison")
    check_independent([m for u in all_units for m in u["meta"]])
    executions = {u["unit"]["executions"] for u in all_units}
    if len(executions) != 1:
        raise ValueError(f"Units mix execution counts {sorted(executions)}")
    executions = executions.pop()
    if mode == "formal":
        if executions != spec.MAIN_EXECUTIONS:
            raise ValueError(f"Formal comparisons need {spec.MAIN_EXECUTIONS} executions per checkpoint")
        if gates is not None and set(gates) != set(decision.noninferiority):
            raise ValueError("Formal comparisons apply every non-inferiority gate; --gates cannot remove any")
        if budget is None:
            raise ValueError("Formal comparisons need --budget")
        formal_checks([[u["meta"][0] for u in g] for g in baseline], [[u["meta"][0] for u in g] for g in candidate],
                      budget)
    elif mode != "screening":
        raise ValueError(mode)
    endpoints, table = {}, {}
    for suite in (*scoring.FULL_SUITES, "HS-Cross"):
        for metric, name in (("nr", "NR"), ("success", "SR")):
            for scheme in scoring.SCHEMES if suite != "HS-Cross" else ("sqrt",):
                r = scoring.paired(
                    layout, _per_seed(candidate, metric), _per_seed(baseline, metric), suite, scheme,
                    decision.bootstrap, decision.bootstrap_seed,
                )
                table[f"{suite}.{name}.{scheme}"] = r
                if scheme == "sqrt" and suite != "HS-Cross":
                    endpoints[f"{suite}.{name}"] = r
    if all_units[0]["meta"][0]["replicate"] != spec.MAIN_REPLICATE:
        mode = "perturbation-diagnostic"
        verdict = dict(verdict=mode, noninferiority={}, note="Spawn perturbation only; no algorithm gates.")
    else:
        verdict = scoring.decide(endpoints, decision, gates)
    review = []
    cat = {}
    for cs, bs in zip(_per_seed(candidate, "success"), _per_seed(baseline, "success")):
        mc, _ = layout.cell_means(cs, "S1")
        mb, _ = layout.cell_means(bs, "S1")
        a, b = scoring.category_scores(layout, mc, "S1"), scoring.category_scores(layout, mb, "S1")
        for k in a:
            cat.setdefault(k, []).append(a[k] - b[k])
    for k, v in cat.items():
        if all(d < decision.review_category_sr_pp for d in v):
            review.append(f"category {k} S1 success {np.mean(v):+.2f} pp in every seed")
    tracking = {}
    for key in ERRORS:
        vals, coverage, missing = [], [], set()
        for cg, bg in zip(candidate, baseline):
            for cu, bu in zip(cg, bg):
                r = scoring.both_success_tracking(layout, cu["unit"], bu["unit"], key)
                coverage.append(r["coverage"])
                missing.update(r["missing"])
                if r["value"] is not None:
                    vals.append(r["value"])
        tracking[key] = dict(value=float(np.mean(vals)) if vals else None, evaluable=bool(vals),
                             weight_coverage=float(np.min(coverage)), missing=sorted(missing),
                             definition="common success = completed in every execution of both checkpoints")
    t = tracking["err_all_cm"]
    if not t["evaluable"]:
        review.append("S3 tracking not evaluable (no common successful episodes)")
    elif t["value"] > decision.review_tracking_cm:
        review.append(f"both-success tracking error {t['value']:+.2f} cm")
    floor = noise_floor(layout, baseline, candidate) if executions > 1 else None
    consistency = [execution_consistency(layout, u["raws"], tolerances=tolerances) for u in all_units] if executions == 2 else []
    if any(c["consistent"] is None for c in consistency):
        review.append("Dense table repeat tolerances are not calibrated")
    if any(c["consistent"] is False for c in consistency):
        review.append("an execution pair exceeds the single-execution tolerance (execution inconsistency)")
    verdict.update(
        review=review, category_success_diff={k: float(np.mean(v)) for k, v in cat.items()}, tracking_diff_cm=tracking,
        mode=mode, executions=executions, gates_applied=sorted(verdict["noninferiority"]),
        simulation_noise_sd=floor,
        within_simulation_noise=None if floor is None else {
            k: bool(abs(endpoints[k]["estimate"]) < 2 * floor[k]) for k in endpoints if floor.get(k) is not None},
        execution_consistency=consistency,
    )
    if mode == "screening":
        verdict["screening_signal"] = verdict.pop("verdict")
        verdict["verdict"] = "screening"
        verdict["note"] = ("Screening only (seed count, checkpoints, subset or executions); no formal adopt."
                           + (" Single-execution debug mode." if executions == 1 else ""))
    verdict["paired_breakdown"] = paired_breakdown(layout, baseline, candidate)
    verdict["hard_motion"] = []
    for bg, cg in zip(baseline, candidate):
        for bu, cu in zip(bg, cg):
            special = phase_report(layout, cu["unit"], bu["unit"])
            verdict["hard_motion"].append(dict(
                baseline=bu["checkpoint_sha256"], candidate=cu["checkpoint_sha256"],
                motion_phases_hs=special, fall_recovery_hs=special.get("Fall Recovery"),
                **hard_motion(layout, bu["unit"], cu["unit"]),
            ))
    return verdict, table


def hard_motion(layout, base, cand):
    """Per checkpoint pair, no gates. NR/SR use every start. Errors require all runs to succeed.
    S2 and HS are balanced across clips and cells. Only the overall row weights categories by sqrt.
    """
    both = base["all_success"] & cand["all_success"]
    categories = np.array([layout.category[c] for c in layout.clips])
    result = {}
    for suite in ("S2", "HS"):
        counts = layout.cell_means(base["success"], suite)[1]
        common = layout.cell_means(base["success"], suite, both)[1]
        metrics = {
            key: [layout.cell_means(u[key], suite, both if key in ERRORS else None)[0] for u in (base, cand)]
            for key in ("nr", "success", *ERRORS)
        }

        def describe(idx):
            # Within the category each clip has equal nominal weight. Drop empty error cells only.
            weights = scoring.clip_weights(layout, "sqrt")[idx, None] * np.array(list(spec.SUITES[suite].values()))
            valid = common[idx] > 0
            row = dict(cases=int(counts[idx].sum()), common=int(common[idx].sum()),
                       weight_coverage=float(weights[valid].sum() / weights.sum()))
            for key, pair in metrics.items():
                mask = valid if key in ERRORS else counts[idx] > 0
                if not mask.any():
                    row[key] = dict(baseline=None, candidate=None, delta=None)
                    continue
                a, b = (float(np.average(m[idx][mask], weights=weights[mask])) for m in pair)
                row[key] = dict(baseline=a, candidate=b, delta=b - a)
            return row

        result[suite] = dict(
            overall=describe(slice(None)),
            category={cat: describe(categories == cat) for cat in spec.CATEGORIES if cat in categories},
            clip={clip: describe([i]) for i, clip in enumerate(layout.clips)},
        )
    return result


def paired_breakdown(layout, baseline, candidate):
    """Mean candidate - baseline per dimension (over seeds and checkpoints), with all-execution success flips."""
    def mean(arm, metric):
        return np.mean([u["unit"][metric] for g in arm for u in g], 0)

    nr = mean(candidate, "nr") - mean(baseline, "nr")
    sc, sb = mean(candidate, "success"), mean(baseline, "success")
    out = {}
    for dim, fn in DIMENSIONS.items():
        table = {}
        for key, idx in sorted(_group_by(layout, fn).items(), key=lambda kv: str(kv[0])):
            if key is None:
                continue
            idx = np.asarray(idx)
            table[key] = dict(n=int(len(idx)), nr=float(nr[idx].mean()), success=float((sc - sb)[idx].mean()),
                              candidate_better_cases=int((sc[idx] > sb[idx]).sum()),
                              baseline_better_cases=int((sb[idx] > sc[idx]).sum()))
        out[dim] = table
    return out


def stability(layout, first, second, decision=spec.DECISION, *, tolerances=None):
    """Two independent main comparisons of the same checkpoints. first/second: (baseline unit, candidate unit).

    Unstable when a re-executed paired difference moves by more than the 'pair' tolerance, or when a sign flips
    while both estimates are larger than that tolerance (a material flip). Sign changes of differences smaller
    than the tolerance are reported as noise-level, not instability. A changed screening signal with all
    differences inside tolerance is reported as borderline.
    """
    identities = [u["checkpoint_sha256"] for u in first]
    if len(set(identities)) != 2 or identities != [u["checkpoint_sha256"] for u in second]:
        raise ValueError("stability requires the same two distinct checkpoints in baseline/candidate order")
    if any(m["replicate"] != spec.MAIN_REPLICATE for pair in (first, second) for u in pair for m in u["meta"]):
        raise ValueError("stability requires unperturbed executions")
    diffs, signals = [], []
    for base, cand in (first, second):
        e = {}
        for suite in scoring.FULL_SUITES:
            for metric, name in (("nr", "NR"), ("success", "SR")):
                e[f"{suite}.{name}"] = scoring.paired(layout, [cand["unit"][metric]], [base["unit"][metric]], suite,
                                                      "sqrt", decision.bootstrap, decision.bootstrap_seed)
        diffs.append({k: dict(estimate=v["estimate"], lo=v["lo"], hi=v["hi"]) for k, v in e.items()})
        signals.append(scoring.decide(e, decision)["verdict"])
    tol = _tolerances(layout, tolerances)
    if tol is None:
        return dict(differences=diffs, screening_signals=signals, stable=None, borderline=None,
                    tolerance=None, tolerance_status=spec.TOLERANCE_STATUS)
    double_checks = []
    for a, b in zip(first, second):
        x, y = (endpoint_values(layout, u["unit"]) for u in (a, b))
        double_checks.append({k: abs(x[k] - y[k]) <= tol["double"][k] for k in ENDPOINTS})
    tol = tol["pair"]
    moved = [k for k in ENDPOINTS if abs(diffs[1][k]["estimate"] - diffs[0][k]["estimate"]) > tol[k]]
    material = [k for k in ENDPOINTS if np.sign(diffs[0][k]["estimate"]) != np.sign(diffs[1][k]["estimate"])
                and min(abs(diffs[0][k]["estimate"]), abs(diffs[1][k]["estimate"])) > tol[k]]
    noise_level = [k for k in ENDPOINTS if np.sign(diffs[0][k]["estimate"]) != np.sign(diffs[1][k]["estimate"])
                   and k not in material]
    stable = not moved and not material
    borderline = stable and signals[0] != signals[1]
    return dict(differences=diffs, screening_signals=signals, moved_beyond_tolerance=moved,
                double_within_tolerance=double_checks, material_sign_flips=material,
                noise_level_sign_flips=noise_level, tolerance=tol, tolerance_status=spec.CALIBRATED_STATUS,
                stable=stable, borderline=borderline,
                note="Unstable: no superiority judgement." if not stable else
                "Borderline: decision changes within tolerance." if borderline else "Stable across re-execution.")


def calibrate(layout, unit_list, pairs=None, sigmas=spec.TOLERANCE_SIGMAS):
    """Repeat-tolerance calibration from K >= 3 executions per checkpoint (see the v1.2 calibration method).

    Predicted SDs from per-case within-checkpoint variance s_i^2 (unbiased over K executions):
      single = sqrt(2 sum w_i^2 s_i^2); double = sqrt(sum w_i^2 s_i^2); pair(A, B) = sqrt(sum w_i^2 (s_Ai^2 + s_Bi^2)).
    Tolerance = sigmas x max over checkpoints (pairs for 'pair'), rounded up to 0.05 pp. Empirical checks compare
    all single-execution pairs and all disjoint two-execution splits with the predictions.
    """
    per = {}
    weights = {s: scoring.case_weights(layout, s, "sqrt") for s in scoring.FULL_SUITES}
    for u in unit_list:
        outs = [scoring.outcomes(r) for r in u["raws"]]
        k = len(outs)
        if k < 3:
            raise ValueError("Calibration needs at least 3 executions per checkpoint")
        res = dict(executions=k, predicted={}, observed={})
        for key in ENDPOINTS:
            suite, name = key.split(".")
            metric = "nr" if name == "NR" else "success"
            w = weights[suite]
            x = np.array([o[metric] for o in outs])
            s2 = np.var(x, 0, ddof=1)
            vsum = float(np.sum(w**2 * s2))
            scores = x @ w
            singles = [scores[i] - scores[j] for i, j in combinations(range(k), 2)]
            doubles = []
            for a in combinations(range(k), 2):
                for b in combinations([i for i in range(k) if i not in a], 2):
                    if a < b:
                        doubles.append(scores[list(a)].mean() - scores[list(b)].mean())
            res["predicted"][key] = dict(single=np.sqrt(2 * vsum), double=np.sqrt(vsum), var_sum=vsum)
            res["observed"][key] = dict(
                scores=scores.tolist(),
                single_sd=float(np.sqrt(np.mean(np.square(singles)))),
                double_sd=float(np.sqrt(np.mean(np.square(doubles)))) if doubles else None,
                single_max_abs=float(np.max(np.abs(singles))),
            )
        per[u["checkpoint"]] = res
    names = list(per)
    pair_sd = {}
    for a, b in pairs or list(combinations(names, 2)):
        pair_sd[f"{a} | {b}"] = {k: float(np.sqrt(per[a]["predicted"][k]["var_sum"] + per[b]["predicted"][k]["var_sum"]))
                                for k in ENDPOINTS}

    def round_up(x):
        return float(np.ceil(x / 0.05 - 1e-9) * 0.05)

    proposal = {
        "single": {k: round_up(sigmas * max(per[n]["predicted"][k]["single"] for n in names)) for k in ENDPOINTS},
        "double": {k: round_up(sigmas * max(per[n]["predicted"][k]["double"] for n in names)) for k in ENDPOINTS},
        "pair": {k: round_up(sigmas * max(v[k] for v in pair_sd.values())) for k in ENDPOINTS} if pair_sd else None,
    }
    exceed = {}
    for n in names:
        for k in ENDPOINTS:
            o = per[n]["observed"][k]
            exceed[f"{n}:{k}"] = dict(single_max_abs=o["single_max_abs"], single_tolerance=proposal["single"][k],
                                      observed_over_predicted_single=o["single_sd"] / per[n]["predicted"][k]["single"]
                                      if per[n]["predicted"][k]["single"] > 0 else None)
    return dict(per_checkpoint=per, pair_sd=pair_sd, proposal=proposal, checks=exceed, sigmas=sigmas)


def _scalar(writer, tag, value, step):
    if value is not None and np.isfinite(value):
        writer.add_scalar(tag, value, step)


def write_tensorboard(runs, logdir, tag="eval_v1_3"):
    """runs: list of (iteration, summary). main/ = case-level mean over executions (the main score)."""
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(logdir))
    for iteration, s in sorted(runs, key=lambda x: x[0]):
        head = f"{tag}/main" if s["mode"] == "main" else f"{tag}/{s['mode']}"
        for suite in scoring.FULL_SUITES:
            for metric in ("nr", "success", "ar"):
                for scheme, value in s[suite][metric].items():
                    _scalar(writer, f"{head}/{suite}/{metric}_{scheme}", value, iteration)
            for metric, cats in s[suite]["category"].items():
                for cat, value in cats.items():
                    _scalar(writer, f"{head}_category/{suite}/{metric}/{cat.replace(' ', '_')}", value, iteration)
        for metric in ("nr", "success"):
            _scalar(writer, f"{head}/HS-Cross/{metric}_sqrt", s["HS-Cross"][metric], iteration)
        for cat, scores in s.get("motion_phases_hs", {}).items():
            prefix = "FallRecoveryHS" if cat == "Fall Recovery" else f"MotionPhasesHS/{cat}"
            for label, subset in {"": scores, **scores.get("subgroups", {})}.items():
                section = f"{prefix}/{label}" if label else prefix
                _scalar(writer, f"{head}/{section}/eligible_hs", subset["eligible_hs"], iteration)
                for group in ("all", "ascend_L6", "descend_L6", "ascend_L8", "descend_L8"):
                    for key, value in subset[group].items():
                        _scalar(writer, f"{head}/{section}/{group}/{key}", value, iteration)
        for key, value in s["S3"].items():
            _scalar(writer, f"{head}/S3/{key}_all_success", value["value"], iteration)
        for key, value in s["audit"].items():
            _scalar(writer, f"{head}/audit/{key}", value, iteration)
        if s["mode"] == "perturbation-diagnostic":
            continue
        for k, ep in enumerate(s["per_execution"]):
            for key, value in ep.items():
                _scalar(writer, f"{tag}/execution_{k + 1}/{key}", value, iteration)
        if "stability" in s:
            for name in ("all", "suite:S1", "suite:S2", "suite:HS"):
                d = s["stability"][name]
                label = name.replace("suite:", "")
                for key in ("one_each_pct", "both_fail_pct", "p_fail_again_pct", "failure_jaccard_pct", "nr_absdiff_mean"):
                    _scalar(writer, f"{tag}/stability/{label}/{key}", d[key], iteration)
            for key, value in s["consistency"]["diff"].items():
                _scalar(writer, f"{tag}/stability/execution_diff/{key}", value, iteration)
    writer.close()
