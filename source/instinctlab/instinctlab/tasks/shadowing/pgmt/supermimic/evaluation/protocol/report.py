"""Loading with metadata re-verification, summaries, paired comparisons, repeatability, TensorBoard."""

import json
from pathlib import Path

import numpy as np

from . import scoring, spec, starts

# Every v1.1 run records these; a result without them is historical (summaries only, never compared).
REQUIRED = (
    "version", "spec_sha256", "table_sha256", "run_rows_sha256", "order_sha256", "batch_layout_sha256", "clips",
    "replicate", "cases", "valid_cases", "checkpoint_sha256", "iteration", "training_seed", "run_dir", "eval_seed",
    "num_envs", "config_fingerprint", "reward_config_sha256", "reward_normalizer", "initial_time_out",
    "initial_state_sha256", "noise_mode", "system",
)
# Must be identical across every run of one comparison.
MATCH = (
    "table_sha256", "run_rows_sha256", "order_sha256", "batch_layout_sha256", "clips", "replicate", "cases",
    "eval_seed", "num_envs", "config_fingerprint", "reward_config_sha256", "initial_state_sha256", "noise_mode",
)
SYSTEM_MATCH = ("gpu", "gpu_uuid", "driver", "torch", "cuda", "warp", "newton")
ERRORS = ("err_upper_cm", "err_lower_cm", "err_all_cm")


class HistoricalResult(ValueError):
    """A run without the metadata v1.1 needs: usable for historical summaries only."""


def load_run(directory, table_rows, table_meta, strict=True):
    """Load a run and re-derive its rows from the verified start table; recorded hashes are checked, never trusted.

    Returns (meta, raw, rows). With strict=False a historical run returns rows=None and meta['historical']=True.
    """
    directory = Path(directory)
    meta = json.loads((directory / "protocol.json").read_text())
    with np.load(directory / "episodes.npz") as data:
        raw = {k: data[k] for k in data.files}
    missing = [k for k in REQUIRED if k not in meta]
    if meta.get("version") != spec.VERSION or meta.get("spec_sha256") != spec.spec_hash() or missing:
        if strict:
            raise HistoricalResult(f"{directory}: version {meta.get('version')}, missing {missing}; historical only")
        meta["historical"] = True
        return meta, raw, None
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
    return meta, raw, rows


def check_comparable(metas):
    for key in MATCH:
        values = {json.dumps(m[key], sort_keys=True) for m in metas}
        if len(values) != 1:
            raise ValueError(f"Runs differ in {key}; results are not comparable")
    for key in SYSTEM_MATCH:
        values = {str(m["system"].get(key)) for m in metas}
        if len(values) != 1:
            raise ValueError(f"Runs differ in system.{key} {sorted(values)}; compare on one machine and GPU only")
    shas = [m["checkpoint_sha256"] for m in metas]
    if len(set(shas)) != len(shas):
        raise ValueError("The same checkpoint appears more than once in the inputs")


def _group_by(layout, keyfn):
    groups = {}
    for i, r in enumerate(layout.rows):
        groups.setdefault(keyfn(r), []).append(i)
    return groups


DIMENSIONS = {
    "category": lambda r: r["category"],
    "cell": lambda r: f"{r['terrain']}@L{r['level']}",
    "direction": lambda r: r["geometry"],
    "direction_level": lambda r: f"{r['geometry']}@L{r['level']}",
    "clip": lambda r: r["clip"],
    "category_hs": lambda r: r["category"] if spec.Cell(r["terrain"], r["level"]) in spec.HS_CELLS else None,
}


def breakdown(layout, raw):
    """Unweighted descriptive tables over all evaluated cases: NR, SR and tracking error of completed episodes."""
    o = scoring.outcomes(raw)
    succ = o["success"] > 0
    out = {}
    for dim, fn in DIMENSIONS.items():
        table = {}
        for key, idx in sorted(_group_by(layout, fn).items(), key=lambda kv: str(kv[0])):
            if key is None:
                continue
            idx = np.asarray(idx)
            done = idx[succ[idx]]
            table[key] = dict(
                n=int(len(idx)), nr=float(o["nr"][idx].mean()), success=float(o["success"][idx].mean()),
                failures=int((o["failed"][idx] > 0).sum()),
                **{e: (float(np.mean(raw[e][done])) if len(done) else None) for e in ERRORS},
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


def summary(layout, raw):
    o = scoring.outcomes(raw)
    out = dict(audit=dict(
        tile_exit_pct=float(o["tile_exit"].mean()),
        motion_end_pct=float(o["motion_end"].mean()),
        failed_pct=float(o["failed"].mean()),
        cases=len(layout.rows),
    ))
    for suite in scoring.FULL_SUITES:
        out[suite] = {
            metric: {scheme: scoring.summarize(layout, o[metric], suite, scheme) for scheme in scoring.SCHEMES}
            for metric in ("nr", "success", "ar")
        }
        out[suite]["category"] = {
            metric: scoring.category_scores(layout, layout.cell_means(o[metric], suite)[0], suite)
            for metric in ("nr", "success")
        }
    cross = {metric: scoring.summarize(layout, o[metric], "HS-Cross", "sqrt") for metric in ("nr", "success")}
    out["HS-Cross"] = dict(
        nr=cross["nr"]["value"], success=cross["success"]["value"], weight_coverage=cross["nr"]["coverage"],
        missing=cross["nr"]["missing"], selection=hs_cross_coverage(layout),
    )
    succ = o["success"] > 0
    out["S3"] = {}
    for key in ERRORS:
        r = scoring.summarize(layout, np.asarray(raw[key], float), "S3", "sqrt", mask=succ)
        out["S3"][key] = dict(value=r["value"], coverage=r["coverage"], missing=r["missing"],
                              evaluable=r["value"] is not None)
    out["breakdown"] = breakdown(layout, raw)
    return out


def _per_seed(arm, metric):
    return [np.mean([scoring.outcomes(r)[metric] for r in ckpts], 0) for ckpts in arm]


def formal_checks(baseline_metas, candidate_metas, budget):
    """baseline_metas/candidate_metas: list over seed groups of lists of run metas. Raises if not formal."""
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


def compare(layout, baseline, candidate, baseline_metas, candidate_metas, mode="screening", budget=None,
            gates=None, decision=spec.DECISION):
    """baseline/candidate: list over matched training seeds of lists over checkpoints of raw records."""
    if len(baseline) != len(candidate):
        raise ValueError("Baseline and candidate need the same number of seed groups")
    check_comparable([m for g in baseline_metas + candidate_metas for m in g])
    if mode == "formal":
        if gates is not None and set(gates) != set(decision.noninferiority):
            raise ValueError("Formal comparisons apply every non-inferiority gate; --gates cannot remove any")
        if budget is None:
            raise ValueError("Formal comparisons need --budget")
        formal_checks(baseline_metas, candidate_metas, budget)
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
        for cs, bs in zip(candidate, baseline):
            for rc, rb in zip(cs, bs):
                r = scoring.both_success_tracking(
                    layout, rc, rb, scoring.outcomes(rc)["success"], scoring.outcomes(rb)["success"], key
                )
                coverage.append(r["coverage"])
                missing.update(r["missing"])
                if r["value"] is not None:
                    vals.append(r["value"])
        tracking[key] = dict(value=float(np.mean(vals)) if vals else None, evaluable=bool(vals),
                             weight_coverage=float(np.min(coverage)), missing=sorted(missing))
    t = tracking["err_all_cm"]
    if not t["evaluable"]:
        review.append("S3 tracking not evaluable (no common successful episodes)")
    elif t["value"] > decision.review_tracking_cm:
        review.append(f"both-success tracking error {t['value']:+.2f} cm")
    verdict["review"] = review
    verdict["category_success_diff"] = {k: float(np.mean(v)) for k, v in cat.items()}
    verdict["tracking_diff_cm"] = tracking
    verdict["mode"] = mode
    verdict["gates_applied"] = sorted(verdict["noninferiority"])
    if mode == "screening":
        verdict["screening_signal"] = verdict.pop("verdict")
        verdict["verdict"] = "screening"
        verdict["note"] = "Screening only (seed count, checkpoints or subset); no formal adopt is possible."
    verdict["paired_breakdown"] = paired_breakdown(layout, baseline, candidate)
    return verdict, table


def paired_breakdown(layout, baseline, candidate):
    """Mean candidate - baseline per dimension (averaged over seeds and checkpoints) with success flips."""
    def mean(arm, metric):
        return np.mean([scoring.outcomes(r)[metric] for g in arm for r in g], 0)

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
                              candidate_only_success=int(((sc[idx] > 50) & (sb[idx] <= 50)).sum()),
                              baseline_only_success=int(((sb[idx] > 50) & (sc[idx] <= 50)).sum()))
        out[dim] = table
    return out


ENDPOINTS = ("S1.NR", "S2.NR", "HS.NR", "S1.SR", "S2.SR", "HS.SR")


def _endpoint_values(layout, raw):
    o = scoring.outcomes(raw)
    return {f"{s}.{n}": scoring.summarize(layout, o[m], s, "sqrt")
            for s in scoring.FULL_SUITES for m, n in (("nr", "NR"), ("success", "SR"))}


def repeatability(layout, first, second):
    """Same model, two runs (same-input repeat or the perturbed replicate): flips and endpoint differences."""
    a, b = scoring.outcomes(first), scoring.outcomes(second)
    sa, sb = a["success"] > 0, b["success"] > 0
    ea, eb = _endpoint_values(layout, first), _endpoint_values(layout, second)
    diff = {k: eb[k] - ea[k] for k in ENDPOINTS}
    fails = ~sa | ~sb
    return dict(
        success_flips=int((sa != sb).sum()), success_to_fail=int((sa & ~sb).sum()), fail_to_success=int((~sa & sb).sum()),
        failures=[int((~sa).sum()), int((~sb).sum())],
        failure_overlap_pct=float(100 * (~sa & ~sb).sum() / fails.sum()) if fails.any() else None,
        nr_abs_diff_mean=float(np.abs(b["nr"] - a["nr"]).mean()),
        first=ea, second=eb, diff=diff,
        within_tolerance={k: abs(diff[k]) <= spec.REPEAT_TOLERANCE[k] for k in ENDPOINTS},
    )


def stability(layout, base_runs, cand_runs, decision=spec.DECISION):
    """base_runs/cand_runs: [first, repeat] raws of the same models. Unstable if a repeat exceeds tolerance or
    the sign of an endpoint difference, or the screening signal, changes between repeats."""
    reps = dict(baseline=repeatability(layout, *base_runs), candidate=repeatability(layout, *cand_runs))
    diffs, signals = [], []
    for k in range(2):
        e = {}
        for suite in scoring.FULL_SUITES:
            for metric, name in (("nr", "NR"), ("success", "SR")):
                e[f"{suite}.{name}"] = scoring.paired(
                    layout, [scoring.outcomes(cand_runs[k])[metric]], [scoring.outcomes(base_runs[k])[metric]],
                    suite, "sqrt", decision.bootstrap, decision.bootstrap_seed,
                )
        diffs.append({key: dict(estimate=v["estimate"], lo=v["lo"], hi=v["hi"]) for key, v in e.items()})
        signals.append(scoring.decide(e, decision)["verdict"])
    sign_flip = [k for k in ENDPOINTS if np.sign(diffs[0][k]["estimate"]) != np.sign(diffs[1][k]["estimate"])]
    tolerance_fail = [f"{arm}:{k}" for arm, r in reps.items() for k, ok in r["within_tolerance"].items() if not ok]
    unstable = bool(sign_flip or tolerance_fail or signals[0] != signals[1])
    return dict(repeats=reps, differences=diffs, screening_signals=signals, sign_flips=sign_flip,
                tolerance_failures=tolerance_fail, stable=not unstable,
                note="Unstable: no superiority judgement." if unstable else "Stable across the same-input repeat.")


def write_tensorboard(runs, logdir, tag="eval_v1_1"):
    """runs: list of (iteration, summary). One scalar series per suite/metric/scheme and per category."""
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(logdir))
    for iteration, s in sorted(runs, key=lambda x: x[0]):
        for suite in scoring.FULL_SUITES:
            for metric in ("nr", "success", "ar"):
                for scheme, value in s[suite][metric].items():
                    writer.add_scalar(f"{tag}/{suite}/{metric}_{scheme}", value, iteration)
            for metric, cats in s[suite]["category"].items():
                for cat, value in cats.items():
                    writer.add_scalar(f"{tag}_category/{suite}/{metric}/{cat.replace(' ', '_')}", value, iteration)
        for metric in ("nr", "success"):
            if s["HS-Cross"][metric] is not None:
                writer.add_scalar(f"{tag}/HS-Cross/{metric}_sqrt", s["HS-Cross"][metric], iteration)
        for key, value in s["S3"].items():
            if value["value"] is not None:
                writer.add_scalar(f"{tag}/S3/{key}_completed", value["value"], iteration)
        for key, value in s["audit"].items():
            writer.add_scalar(f"{tag}/audit/{key}", value, iteration)
    writer.close()
