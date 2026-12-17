"""Episode outcomes, weighted aggregates and paired comparison. Pure numpy; no simulator."""

import math

import numpy as np

from . import spec

SCHEMES = ("sqrt", "macro", "clip", "micro")
# Suites with full coverage by construction (a missing (clip, cell) is an error) and partial-coverage suites
# (HS-Cross selects starts by reference path; S3 needs successful episodes) that renormalise and report coverage.
FULL_SUITES = ("S1", "S2", "HS")
PARTIAL_SUITES = ("HS-Cross", "S3")


def suite_cells(suite):
    return spec.HS_CELLS if suite == "HS-Cross" else spec.SUITES[suite]


def outcomes(raw):
    """Derive per-case outcomes from raw first-episode records.

    raw: dict of equal-length arrays: steps, reward, failed, and flag_<term> for every failure and
    truncation term. Success requires the full horizon with no failure, tile exit or motion end.
    A failure on the last step counts as failure (failure flags are read before time-outs).
    """
    steps = np.asarray(raw["steps"])
    failed = np.asarray(raw["failed"], bool)
    tile = np.asarray(raw["flag_tile_exit"], bool)
    motion_end = np.asarray(raw["flag_motion_end"], bool)
    full = steps >= spec.HORIZON_STEPS
    success = full & ~failed & ~tile & ~motion_end
    reward = np.asarray(raw["reward"], float)
    return dict(
        success=100.0 * success,
        nr=100.0 * reward / spec.REWARD_NORMALIZER,
        ar=100.0 * reward / (np.maximum(steps, 1) / spec.HORIZON_STEPS * spec.REWARD_NORMALIZER),
        failed=100.0 * failed,
        tile_exit=100.0 * tile,
        motion_end=100.0 * (motion_end & ~failed),
    )


OUTCOME_KEYS = ("success", "nr", "ar", "failed", "tile_exit", "motion_end")


def merge(raws):
    """Case-level combination of independent executions of one checkpoint (the unit of all statistics).

    Outcomes (NR, SR, ...) are the per-case mean over executions, so a start evaluated twice stays one case.
    all_success marks cases completed in every execution; tracking errors are the per-case mean over
    executions and are only used where all_success holds (S3).
    """
    if not raws:
        raise ValueError("No executions to merge")
    outs = [outcomes(r) for r in raws]
    n = len(outs[0]["nr"])
    if any(len(o["nr"]) != n for o in outs):
        raise ValueError("Executions differ in case count")
    unit = {k: np.mean([o[k] for o in outs], 0) for k in OUTCOME_KEYS}
    unit["all_success"] = np.all([o["success"] > 0 for o in outs], 0)
    unit["executions"] = len(raws)
    for key in raws[0]:
        if key.startswith(("err_", "world_")) or key in ("root_cm", "root_xy_cm", "anchor_cm"):
            unit[key] = np.mean([np.asarray(r[key], float) for r in raws], 0)
    # Unbiased within-case variance across executions (simulation noise), for noise-floor estimates.
    for k in ("nr", "success"):
        unit[k + "_var"] = np.var([o[k] for o in outs], 0, ddof=1) if len(outs) > 1 else np.full(n, np.nan)
    return unit


class Layout:
    """Index cases by (clip, cell) for a suite; replicate and start are averaged inside a cell."""

    def __init__(self, rows):
        # Archived starts used the generator bound. Never mutate hash-checked source rows.
        self.rows = []
        for row in rows:
            if "max_extent_m" in row:
                steps = spec.steps_crossed(row["max_extent_m"])
                row = dict(row, steps_crossed=steps, leaves_platform=steps >= spec.HS_CROSS_MIN_STEPS)
            self.rows.append(row)
        self.clips = sorted({r["clip"] for r in rows})
        self.category = {r["clip"]: r["category"] for r in rows}
        self.clip_index = {c: i for i, c in enumerate(self.clips)}

    def members(self, suite):
        cells = suite_cells(suite)
        keys = {c.key: c for c in cells}
        out = []
        for i, r in enumerate(self.rows):
            key = spec.Cell(r["terrain"], r["level"]).key
            if key not in keys:
                continue
            # HS-only starts must not enter S2.
            if suite == "S2" and not r.get("in_s2", True):
                continue
            if suite in ("S1", "S3") and not r["in_s1"]:
                continue
            # HS-Cross: reference path leaves the stairs platform (precomputed, outcome-independent).
            if suite == "HS-Cross" and not r["leaves_platform"]:
                continue
            out.append(i)
        return np.asarray(out, dtype=int)

    def cell_means(self, values, suite, mask=None):
        """Mean of values over starts and replicates for each (clip, cell): returns M[clip, cell], N[clip, cell]."""
        cells = list(suite_cells(suite))
        cindex = {c.key: j for j, c in enumerate(cells)}
        ids = self.members(suite)
        if mask is not None:
            ids = ids[np.asarray(mask, bool)[ids]]
        total = np.zeros((len(self.clips), len(cells)))
        count = np.zeros_like(total)
        for i in ids:
            r = self.rows[i]
            a, b = self.clip_index[r["clip"]], cindex[spec.Cell(r["terrain"], r["level"]).key]
            total[a, b] += values[i]
            count[a, b] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            return total / count, count


def clip_weights(layout, scheme, counts=None):
    """Weight of each clip inside a cell; sums to 1 over clips. counts[clip] = episodes (micro only)."""
    w = np.zeros(len(layout.clips))
    per_cat = {}
    for c in layout.clips:
        per_cat.setdefault(layout.category[c], []).append(c)
    for i, c in enumerate(layout.clips):
        cat = layout.category[c]
        n = len(per_cat[cat])
        if scheme == "sqrt":
            w[i] = spec.CATEGORY_WEIGHTS[cat] / n
        elif scheme == "macro":
            w[i] = 1 / len(per_cat) / n
        elif scheme == "clip":
            w[i] = 1 / len(layout.clips)
        elif scheme == "micro":
            w[i] = counts[i]
        else:
            raise ValueError(scheme)
    return w / w.sum()


def aggregate(layout, means, counts, suite, scheme="sqrt", clip_multiplicity=None):
    """Suite score = sum_cells u_cell * sum_clips w_clip * M[clip, cell]. Missing (clip, cell) is an error.

    clip_multiplicity (bootstrap) re-weights clips by how often they were drawn, inside each category.
    """
    if np.isnan(means).any():
        raise ValueError("Some (clip, cell) has no episodes; refuse to renormalise silently")
    u = np.array(list(suite_cells(suite).values()))
    score = 0.0
    for j in range(means.shape[1]):
        if scheme == "micro":
            w = counts[:, j] * (1 if clip_multiplicity is None else clip_multiplicity)
            w = w / w.sum()
        else:
            w = clip_weights(layout, scheme)
            if clip_multiplicity is not None:
                w = _reweight(layout, w, clip_multiplicity)
        score += u[j] * float(w @ means[:, j])
    return score


def case_weights(layout, suite, scheme="sqrt"):
    """Per-case weights w with aggregate(...) == w @ values for a full suite (non-micro schemes)."""
    if suite not in FULL_SUITES or scheme == "micro":
        raise ValueError("Linear case weights exist only for full suites and non-micro schemes")
    cells = list(suite_cells(suite))
    cindex = {c.key: j for j, c in enumerate(cells)}
    u = np.array(list(suite_cells(suite).values()))
    wc = clip_weights(layout, scheme)
    ids = layout.members(suite)
    count = np.zeros((len(layout.clips), len(cells)))
    pos = []
    for i in ids:
        r = layout.rows[i]
        a, b = layout.clip_index[r["clip"]], cindex[spec.Cell(r["terrain"], r["level"]).key]
        count[a, b] += 1
        pos.append((i, a, b))
    w = np.zeros(len(layout.rows))
    for i, a, b in pos:
        w[i] = u[b] * wc[a] / count[a, b]
    return w


def aggregate_partial(layout, means, counts, suite, scheme="sqrt", clip_multiplicity=None):
    """Like aggregate, but (clip, cell) without episodes are dropped and the remaining weights renormalised.

    Returns dict(value, coverage, missing): coverage is the share of the nominal weight that had data;
    value is None (not evaluable) when nothing had data. Never fills missing entries with zero.
    """
    u = np.array(list(suite_cells(suite).values()))
    if scheme == "micro":
        weights = counts * (1 if clip_multiplicity is None else clip_multiplicity[:, None])
        nominal = float(weights.sum())
    else:
        w = clip_weights(layout, scheme)
        if clip_multiplicity is not None:
            w = _reweight(layout, w, clip_multiplicity)
        weights = w[:, None] * u[None, :]
        nominal = float(weights.sum())
    available = ~np.isnan(means)
    covered = float(weights[available].sum())
    missing = [
        f"{layout.clips[a]}|{list(suite_cells(suite))[b].key}" for a, b in zip(*np.nonzero(~available))
    ]
    if covered <= 0:
        return dict(value=None, coverage=0.0, missing=missing)
    value = float((weights * np.where(available, means, 0.0)).sum() / covered)
    return dict(value=value, coverage=covered / nominal if nominal > 0 else 0.0, missing=missing)


def _reweight(layout, w, multiplicity):
    """Keep each category's total weight; split it over clips by their bootstrap multiplicity."""
    out = np.zeros_like(w)
    cats = {}
    for i, c in enumerate(layout.clips):
        cats.setdefault(layout.category[c], []).append(i)
    for idx in cats.values():
        idx = np.asarray(idx)
        m = multiplicity[idx]
        out[idx] = w[idx].sum() * m / m.sum()
    return out


def category_scores(layout, means, suite):
    """Per category: clip-equal mean over clips, cell-weighted."""
    u = np.array(list(suite_cells(suite).values()))
    result = {}
    for cat in spec.CATEGORIES:
        idx = [i for i, c in enumerate(layout.clips) if layout.category[c] == cat]
        result[cat] = float(np.nanmean(means[idx], axis=0) @ u)
    return result


def bootstrap_multiplicities(layout, draws, seed):
    """Stratified cluster bootstrap: resample clips with replacement inside each category."""
    rng = np.random.default_rng(seed)
    cats = {}
    for i, c in enumerate(layout.clips):
        cats.setdefault(layout.category[c], []).append(i)
    out = np.zeros((draws, len(layout.clips)))
    for b in range(draws):
        for idx in cats.values():
            pick = rng.choice(idx, size=len(idx), replace=True)
            np.add.at(out[b], pick, 1)
    return out


def summarize(layout, values, suite, scheme="sqrt", mask=None):
    means, counts = layout.cell_means(values, suite, mask)
    if suite in PARTIAL_SUITES:
        return aggregate_partial(layout, means, counts, suite, scheme)
    return aggregate(layout, means, counts, suite, scheme)


def paired(layout, cand, base, suite, scheme="sqrt", draws=2000, seed=0, mask=None):
    """Candidate - baseline on identical cases. cand/base: lists (one per matched seed) of per-case arrays,
    already averaged over checkpoints. Returns estimate, 95% CI, one-sided p for improvement, per-seed diffs.
    """
    if len(cand) != len(base):
        raise ValueError("Paired comparison needs matched seeds")
    diffs = [layout.cell_means(np.asarray(c) - np.asarray(b), suite, mask) for c, b in zip(cand, base)]
    means = np.mean([d[0] for d in diffs], 0)
    counts = diffs[0][1]
    partial = suite in PARTIAL_SUITES

    def agg(m, c, mult=None):
        if partial:
            return aggregate_partial(layout, m, c, suite, scheme, mult)["value"]
        return aggregate(layout, m, c, suite, scheme, clip_multiplicity=mult)

    est = agg(means, counts)
    if est is None:
        return dict(estimate=None, lo=None, hi=None, p_improve=None, per_seed=[], evaluable=False)
    per_seed = [agg(d[0], d[1]) for d in diffs]
    mult = bootstrap_multiplicities(layout, draws, seed)
    rng = np.random.default_rng(seed + 1)
    boot = np.empty(draws)
    for b in range(draws):
        if len(diffs) >= 3:
            pick = rng.integers(0, len(diffs), len(diffs))
            m = np.mean([diffs[k][0] for k in pick], 0)
        else:
            m = means
        v = agg(m, counts, mult[b])
        boot[b] = np.nan if v is None else v
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = (1 + np.sum(boot <= 0)) / (len(boot) + 1)
    out = dict(estimate=est, lo=float(lo), hi=float(hi), p_improve=float(p), per_seed=per_seed, evaluable=True)
    if partial:
        out["coverage"] = aggregate_partial(layout, means, counts, suite, scheme)["coverage"]
    return out


def holm(pvalues, alpha):
    """Return the set of rejected hypotheses (keys) under Holm step-down."""
    order = sorted(pvalues, key=pvalues.get)
    rejected = set()
    for i, key in enumerate(order):
        if pvalues[key] <= alpha / (len(order) - i):
            rejected.add(key)
        else:
            break
    return rejected


def decide(endpoints, decision=spec.DECISION, gates=None):
    """endpoints: {"S1.SR": result-of-paired, ...}. gates: subset of decision.noninferiority keys to apply."""
    gates = decision.noninferiority if gates is None else {k: decision.noninferiority[k] for k in gates}
    checks = {}
    for key, margin in gates.items():
        r = endpoints[key]
        if r["lo"] > margin:
            state = "pass"
        elif r["hi"] < margin:
            state = "worse"
        else:
            state = "inconclusive"
        checks[key] = dict(margin=margin, lo=r["lo"], state=state)
    p = {k: endpoints[k]["p_improve"] for k in decision.improvement}
    improved = holm(p, decision.alpha)
    consistent = {k: all(d > 0 for d in endpoints[k]["per_seed"]) for k in improved}
    improved = {k for k in improved if consistent[k]}
    noninferior = all(c["state"] == "pass" for c in checks.values())
    if noninferior and improved:
        verdict = "adopt"
    elif any(c["state"] == "worse" for c in checks.values()):
        verdict = "worse"
    else:
        verdict = "insufficient"
    return dict(verdict=verdict, noninferiority=checks, improved=sorted(improved), p_improve=p)


def both_success_tracking(layout, cand_unit, base_unit, key, suite="S3", scheme="sqrt"):
    """Paired tracking error difference (candidate - baseline, cm) on common successes.

    cand_unit/base_unit: merge() results. A case is a common success when it completed in every execution
    of both checkpoints; each side's error is its mean over executions. (clip, cell) without a common success
    are dropped (never zero-filled); returns aggregate_partial's dict, value None when nothing is evaluable.
    """
    both = np.asarray(cand_unit["all_success"], bool) & np.asarray(base_unit["all_success"], bool)
    diff = np.asarray(cand_unit[key], float) - np.asarray(base_unit[key], float)
    means, counts = layout.cell_means(np.where(both, diff, 0.0), suite, both)
    return aggregate_partial(layout, means, counts, suite, scheme)
