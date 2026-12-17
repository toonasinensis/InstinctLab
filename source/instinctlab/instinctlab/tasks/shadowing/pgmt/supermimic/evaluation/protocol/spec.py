"""Frozen definition of the SuperPGMT evaluation protocol. Change only by adding a new version."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

VERSION = "superpgmt-eval-v1.3"
V12 = "superpgmt-eval-v1.2"
V12_EXECUTION_HASH = "f752813a4655688884cd262cf8703953220be5a01edc2af868436f0a40e01888"
# v1.3: nested sampling and a reference-only Fall Recovery diagnostic.
# v1.2 (2026-12-17): main score = case-level mean of two independent unperturbed executions; execution
# identity (execution_id, output hashes, link/copy guards); stability diagnostics; repeat tolerances
# recalibrated for single, double and paired-difference comparisons; execution-only spec hash so that
# analysis constants (gates, tolerances) do not invalidate executions. The start table is unchanged.
# v1.1 (2026-12-17): S1 takes one random stratum per adjacent pair; HS-Cross; unperturbed main table;
# keyed observation noise and unified reference-command timers in the evaluator; S3 partial coverage;
# screening vs formal comparisons; run metadata re-verified on load.

# Episode and scoring constants of the pinned task (50 Hz control, 10 s episode).
HORIZON_STEPS = 500
CONTROL_HZ = 50
# Sum of per-step reward over a perfect 10 s episode for the pinned reward configuration (500 x 0.25).
REWARD_NORMALIZER = 125.0
# motion_end fires when the reference has <= 0.2 s left (terrain_terminations.motion_end).
MOTION_END_MARGIN_S = 0.2
# One extra control step of safety beyond the horizon.
SAFETY_STEPS = 1

FAILURE_TERMS = ("root_height", "root_tilt", "body_error")
TRUNCATION_TERMS = ("time_out", "motion_end", "tile_exit")

# Clip-name prefix -> category; first match wins.
CATEGORY_PREFIXES = (
    ("fallAndGetUp", "Fall Recovery"),
    ("sprint", "Sprint"),
    ("run", "Run"),
    ("jumps", "Jump"),
    ("fight", "Fight"),
    ("dance", "Dance"),
    ("walk", "Walk"),
)
CATEGORIES = tuple(name for _, name in CATEGORY_PREFIXES)
# Frozen clip counts of LAFAN40; weights are sqrt(n_c) / sum sqrt(n).
CLIP_COUNTS = {"Fall Recovery": 6, "Sprint": 2, "Run": 4, "Jump": 3, "Fight": 5, "Dance": 8, "Walk": 12}


def sqrt_weights(counts=CLIP_COUNTS):
    total = sum(math.sqrt(n) for n in counts.values())
    return {c: math.sqrt(n) / total for c, n in counts.items()}


CATEGORY_WEIGHTS = sqrt_weights()

# Geometry labels: the robot spawns on the centre platform, so a pyramid (stairs_up) descends outward
# and an inverted pyramid (stairs_down) ascends outward. Same for slopes.
GEOMETRY = {
    "flat": "flat",
    "stairs_up": "descend",
    "stairs_down": "ascend",
    "slope_up": "descend",
    "slope_down": "ascend",
    "rough": "rough",
}


@dataclass(frozen=True)
class Cell:
    terrain: str
    level: int

    @property
    def key(self):
        return f"{self.terrain}@L{self.level}"


def _cells(terrain, levels):
    return [Cell(terrain, level) for level in levels]


# Suite -> {cell: weight}. Weights sum to 1 within a suite.
S1_CELLS = {
    Cell("flat", 0): 0.20,
    **{c: 0.05 for c in _cells("stairs_up", (2, 4, 6, 8)) + _cells("stairs_down", (2, 4, 6, 8))},
    **{c: 0.05 for c in _cells("slope_up", (4, 8)) + _cells("slope_down", (4, 8))},
    **{c: 0.10 for c in _cells("rough", (4, 8))},
}
S2_LIST = _cells("stairs_up", (6, 8)) + _cells("stairs_down", (6, 8)) + [
    Cell("slope_up", 8),
    Cell("slope_down", 8),
    Cell("rough", 8),
]
S2_CELLS = {c: 1 / len(S2_LIST) for c in S2_LIST}
# Hard stairs: reported separately (and a gate if enabled in DecisionCfg).
HS_LIST = _cells("stairs_up", (6, 8)) + _cells("stairs_down", (6, 8))
HS_CELLS = {c: 1 / len(HS_LIST) for c in HS_LIST}
# S3 (tracking precision) reuses S1 flat + level-2 stairs on paired both-success episodes.
S3_CELLS = {Cell("flat", 0): 0.5, Cell("stairs_up", 2): 0.25, Cell("stairs_down", 2): 0.25}
SUITES = {"S1": S1_CELLS, "S2": S2_CELLS, "HS": HS_CELLS, "S3": S3_CELLS}

# Each group of eight HS strata contributes four starts to S2 and one to S1.
S1_STARTS = 16
S2_STARTS = 64
HS_STARTS = 128
FALL_LOW_M = 0.30
FALL_HIGH_M = 0.65
# Replicates: spawn XY offset magnitude in metres (direction fixed per case). 0 = nominal start.
REPLICATE_OFFSETS_M = (0.0, 0.01)
TABLE_SEED = 20261216
S1_PAIR_SEED = 20261217
# Reference root path must stay this far inside the tile edge over the horizon.
TILE_SIZE_M = 20.4
TILE_MARGIN_M = 1.0
# Isaac Lab uses platform_width as a quantization bound, not the centre plateau width.
STAIRS_PLATEAU_WIDTH_M = 1.0
STAIRS_PLATFORM_WIDTH_M = 1.3
STAIRS_STEP_WIDTH_M = 0.3
# HS-Cross: HS cases whose precomputed reference root path leaves the centre platform (crosses at least
# one riser line). Selection uses the reference only, never the policy outcome. Report-only.
HS_CROSS_MIN_STEPS = 1
# Main table: unperturbed replicate. Replicate 1 (1 cm spawn offset) is reported separately.
MAIN_REPLICATE = 0
# Main score: case-level mean of this many independent executions of the unperturbed replicate.
MAIN_EXECUTIONS = 2
# Start tables are versioned by content: v1.2 reuses the v1.1 table unchanged (LAFAN40 hash below).
TABLE_COMPATIBLE = {"superpgmt-eval-v1.1": "f6692265e9ff3e6cf14648879323a0ba1da6434ef53b7609b5a24ee370ebb488"}
# Repeat tolerances (|difference|, pp, sqrt weighting, full table) for three different questions:
#   single: one execution vs another execution of the same checkpoint;
#   double: a two-execution mean vs another two-execution mean of the same checkpoint;
#   pair:   a candidate-baseline difference (two-execution means) vs the same difference re-executed.
# Each is 3 x the largest predicted SD over the calibration checkpoints, rounded up to 0.05 pp
# (calibration method and data: eval-v12-20261217/calibration). They are not algorithm margins.
TOLERANCE_ENDPOINTS = ("S1.NR", "S2.NR", "HS.NR", "S1.SR", "S2.SR", "HS.SR")
# Calibrated 2026-12-17 (K=6 executions of Base 200k, L3b 100k, R6c 20k; RTX 4090, driver 550, 1536 envs).
# Valid for that machine configuration only; other machines need their own calibration.
TOLERANCE_STATUS = "uncalibrated"
V12_TOLERANCE_STATUS = "calibrated-single-machine"
TOLERANCE = {
    "single": {"S1.NR": 0.25, "S2.NR": 0.35, "HS.NR": 0.6, "S1.SR": 0.55, "S2.SR": 0.9, "HS.SR": 1.55},
    "double": {"S1.NR": 0.2, "S2.NR": 0.25, "HS.NR": 0.45, "S1.SR": 0.4, "S2.SR": 0.65, "HS.SR": 1.1},
    "pair": {"S1.NR": 0.25, "S2.NR": 0.35, "HS.NR": 0.6, "S1.SR": 0.5, "S2.SR": 0.85, "HS.SR": 1.45},
}
TOLERANCE_SIGMAS = 3.0
# Formal comparisons: >= 3 matched training seeds, each with the last 3 checkpoints of the same budget.
FORMAL_MIN_SEEDS = 3
FORMAL_CHECKPOINTS = 3
CHECKPOINT_SPACING = 10000


@dataclass(frozen=True)
class DecisionCfg:
    """Candidate replaces baseline only if every non-inferiority bound holds and one improvement passes."""

    # Lower 95% bound of candidate - baseline must exceed these (percentage points).
    noninferiority: dict = field(default_factory=lambda: {"S1.SR": -0.3, "S2.SR": -0.6, "S1.NR": -0.2, "HS.SR": -1.0})
    # One-sided improvement tests with Holm correction at alpha.
    improvement: tuple = ("S1.NR", "S1.SR", "S2.SR")
    alpha: float = 0.05
    # Review triggers (not automatic rejection).
    review_tracking_cm: float = 0.3
    review_category_sr_pp: float = -2.0
    bootstrap: int = 2000
    bootstrap_seed: int = 0


DECISION = DecisionCfg()


def spec_dict():
    def cells(d):
        return {c.key: w for c, w in d.items()}

    return dict(
        version=VERSION,
        horizon_steps=HORIZON_STEPS,
        control_hz=CONTROL_HZ,
        reward_normalizer=REWARD_NORMALIZER,
        motion_end_margin_s=MOTION_END_MARGIN_S,
        safety_steps=SAFETY_STEPS,
        failure_terms=FAILURE_TERMS,
        truncation_terms=TRUNCATION_TERMS,
        category_prefixes=CATEGORY_PREFIXES,
        clip_counts=CLIP_COUNTS,
        category_weights=CATEGORY_WEIGHTS,
        geometry=GEOMETRY,
        suites={k: cells(v) for k, v in SUITES.items()},
        s1_starts=S1_STARTS,
        s2_starts=S2_STARTS,
        hs_starts=HS_STARTS,
        fall_cycle_m=(FALL_HIGH_M, FALL_LOW_M, FALL_HIGH_M),
        replicate_offsets_m=REPLICATE_OFFSETS_M,
        table_seed=TABLE_SEED,
        tile_size_m=TILE_SIZE_M,
        tile_margin_m=TILE_MARGIN_M,
        s1_pair_seed=S1_PAIR_SEED,
        stairs_plateau_width_m=STAIRS_PLATEAU_WIDTH_M,
        stairs_platform_width_m=STAIRS_PLATFORM_WIDTH_M,
        stairs_step_width_m=STAIRS_STEP_WIDTH_M,
        hs_cross_min_steps=HS_CROSS_MIN_STEPS,
        main_replicate=MAIN_REPLICATE,
        main_executions=MAIN_EXECUTIONS,
        formal=dict(min_seeds=FORMAL_MIN_SEEDS, checkpoints=FORMAL_CHECKPOINTS, spacing=CHECKPOINT_SPACING),
        tolerance=None,
        tolerance_status=TOLERANCE_STATUS,
        tolerance_sigmas=TOLERANCE_SIGMAS,
        decision=asdict(DECISION),
    )


# Analysis-only constants: they decide how results are judged, not how episodes are executed.
ANALYSIS_KEYS = ("stairs_plateau_width_m", "formal", "tolerance", "tolerance_status", "tolerance_sigmas", "decision", "main_executions")


def spec_hash():
    return hashlib.sha256(json.dumps(spec_dict(), sort_keys=True).encode()).hexdigest()


def execution_spec_hash():
    """Hash of everything that determines what an execution records (cells, starts, horizon, terms, ...)."""
    core = {k: v for k, v in spec_dict().items() if k not in ANALYSIS_KEYS}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def category_of(clip_name):
    for prefix, name in CATEGORY_PREFIXES:
        if clip_name.startswith(prefix):
            return name
    raise ValueError(f"No category for clip {clip_name}")


def min_frames_after_start():
    """Reference frames needed after the start frame so motion_end cannot fire within the horizon."""
    return HORIZON_STEPS + round(MOTION_END_MARGIN_S * CONTROL_HZ) + SAFETY_STEPS + 1


def steps_crossed(extent_m, *, width=STAIRS_PLATEAU_WIDTH_M):
    """Riser lines of the pinned stairs passed by a root path of max-norm extent (from the platform centre)."""
    # Riser lines sit at half + k * tread (k = 0, 1, ...); count those strictly inside the extent.
    half = width / 2
    if extent_m <= half:
        return 0
    return int(math.ceil((extent_m - half) / STAIRS_STEP_WIDTH_M - 1e-9))
