"""Frozen definition of evaluation protocol v1. Change only by adding a new version."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

VERSION = "superpgmt-eval-v1"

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

# Starts per clip per cell. S2 cells reuse the first S1_STARTS starts and add the rest.
S1_STARTS = 8
S2_STARTS = 16
# Replicates: spawn XY offset magnitude in metres (direction fixed per case). 0 = nominal start.
REPLICATE_OFFSETS_M = (0.0, 0.01)
TABLE_SEED = 20261216
# Reference root path must stay this far inside the tile edge over the horizon.
TILE_SIZE_M = 20.4
TILE_MARGIN_M = 1.0
OFF_PLATFORM_HALF_WIDTH_M = 1.1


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
        replicate_offsets_m=REPLICATE_OFFSETS_M,
        table_seed=TABLE_SEED,
        tile_size_m=TILE_SIZE_M,
        tile_margin_m=TILE_MARGIN_M,
        off_platform_half_width_m=OFF_PLATFORM_HALF_WIDTH_M,
        decision=asdict(DECISION),
    )


def spec_hash():
    return hashlib.sha256(json.dumps(spec_dict(), sort_keys=True).encode()).hexdigest()


def category_of(clip_name):
    for prefix, name in CATEGORY_PREFIXES:
        if clip_name.startswith(prefix):
            return name
    raise ValueError(f"No category for clip {clip_name}")


def min_frames_after_start():
    """Reference frames needed after the start frame so motion_end cannot fire within the horizon."""
    return HORIZON_STEPS + round(MOTION_END_MARGIN_S * CONTROL_HZ) + SAFETY_STEPS + 1
