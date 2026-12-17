"""Reference-only phase diagnostics. A label selects the entire 10 s case, never its outcome."""

import hashlib
from pathlib import Path

import numpy as np

from . import spec, starts

VERSION = "reference-phases-v1"
LABELS = {
    "Fall Recovery": ("cycle",),
    "Sprint": ("sustained",),
    "Run": ("fast", "turn"),
    "Jump": ("flight",),
    "Fight": ("spin", "kick", "single_support"),
    "Dance": ("dynamic",),
}


def _sustained(mask, frames):
    """At least one uninterrupted run of True values."""
    return bool(np.any(np.convolve(mask.astype(int), np.ones(frames, int), "valid") == frames))


def _jump(ground, bottom):
    # Bracket a short airborne interval by firm foot contact. Require actual clearance
    # as well as loss of support: fast sliding feet may have no contact labels.
    supported = np.flatnonzero(ground.any(axis=1))
    for a, b in zip(supported, supported[1:]):
        if 8 <= b - a - 1 <= 40 and np.all(bottom[a+1:b] > 0.03, axis=1).sum() >= 4:
            return True
    return False


def classify(category, signals):
    """All durations below assume the checked 50 Hz reference. Angles use world axes."""
    if category == "Fall Recovery":
        return {"cycle": starts.fall_cycle(signals["height"])}
    if category in ("Sprint", "Run"):
        velocity = signals["velocity"]
        speed = np.linalg.norm(velocity, axis=1)
        if category == "Sprint":
            return {"sustained": _sustained(speed >= 3.0, 50)}
        # Compare travel directions half a second apart at nontrivial speeds.
        dot = (velocity[25:] * velocity[:-25]).sum(axis=1)
        turn = (np.minimum(speed[25:], speed[:-25]) >= 1.2) & (dot <= 0.5 * speed[25:] * speed[:-25])
        return {"fast": _sustained(speed >= 2.5, 25), "turn": _sustained(turn, 5)}
    if category == "Dance":
        return {"dynamic": np.convolve(signals["joint_rms"], np.ones(15) / 15, "valid").max() >= 3.0}
    if category == "Jump":
        return {"flight": _jump(signals["ground"], signals["bottom"])}
    if category == "Fight":
        # A kick proxy must involve the same swinging foot for the entire interval.
        swing = signals["ground"][:, ::-1] & signals["free"]
        kick = swing & (signals["foot_height"] >= 0.30) & (signals["foot_speed"] >= 2.5)
        return {
            "spin": _sustained(signals["yaw_rate"] >= 4.0, 8),
            "kick": any(_sustained(side, 4) for side in kick.T),
            "single_support": any(_sustained(side, 20) for side in swing.T),
        }
    raise ValueError(category)


def _signals(data, path, category):
    names = data["body_names"].tolist()
    pelvis = names.index("pelvis")
    if float(data["fps"].item()) != spec.CONTROL_HZ:
        raise ValueError(f"{path}: expected {spec.CONTROL_HZ} Hz")
    if category == "Fall Recovery":
        return {"height": data["body_pos_w"][:, pelvis, 2]}
    if category in ("Sprint", "Run"):
        return {"velocity": data["body_lin_vel_w"][:, pelvis, :2]}
    if category == "Dance":
        return {"joint_rms": np.sqrt(np.mean(data["joint_vel"] ** 2, axis=1))}
    feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
    with np.load(path, allow_pickle=False) as labels:
        if float(labels["fps"].item()) != spec.CONTROL_HZ:
            raise ValueError(f"{path}: contact rate mismatch")
        indices = [labels["body_names"].tolist().index(f) for f in feet]
        valid = labels["valid"][:, indices]
        contact = labels["contact"][:, indices]
        ground = valid & contact
        if category == "Jump":
            return {"ground": ground, "bottom": labels["bottom"][:, indices]}
    indices = [names.index(f) for f in feet]
    return dict(ground=ground, free=valid & ~contact,
                foot_height=data["body_pos_w"][:, indices, 2],
                foot_speed=np.linalg.norm(data["body_lin_vel_w"][:, indices], axis=-1),
                yaw_rate=np.abs(data["body_ang_vel_w"][:, names.index("torso_link"), 2]))


def build(rows, meta, data_dir):
    """Classify each unique start once. Reuse across terrain, perturbation and checkpoint."""
    selected = {}
    for row in rows:
        if row["category"] in LABELS:
            selected.setdefault(row["clip"], set()).add(row["frame"])
    directory = Path(data_dir)
    result = dict(version=VERSION, table_sha256=meta["table_sha256"], clips={}, contacts_sha256={})
    for clip, frames in selected.items():
        category = spec.category_of(clip)
        name = clip + ".named.npz"
        motion = directory / "named" / name
        contact = directory / "contacts" / (name + ".contacts.npz")
        if hashlib.sha256(motion.read_bytes()).hexdigest() != meta["clip_output_sha256"][name]:
            raise ValueError(f"{clip}: reference differs from the start table")
        if category in ("Jump", "Fight"):
            result["contacts_sha256"][name] = hashlib.sha256(contact.read_bytes()).hexdigest()
        with np.load(motion, allow_pickle=False) as data:
            signals = _signals(data, contact, category)
            length = len(data["body_pos_w"])
        if any(len(x) != length for x in signals.values()):
            raise ValueError(f"{clip}: contact and motion frame counts differ")
        tags = result["clips"][clip] = {}
        for frame in sorted(frames):
            end = frame + spec.HORIZON_STEPS + 1
            if end > length:
                raise ValueError(f"{clip}: incomplete reference window")
            flags = classify(category, {k: v[frame:end] for k, v in signals.items()})
            tags[str(frame)] = [k for k, active in flags.items() if active]
    return result


def attach(rows, meta, index):
    if index["version"] != VERSION or index["table_sha256"] != meta["table_sha256"]:
        raise ValueError("Motion phase index belongs to different rules or start table")
    for row in rows:
        cat = row["category"]
        tags = index["clips"][row["clip"]][str(row["frame"])] if cat in LABELS else []
        if not set(tags) <= set(LABELS.get(cat, ())):
            raise ValueError(f"Invalid phase labels for {cat}")
        if "fall_cycle" in row and row["fall_cycle"] != ("cycle" in tags):
            raise ValueError("Fall Recovery phase differs from start table")
        row["motion_phases"] = tuple(tags)
