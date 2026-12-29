"""Bounded staging for PGMT named motion and contact archives."""

import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor


def frame_ranges(lengths, limit):
    """Group consecutive short clips subject to a frame and file budget.

    Never split an archive. The frame limit bounds temporary storage except
    for a single longer clip. Also bound the number of short files per chunk.
    """
    if limit <= 0:
        raise ValueError("Expected a positive staging limit")
    first = offset = 0
    while first < len(lengths):
        end = first + 1
        size = lengths[first]
        while end < min(first + 256, len(lengths)) and size + lengths[end] <= limit:
            size += lengths[end]
            end += 1
        yield slice(first, end), slice(offset, offset + size)
        offset += size
        first = end


def frame_chunks(paths, lengths, limit, read):
    """Decode a bounded chunk at a time. Worker completion order is immaterial."""
    if len(paths) != len(lengths):
        raise ValueError("Expected one length per motion")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for files, rows in frame_ranges(lengths, limit):
            clips = list(pool.map(read, paths[files]))
            for i, clip in enumerate(clips, files.start):
                if any(len(x) != lengths[i] for x in clip.values()):
                    raise ValueError(f"Frame count differs from the manifest for {paths[i]}")
            yield rows, {key: torch.from_numpy(np.concatenate([clip[key] for clip in clips])) for key in clips[0]}
            del clips


def named_frames(path, joint_names, link_names):
    """Read each compressed member once, including the source world-space pelvis."""
    with np.load(path, allow_pickle=False) as src:
        if src["fps"].item() != 50.0:
            raise ValueError(f"Expected 50 Hz motion: {path}")
        joints, bodies = src["joint_names"].tolist(), src["body_names"].tolist()
        joint_ids = [joints.index(n) for n in joint_names]
        link_ids = [bodies.index(n) for n in link_names]
        root = bodies.index("pelvis")
        fields = {key: src[key].take(joint_ids, axis=1) for key in ("joint_pos", "joint_vel")}
        for name in ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w"):
            raw = src["body_" + name]
            fields["link_" + name] = raw.take(link_ids, axis=1)
            fields["base_" + name] = raw[:, root].copy()
        return fields


def contact_frames(path, link_names):
    with np.load(path, allow_pickle=False) as src:
        names = src["body_names"].tolist()
        order = [names.index(n) for n in link_names]
        return {key: src[key].take(order, axis=1) for key in ("contact", "valid", "bottom")}
