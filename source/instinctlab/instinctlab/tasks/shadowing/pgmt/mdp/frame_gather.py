"""Gather a PGMT reference frame and its masks without per-field launches."""

import math
import torch

import triton
import triton.language as tl

FIELDS = (
    "base_pos_w",
    "link_pos_w",
    "joint_pos",
    "joint_vel",
    "base_quat_w",
    "base_lin_vel_w",
    "base_ang_vel_w",
    "link_quat_w",
    "link_lin_vel_w",
    "link_ang_vel_w",
    "link_pos_b",
    "link_quat_b",
    "link_lin_vel_b",
    "link_ang_vel_b",
)
MASKS = (
    "joint_pos_mask",
    "joint_vel_mask",
    "base_pos_plane_mask",
    "base_pos_height_mask",
    "base_orientation_mask",
    "base_heading_mask",
    "link_pos_mask",
    "link_rot_mask",
)


@triton.jit
def _fill(
    ids,
    rows,
    origin,
    sources,
    targets,
    masks,
    WIDTHS: tl.constexpr,
    MASK_WIDTHS: tl.constexpr,
    FRAMES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One warp per frame, including short last windows. Multiplication by
    # field width needs 64-bit offsets for multi-million-frame banks.
    slot = tl.program_id(0)
    sample = slot // FRAMES
    src = tl.load(rows + slot).to(tl.int64)
    dst = tl.load(ids + sample).to(tl.int64) * FRAMES + slot % FRAMES
    lane = tl.arange(0, BLOCK)
    offset = tl.load(origin + sample * 3 + lane % 3)
    for i in tl.static_range(len(WIDTHS)):
        keep = lane < WIDTHS[i]
        value = tl.load(sources[i] + src * WIDTHS[i] + lane, keep, 0.0)
        if i < 2:
            value = value + offset
        tl.store(targets[i] + dst * WIDTHS[i] + lane, value, keep)
    for i in tl.static_range(len(MASK_WIDTHS)):
        tl.store(masks[i] + dst * MASK_WIDTHS[i] + lane, 1, lane < MASK_WIDTHS[i])


class FrameGather:
    """Bind the fixed storage of either the current or the future reference buffer."""

    def __init__(self, bank, data):
        self.bank = bank
        self.data = data
        self.sources = tuple(getattr(bank, name)._concatenated_tensor for name in FIELDS)
        self.targets = tuple(getattr(data, name).torch for name in FIELDS)
        self.masks = tuple(getattr(data, name).torch for name in MASKS)
        self.frames = self.targets[0].shape[1]
        self.widths = tuple(math.prod(t.shape[2:]) for t in self.targets)
        self.mask_widths = tuple(math.prod(t.shape[2:]) for t in self.masks)
        self.block = triton.next_power_of_2(max(*self.widths, *self.mask_widths))
        for x in self.sources + self.targets + self.masks:
            if not x.is_contiguous() or x.device != self.sources[0].device:
                raise ValueError("Fused PGMT reference fields must share a CUDA device and be contiguous")
        for src, dst in zip(self.sources, self.targets, strict=True):
            if src.shape[0] != self.sources[0].shape[0] or src.shape[1:] != dst.shape[2:] or src.dtype != dst.dtype:
                raise ValueError("Inconsistent PGMT motion field layout")
        if any(dst.shape[:2] != self.targets[0].shape[:2] for dst in self.targets + self.masks):
            raise ValueError("Inconsistent PGMT reference batch or window")

    def __call__(self, ids, rows, origin):
        if (
            ids.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or rows.shape != (len(ids), self.frames)
            or rows.dtype != torch.long
            or origin.shape != (len(ids), 3)
            or not (ids.device == rows.device == origin.device == self.sources[0].device)
        ):
            raise ValueError("Invalid PGMT motion indices or origins")
        if not len(ids):
            return
        # Check both addresses on the caller stream before launching.
        source_ok = ((rows >= 0) & (rows < len(self.sources[0]))).all()
        target_ok = ((ids >= 0) & (ids < len(self.targets[0]))).all()
        torch._assert_async(source_ok & target_ok, "Invalid PGMT motion index")
        _fill[(rows.numel(),)](
            ids.contiguous(),
            rows.contiguous(),
            origin.contiguous(),
            self.sources,
            self.targets,
            self.masks,
            self.widths,
            self.mask_widths,
            self.frames,
            self.block,
            num_warps=1,
        )
