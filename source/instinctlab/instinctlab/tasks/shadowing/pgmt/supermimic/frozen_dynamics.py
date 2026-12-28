"""LayerNorm + SiLU for the frozen dynamics in differentiable imagination.

The neural trunk reads BF16 GEMM outputs. Reductions and non-linearities are
FP32. Only the projection following each non-terminal block reads BF16 again.
Recompute row statistics in the input VJP instead of retaining two full FP32
activations per layer per step or recomputing the large matrix products.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _norm_silu(x, gamma, beta, dy, out, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * WIDTH + col
    mask = col < WIDTH
    values = tl.load(x + offset, mask, 0.0).to(tl.float32)
    scale = tl.load(gamma + col, mask, 0.0).to(tl.float32)
    shift = tl.load(beta + col, mask, 0.0).to(tl.float32)
    mean = tl.sum(values, axis=0) / WIDTH
    centered = tl.where(mask, values - mean, 0.0)
    inv_std = tl.rsqrt(tl.sum(centered * centered, axis=0) / WIDTH + eps)
    norm = centered * inv_std
    z = norm * scale + shift
    s = tl.sigmoid(z)
    if BACKWARD:
        grad = tl.load(dy + offset, mask, 0.0).to(tl.float32)
        g = grad * s * (1.0 + z * (1.0 - s)) * scale
        result = inv_std * (g - tl.sum(g, axis=0) / WIDTH - norm * (tl.sum(g * norm, axis=0) / WIDTH))
    else:
        result = z * s
    tl.store(out + offset, result, mask)


def _apply(x, weight, bias, eps, dtype, grad=None):
    out = torch.empty_like(x, dtype=dtype, memory_format=torch.contiguous_format)
    width = x.shape[1]
    _norm_silu[(len(x),)](
        x.contiguous(),
        weight.contiguous(),
        bias.contiguous(),
        None if grad is None else grad.contiguous(),
        out,
        eps,
        width,
        triton.next_power_of_2(width),
        grad is not None,
        num_warps=4,
    )
    return out


@torch.library.custom_op("instinctlab::pgmt_frozen_norm_silu", mutates_args=(), device_types="cuda")
def frozen_norm_silu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, keep_float: bool
) -> torch.Tensor:
    if weight.requires_grad or bias.requires_grad:
        raise ValueError("The fused input VJP requires frozen dynamics")
    return _apply(x, weight, bias, eps, torch.float32 if keep_float else x.dtype)


@frozen_norm_silu.register_fake
def _fake_norm(x, weight, bias, eps, keep_float):
    return x.new_empty(x.shape, dtype=torch.float32 if keep_float else x.dtype)


@torch.library.custom_op("instinctlab::pgmt_frozen_norm_vjp", mutates_args=(), device_types="cuda")
def _norm_vjp(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, grad: torch.Tensor
) -> torch.Tensor:
    return _apply(x, weight, bias, eps, x.dtype, grad)


@_norm_vjp.register_fake
def _fake_vjp(x, weight, bias, eps, grad):
    return x.new_empty(x.shape)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3])
    ctx.eps = inputs[3]


def _backward(ctx, grad):
    return _norm_vjp(*ctx.saved_tensors, ctx.eps, grad), None, None, None, None


frozen_norm_silu.register_autograd(_backward, setup_context=_save)
