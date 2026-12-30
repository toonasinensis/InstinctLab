"""Symmetric products for the two square 2048-wide Height187 dynamics weights."""

import torch

import triton
import triton.language as tl


@triton.jit
def _lower_triangle(x, out, B: tl.constexpr, C: tl.constexpr, POLYNOMIAL: tl.constexpr, N: tl.constexpr):
    # Enumerate (0,0), (1,0), (1,1), ... . A program owns its reflected tile too.
    tile = tl.program_id(0)
    i = ((tl.sqrt((8 * tile + 1).to(tl.float32)) - 1.0) * 0.5).to(tl.int32)
    j = tile - i * (i + 1) // 2
    row = i * 64 + tl.arange(0, 64)
    col = j * 64 + tl.arange(0, 64)
    k = tl.arange(0, 32)
    acc = tl.full((64, 64), 0, tl.float32)
    for step in range(N // 32):
        a = tl.load(x + row[:, None] * N + k[None, :] + step * 32)
        b = tl.load(x + col[:, None] * N + k[None, :] + step * 32)
        acc = tl.dot(a, tl.trans(b), acc)
    if POLYNOMIAL:
        # G is symmetric, hence G @ G == G @ G.T. Match addmm's multiply
        # followed by FMA, including the intermediate FP32 rounding.
        base = tl.load(x + row[:, None] * N + col[None, :])
        acc = tl.fma(base.to(tl.float32), B, acc * C)
    block = acc.to(tl.bfloat16)
    tl.store(out + row[:, None] * N + col[None, :], block)
    if i != j:
        tl.store(out + col[:, None] * N + row[None, :], tl.trans(block))


def _product(x, b=None, c=None):
    out = torch.empty_like(x)
    tiles = len(x) // 64
    _lower_triangle[(tiles * (tiles + 1) // 2,)](x, out, b, c, b is not None, len(x), num_warps=4, num_stages=3)
    return out


def square_newton_schulz(update, coefficients, steps, eps):
    """Keep the optimizer's original norm, coefficients, step count and final GEMM."""
    if not update.is_cuda or update.shape != (2048, 2048) or not update.is_contiguous():
        from torch.optim._muon import _zeropower_via_newtonschulz

        return _zeropower_via_newtonschulz(update, coefficients, steps, eps)
    a, b, c = coefficients
    x = update.bfloat16()
    x.div_(x.norm().clamp(min=eps))
    for _ in range(steps):
        gram = _product(x)
        polynomial = _product(gram, b, c)
        x = torch.addmm(x, polynomial, x, beta=a)
    return x
