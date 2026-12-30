"""Shared learner utilities."""

from __future__ import annotations

import functools
import torch
import torch.nn as nn
import weakref
from collections.abc import Callable, Iterable, Sequence
from tensordict import TensorDict
from typing import Literal


def build_optimizers(
    modules: Sequence[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    device: str = "cpu",
    optimizer: Literal["muon", "adam"] = "muon",
) -> list[torch.optim.Optimizer]:
    """Muon on the Linear weights between the first and the last Linear of each
    ``nn.Sequential`` in ``modules``, fused capturable Adam on the rest, both at
    ``lr``. ``optimizer='adam'`` uses Adam for every parameter for ablations.
    Muon's ``lr`` is a float, fixed once an update is captured."""
    hidden = [
        linear.weight
        for module in modules
        for seq in module.modules()
        if isinstance(seq, nn.Sequential)
        for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
        if optimizer == "muon"
    ]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
    adam = torch.optim.Adam(rest, lr=torch.tensor(lr, device=device), betas=betas, fused=True, capturable=True)
    if not hidden:
        return [adam]
    return [adam, torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")]


def _optimize_step(
    optimizers: Sequence[torch.optim.Optimizer],
    loss: torch.Tensor,
    params: Iterable[torch.Tensor] | None = None,
    max_norm: float | None = None,
    clip_value: float = 0.0,
) -> torch.Tensor | None:
    """Run one optimizer step: zero_grad -> backward -> optional clip -> step."""
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = None
    if params is not None and max_norm is not None:
        # Don't set error_if_nonfinite=True: it forces a per-step CPU<->GPU sync.
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        if clip_value > 0:
            torch.nn.utils.clip_grad_value_(params, clip_value)
    for optimizer in optimizers:
        optimizer.step()
    return grad_norm


def graph_state(modules: Iterable[nn.Module], optimizers: Iterable[torch.optim.Optimizer]) -> list[torch.Tensor]:
    """What a captured update reads that Python can rebind: parameters, buffers,
    optimizer state and learning-rate tensors."""
    state: list[torch.Tensor] = []
    for module in modules:
        state += [*module.parameters(), *module.buffers()]
    for optimizer in optimizers:
        state += [t for s in optimizer.state.values() for t in s.values()]
        state += [group["lr"] for group in optimizer.param_groups if torch.is_tensor(group["lr"])]
    return state


def _identity(state: list[torch.Tensor]) -> list[int]:
    return [x.data_ptr() for x in state]


@functools.cache
def _capture_resources(device: torch.device):
    return torch.cuda.Stream(device), weakref.WeakSet()


def _capture_stream_and_pool(device: torch.device):
    # An allocator pool retires when its last graph disappears. Reusing a
    # cached token can fail on recapture while old output tensors are alive.
    # Keep the DDP stream stable and borrow a pool only from a live graph.
    stream, graphs = _capture_resources(device)
    return stream, next((graph.pool() for graph in graphs), None)


class CapturedUpdate:
    """Runs ``fn`` eagerly for its first ``warmup`` calls, then records it once as
    a CUDA graph and replays it on the device of ``state()``. ``fn`` must be
    capture-safe: no host syncs, fixed shapes, and every tensor it reads besides
    its inputs updated in place. Python values it reads are fixed at capture, and
    each replay overwrites the outputs it returns. All CapturedUpdates on a device
    record on one stream into one memory pool and must replay in the order they
    were recorded. A replay raises if a tensor in ``state()`` moved; a learning rate
    that changes is a device tensor, changed in place with ``group["lr"].fill_(lr)``."""

    def __init__(
        self,
        fn: Callable[[TensorDict], dict[str, torch.Tensor]],
        state: Callable[[], list[torch.Tensor]],
        warmup: int = 3,
    ):
        self.synchronize_on_replay = True
        self._fn = fn
        self._state = state
        self._warmup = warmup
        self._inputs: TensorDict | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._identity: list[int] = []
        self._outputs: dict[str, torch.Tensor] = {}
        self.private_pool = False
        self.pool_override = None

    def __call__(self, inputs: TensorDict) -> dict[str, torch.Tensor]:
        state = self._state()
        if not state[0].is_cuda:
            return self._fn(inputs)
        with torch.cuda.device(state[0].device):
            if self._inputs is None:
                self._inputs = inputs.clone()
            else:
                self._inputs.update_(inputs)
            if self._warmup > 0:
                self._warmup -= 1
                stream, _ = _capture_resources(state[0].device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    outputs = self._fn(self._inputs)
                torch.cuda.current_stream().wait_stream(stream)
                return outputs
            if self._graph is None:
                stream, pool = _capture_stream_and_pool(state[0].device)
                graph = torch.cuda.CUDAGraph()
                if self.pool_override is not None:
                    pool = self.pool_override
                with torch.cuda.graph(graph, pool=None if self.private_pool else pool, stream=stream):
                    self._outputs = self._fn(self._inputs)
                self._graph, self._identity = graph, _identity(self._state())
                # Visual updates replay independently of the ordered WM, actor and critic.
                # Never lend their private allocations to a later training graph.
                if not self.private_pool:
                    _capture_resources(state[0].device)[1].add(graph)
            elif _identity(state) != self._identity:
                raise RuntimeError("a captured tensor moved")
            self._graph.replay()
            if self.synchronize_on_replay:
                torch.cuda.current_stream().synchronize()
            return self._outputs
