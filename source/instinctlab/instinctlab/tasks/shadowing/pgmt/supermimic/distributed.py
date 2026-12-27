"""DDP boundaries for training objectives that call networks across a rollout."""

import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import nn
from torch.nn.parallel import DistributedDataParallel

# NCCL DDP requires at least 11 eager warmup iterations for full backward capture.
DDP_CAPTURE_WARMUP = 11


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


class TrainingObjective(nn.Module):
    def __init__(self, network, objective):
        super().__init__()
        self.network = network
        self.objective = objective

    def forward(self, *inputs):
        # Leave the existing compiled network calls inside the full loss forward.
        with torch._dynamo.config.patch(optimize_ddp=False):
            return self.objective(*inputs)


def distributed_objective(network, objective, *, capture_stream=None):
    if world_size() == 1:
        return objective
    device = next(network.parameters()).device
    context = nullcontext()
    if capture_stream is not None:
        current_stream = torch.cuda.current_stream(device)
        capture_stream.wait_stream(current_stream)
        context = torch.cuda.stream(capture_stream)
    with context:
        wrapped = DistributedDataParallel(
            TrainingObjective(network, objective),
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            # Captured objectives use every trainable parameter on each backward.
            find_unused_parameters=capture_stream is None,
            gradient_as_bucket_view=True,
        )
    if capture_stream is not None:
        # Periodic DDP timing synchronizes CUDA events. After a resume or phase
        # overflow the first captured critic minibatch can coincide with sample 100*k.
        # Keep the initial ten samples (covered by DDP_CAPTURE_WARMUP), then
        # defer runtime logging beyond this run. Gradient reduction is unchanged.
        wrapped._set_ddp_runtime_logging_sample_rate(2**31 - 1)
        current_stream.wait_stream(capture_stream)
    return wrapped
