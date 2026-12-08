"""DDP boundaries for training objectives that call networks across a rollout."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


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


def distributed_objective(network, objective):
    if world_size() == 1:
        return objective
    device = next(network.parameters()).device
    return DistributedDataParallel(
        TrainingObjective(network, objective),
        device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    )
