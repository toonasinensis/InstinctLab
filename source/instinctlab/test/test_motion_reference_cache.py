"""Lazy motion references must distinguish time zero from an invalid cache entry."""

import torch
from types import SimpleNamespace
from unittest.mock import Mock

from instinctlab.motion_reference.motion_reference_manager import MotionReferenceManagerBase


def test_reference_frame_refreshes_only_reset_or_advanced_environments():
    buffer = Mock()
    manager = SimpleNamespace(
        _ALL_INDICES=torch.arange(2),
        _timestamp_torch=torch.zeros(2),
        _reference_frame_timestamp=torch.full((2,), -torch.inf),
        _motion_buffers={"motion": buffer},
        _motion_buffer_assignment={"motion": slice(0, 2)},
        _symmetric_augmentation_conditions_met=False,
        _reference_frame=Mock(),
        _data=Mock(),
        env_origins=torch.zeros(2, 3),
    )

    read = MotionReferenceManagerBase.reference_frame.fget
    read(manager)
    read(manager)
    MotionReferenceManagerBase._reset_data(manager, torch.tensor([1]))
    read(manager)
    read(manager)
    manager._timestamp_torch[0] = 0.02
    read(manager)

    updates = [call.args[0].tolist() for call in buffer.fill_motion_data.call_args_list]
    assert updates == [[0, 1], [1], [0]]
