"""Height187 targets and camera extrinsics for offline visibility diagnostics."""

import torch

import warp as wp

from ...mdp.collision_spawn import _link_poses
from ...tensor_math import yaw_angle


@wp.kernel
def _mount(poses: wp.array2d(dtype=wp.transform), torso: int, mount: wp.transform, out: wp.array(dtype=wp.transform)):
    i = wp.tid()
    out[i] = poses[i, torso] * mount


def geometry(field, renderer, state, feet):
    n = len(state)
    poses = state.new_empty(n, len(renderer.tree[0]), 7)
    camera = state.new_empty(n, 7)
    stream = wp.stream_from_torch(torch.cuda.current_stream(state.device))
    transforms = wp.from_torch(poses, dtype=wp.transform)
    roots = [
        wp.from_torch(state[:, :3], dtype=wp.vec3),
        wp.from_torch(state[:, 3:7], dtype=wp.quat),
        wp.from_torch(state[:, 13:42]),
    ]
    wp.launch(_link_poses, dim=n, inputs=[*roots, *renderer.tree, transforms], stream=stream)
    wp.launch(
        _mount,
        dim=n,
        inputs=[transforms, renderer.torso, renderer.mount, wp.from_torch(camera, dtype=wp.transform)],
        stream=stream,
    )
    yaw = yaw_angle(state[:, 3:7])
    x, y = field.local_xy.unbind(-1)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    xy = torch.stack((c * x - s * y, s * x + c * y), -1) + state[:, None, :2]
    heights, valid = field.local(state[:, :3], yaw)
    xyz = torch.cat((xy, (heights + state[:, 2:3]).unsqueeze(-1)), -1)
    near = (xy[:, :, None] - feet[:, None]).square().sum(-1).amin(-1) <= 0.2**2
    assert heights.shape[1] == 187
    return dict(camera=camera, xyz=xyz, height=(-heights - 0.5).clamp(-1, 1).half(), valid=valid, near=near)
