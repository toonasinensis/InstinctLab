"""Vertical clearance for the commanded reset pose on the simulation terrain mesh."""

import torch
from pathlib import Path

import warp as wp

from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_rewards import RobotKinematics

from .contact_labels import collision_vertices


@wp.kernel
def _link_poses(
    root_p: wp.array(dtype=wp.vec3),
    root_q: wp.array(dtype=wp.quat),
    angles: wp.array2d(dtype=float),
    parent: wp.array(dtype=int),
    joint: wp.array(dtype=int),
    offset: wp.array(dtype=wp.vec3),
    rotation: wp.array(dtype=wp.mat33),
    axis: wp.array(dtype=wp.vec3),
    poses: wp.array2d(dtype=wp.transform),
):
    i = wp.tid()
    poses[i, 0] = wp.transform(root_p[i], root_q[i])
    for k in range(1, parent.shape[0]):
        q = wp.quat_from_matrix(rotation[k])
        if joint[k] >= 0:
            q = q * wp.quat_from_axis_angle(axis[k], angles[i, joint[k]])
        poses[i, k] = poses[i, parent[k]] * wp.transform(offset[k], q)


@wp.kernel
def _clearance(
    mesh: wp.uint64,
    poses: wp.array2d(dtype=wp.transform),
    points: wp.array(dtype=wp.vec3),
    links: wp.array(dtype=int),
    lift: wp.array(dtype=float),
):
    i, j = wp.tid()
    p = wp.transform_point(poses[i, links[j]], points[j])
    hit = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], 100.0), wp.vec3(0.0, 0.0, -1.0), 1.0e6)
    if hit.result and wp.isfinite(hit.t) and wp.isfinite(p[2]):
        wp.atomic_max(lift, i, 100.0 - hit.t - p[2])
    else:
        wp.atomic_max(lift, i, wp.inf)


class CollisionSpawn:
    """Cache G1 geometry once. Compute FK only for resetting environments, including both shoulder yaw links."""

    def __init__(self, urdf, joint_names, device):
        vertices = collision_vertices(Path(urdf), cylinders_as_capsules=True)
        fk = RobotKinematics(urdf, joint_names, list(vertices), device)
        self.tree = [
            wp.array(fk.parents, dtype=int, device=device),
            wp.array(fk.joint_ids, dtype=int, device=device),
            wp.from_torch(fk.offset, dtype=wp.vec3),
            wp.from_torch(fk.rotation, dtype=wp.mat33),
            wp.from_torch(fk.axis, dtype=wp.vec3),
        ]
        points = [torch.as_tensor(v, device=device) for v in vertices.values()]
        self.points = wp.from_torch(torch.cat(points), dtype=wp.vec3)
        self.links = wp.array([k for k, v in zip(fk.tracked, points) for _ in range(len(v))], dtype=int, device=device)

    def lift(self, mesh, position, quaternion, angles):
        # A reset precedes the simulator state refresh. Never use cached robot body poses here.
        n = len(position)
        height = position.new_zeros(n)
        poses = wp.empty((n, len(self.tree[0])), dtype=wp.transform, device=self.points.device)
        roots = [
            wp.from_torch(position, dtype=wp.vec3),
            wp.from_torch(quaternion, dtype=wp.quat),
            wp.from_torch(angles),
        ]
        wp.launch(_link_poses, dim=n, inputs=[*roots, *self.tree, poses], device=self.points.device)
        wp.launch(
            _clearance,
            dim=(n, len(self.points)),
            inputs=[mesh.id, poses, self.points, self.links, wp.from_torch(height)],
            device=self.points.device,
        )
        return height + 0.03
