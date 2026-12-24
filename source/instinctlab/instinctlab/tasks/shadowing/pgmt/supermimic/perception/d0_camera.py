"""One optical model for collection and C10. The caller supplies the actual or imagined G1 state."""

import math
import numpy as np
import torch
import xml.etree.ElementTree as ET
from pathlib import Path
from scipy.spatial.transform import Rotation

import warp as wp

from ...config.g1.pgmt_head_camera_cfg import head_camera_mount
from ...mdp.collision_spawn import _link_poses
from ..utils.pgmt_rewards import RobotKinematics


@wp.kernel
def _camera(
    poses: wp.array2d(dtype=wp.transform),
    torso: int,
    mount: wp.transform,
    cameras: wp.array(dtype=wp.transform),
    links: wp.array(dtype=int),
    centers: wp.array(dtype=wp.vec3),
    local: wp.array2d(dtype=wp.transform),
    relative: wp.array2d(dtype=wp.vec3),
):
    i, j = wp.tid()
    view = poses[i, torso] * mount
    if j == 0:
        cameras[i] = view
    p = poses[i, links[j]]
    local[i, j] = wp.transform_inverse(p) * view
    relative[i, j] = wp.transform_point(wp.transform_inverse(view) * p, centers[j])


@wp.kernel
def _rays(
    mesh: wp.uint64,
    meshes: wp.array(dtype=wp.uint64),
    radii2: wp.array(dtype=float),
    cameras: wp.array(dtype=wp.transform),
    local: wp.array2d(dtype=wp.transform),
    relative: wp.array2d(dtype=wp.vec3),
    out: wp.array3d(dtype=wp.int16),
    self_mask: wp.array3d(dtype=wp.bool),
    include_robot: bool,
    fx: float,
    fy: float,
):
    i, row, col = wp.tid()
    ray = wp.normalize(
        wp.vec3(
            (float(col) - 0.5 * float(out.shape[2] - 1)) / fx, (0.5 * float(out.shape[1] - 1) - float(row)) / fy, -1.0
        )
    )
    cam = cameras[i]
    direction = wp.transform_vector(cam, ray)
    near = float(0.1)
    limit = 2.5 / (-ray[2]) - near
    hit = wp.mesh_query_ray(mesh, wp.transform_get_translation(cam) + near * direction, direction, limit)
    distance = float(limit)
    found = bool(False)
    robot = bool(False)
    if hit.result:
        distance = hit.t
        found = True
    if include_robot:
        for j in range(meshes.shape[0]):
            offset = relative[i, j]
            along = wp.clamp(wp.dot(offset, ray), near, distance + near)
            diff = offset - along * ray
            if wp.dot(diff, diff) <= radii2[j]:
                frame = local[i, j]
                d = wp.transform_vector(frame, ray)
                test = wp.mesh_query_ray(meshes[j], wp.transform_get_translation(frame) + near * d, d, distance)
                if test.result:
                    distance = test.t
                    found = True
                    robot = True
    mm = int(0)
    if found:
        mm = int((near + distance) * (-ray[2]) * 1000.0 + 0.5)
    out[i, row, col] = wp.int16(mm)
    self_mask[i, row, col] = robot


def visuals(urdf):
    import trimesh

    for link in ET.parse(urdf).findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                raise ValueError(f"Unsupported G1 visual on {link.get('name')}")
            source = trimesh.load_mesh(Path(urdf).parent / mesh.get("filename"), process=False)
            xyz = source.vertices * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = visual.find("origin")
            if origin is not None:
                rot = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
                xyz = rot.apply(xyz) + np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            yield link.get("name"), xyz, source.faces.flatten()


class DepthRenderer:
    def __init__(self, urdf, joint_names, ground, device, *, legacy=False):
        # Only trace retained pixel centres. Cropping leaves the original focal lengths unchanged.
        self.shape = (48, 64) if legacy else (32, 48)
        self.fx = 32.0 if legacy else 32 / math.tan(math.radians(87 / 2))
        self.fy = 41.56921938 if legacy else 18 / math.tan(math.radians(58 / 2))
        self.ground = ground
        self.device = device = str(device)
        mount = head_camera_mount(urdf)
        self.mount = wp.transform(wp.vec3(*mount["position"]), wp.quat(*mount["rotation"]))
        shapes = list(visuals(urdf))
        fk = RobotKinematics(urdf, joint_names, [name for name, _, _ in shapes], device)
        self.torso = fk.names.index(mount["parent"])
        self.tree = [
            wp.array(fk.parents, dtype=int, device=device),
            wp.array(fk.joint_ids, dtype=int, device=device),
            wp.from_torch(fk.offset, dtype=wp.vec3),
            wp.from_torch(fk.rotation, dtype=wp.mat33),
            wp.from_torch(fk.axis, dtype=wp.vec3),
        ]
        self.links = wp.array(fk.tracked, dtype=int, device=device)
        self.meshes = []
        centers, radii2 = [], []
        for _, xyz, faces in shapes:
            self.meshes.append(
                wp.Mesh(wp.array(xyz, dtype=wp.vec3, device=device), wp.array(faces, dtype=int, device=device))
            )
            center = (xyz.max(0) + xyz.min(0)) / 2
            centers.append(center)
            radii2.append(np.square(xyz - center).sum(1).max() + 1e-6)
        self.centers = wp.array(np.stack(centers), dtype=wp.vec3, device=device)
        self.radii2 = wp.array(radii2, dtype=float, device=device)
        self.ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device=device)

    @torch.no_grad()
    def __call__(self, state, *, include_robot=True, with_mask=False):
        n, m = len(state), len(self.meshes)
        raw = torch.empty(n, *self.shape, device=state.device, dtype=torch.int16)
        mask = torch.empty_like(raw, dtype=torch.bool)
        if n:
            # Torch owns the workspaces, including in the graph's private pool.
            stream = wp.stream_from_torch(torch.cuda.current_stream(state.device))

            def storage(*shape, dtype=wp.transform):
                return wp.from_torch(
                    state.new_empty((*shape, 3 if dtype == wp.vec3 else 7), dtype=torch.float32), dtype=dtype
                )

            poses = storage(n, len(self.tree[0]))
            cameras = storage(n)
            local = storage(n, m)
            relative = storage(n, m, dtype=wp.vec3)
            roots = [
                wp.from_torch(state[:, :3], dtype=wp.vec3),
                wp.from_torch(state[:, 3:7], dtype=wp.quat),
                wp.from_torch(state[:, 13:42]),
            ]
            wp.launch(_link_poses, dim=n, inputs=[*roots, *self.tree, poses], stream=stream)
            wp.launch(
                _camera,
                dim=(n, m),
                inputs=[poses, self.torso, self.mount, cameras, self.links, self.centers, local, relative],
                stream=stream,
            )
            wp.launch(
                _rays,
                dim=raw.shape,
                inputs=[
                    self.ground.id,
                    self.ids,
                    self.radii2,
                    cameras,
                    local,
                    relative,
                    wp.from_torch(raw),
                    wp.from_torch(mask),
                    include_robot,
                    self.fx,
                    self.fy,
                ],
                stream=stream,
            )
        return (raw, mask) if with_mask else raw
