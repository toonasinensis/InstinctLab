"""One terrain query convention for PGMT resets, targets, contacts and metrics."""

import math
import torch

import warp as wp

from ..selection import TERRAIN_FAMILIES, terrain_column_names


@wp.kernel(enable_backward=False)
def _vertical_rays(
    mesh: wp.uint64,
    xy: wp.array(dtype=wp.vec2),
    heights: wp.array(dtype=float),
    normals: wp.array(dtype=wp.vec3),
    valid: wp.array(dtype=bool),
):
    i = wp.tid()
    p = xy[i]
    hit = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], 100.0), wp.vec3(0.0, 0.0, -1.0), 1.0e6)
    if hit.result:
        n = hit.normal
        heights[i] = 100.0 - hit.t
        normals[i] = wp.where(n[2] < 0.0, -n, n)
        valid[i] = wp.isfinite(hit.t) and wp.isfinite(n[0]) and wp.isfinite(n[1]) and wp.isfinite(n[2])
    else:
        heights[i] = wp.inf
        normals[i] = wp.vec3(wp.inf, wp.inf, wp.inf)
        valid[i] = False


class TerrainContext:
    def __init__(self, command):
        self.command, self.env = command, command.env
        n, device = self.env.num_envs, command.device
        self.family = torch.zeros(n, dtype=torch.long, device=device)
        self.level = self.family.clone()
        self.outside = torch.zeros(n, dtype=torch.bool, device=device)
        self.support_z = torch.zeros(n, device=device)
        self.off_platform_steps = torch.zeros(n, device=device)
        self.actual_tile = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.initialized = torch.zeros(n, dtype=torch.bool, device=device)
        self.support_blend = 1 - torch.exp(
            self.support_z.new_tensor(-self.env.step_dt / command.cfg.support_filter_seconds)
        )
        self.column_names = []
        if self.env.scene.terrain.cfg.terrain_type == "generator":
            generator = self.env.scene.terrain.cfg.terrain_generator
            if not generator.curriculum or generator.num_rows != 10:
                raise ValueError("PGMT requires the curriculum terrain grid with ten difficulty rows L0--L9")
            self.column_names = terrain_column_names(generator.sub_terrains, generator.num_cols)
            self.tile_size = self.support_z.new_tensor(generator.size)
            self.grid_size = self.actual_tile.new_tensor(self.env.scene.terrain.terrain_origins.shape[:2])
        self.column_families = torch.tensor(
            [TERRAIN_FAMILIES[name] for name in self.column_names], device=device, dtype=torch.long
        )

    @property
    def mesh(self):
        if not hasattr(self, "_mesh"):
            import numpy as np

            from pxr import UsdGeom

            import isaaclab.sim as sim_utils
            from isaaclab.utils.warp import convert_to_warp_mesh

            prim = sim_utils.get_first_matching_child_prim(
                self.env.scene.terrain.cfg.prim_path, lambda p: p.GetTypeName() == "Mesh"
            )
            if prim is None:
                raise RuntimeError("PGMT requires a generated terrain mesh")
            geometry = UsdGeom.Mesh(prim)
            points = np.asarray(geometry.GetPointsAttr().Get())
            transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
            points = points @ transform[:3, :3].T + transform[:3, 3]
            indices = np.asarray(geometry.GetFaceVertexIndicesAttr().Get())
            self._mesh = convert_to_warp_mesh(points, indices, device=self.command.device)
        return self._mesh

    def query(self, xy):
        """World xy of ANY shape [...,2] -> height, upward normal, validity."""
        shape = xy.shape[:-1]
        if self.env.scene.terrain.cfg.terrain_type == "plane":
            h = xy.new_zeros(shape)
            normal = xy.new_zeros(*shape, 3)
            normal[..., 2] = 1
            return h, normal, torch.ones(shape, dtype=torch.bool, device=xy.device)
        # The generic helper builds start/direction arrays and synchronizes
        # the device. Launch the same mesh query directly on Torch's stream.
        points = xy.reshape(-1, 2).float().contiguous()
        heights = points.new_empty(len(points))
        normals = points.new_empty(len(points), 3)
        valid = points.new_empty(len(points), dtype=torch.bool)
        mesh = self.mesh
        wp.launch(
            _vertical_rays,
            dim=len(points),
            inputs=[mesh.id, wp.from_torch(points, dtype=wp.vec2)],
            outputs=[wp.from_torch(heights), wp.from_torch(normals, dtype=wp.vec3), wp.from_torch(valid)],
            device=mesh.device,
            stream=wp.stream_from_torch(torch.cuda.current_stream(xy.device)) if xy.is_cuda else None,
        )
        return heights.reshape(shape), normals.reshape(*shape, 3), valid.reshape(shape)

    def _ray_error(self, points, valid, reset_ids):
        # Only synchronize diagnostic data after a failed batch.
        terrain = self.env.scene.terrain
        generator = terrain.cfg.terrain_generator
        failed = (~valid).nonzero()
        details = []
        for env_id, probe in failed[:4].tolist():
            column = int(terrain.terrain_types[env_id])
            level = int(terrain.terrain_levels[env_id])
            point = points[env_id, probe]
            coords = point.tolist()
            distances = []
            for coord, width, count in zip(coords, generator.size, (generator.num_rows, generator.num_cols)):
                if math.isfinite(coord):
                    edge = min(count, max(0, round(coord / width + count / 2)))
                    distances.append(abs(coord - (edge - count / 2) * width))
            part = ("left_foot", "right_foot", "root")[probe]
            resetting = reset_ids is not None and bool((reset_ids == env_id).any())
            details.append(
                f"env={env_id} probe={part} xy={coords} root_xy={points[env_id, 2].tolist()} "
                f"terrain={self.column_names[column]} level={level} root_outside={bool(self.outside[env_id])} "
                f"resetting={resetting} "
                f"finite_xy={bool(torch.isfinite(points[env_id]).all())} "
                f"edge_distance_m={min(distances, default=math.nan):.9g}"
            )
        return FloatingPointError(
            f"PGMT terrain ray missed: refuse invalid height targets (invalid={len(failed)}): " + "; ".join(details)
        )

    def validate_rays(self, points, valid, reset_ids=None):
        if not valid.all():
            raise self._ray_error(points, valid, reset_ids)

    def update(self, reset_ids=None, *, defer_check=False, reset_probes=None):
        c, env = self.command, self.env
        xy = c.robot_anchor_pos_w[:, :2]
        if reset_ids is not None:
            # Root caches can still contain the preceding episode during a reset.
            xy = xy.clone()
            xy[reset_ids] = c.anchor_pos_w[reset_ids, :2] if reset_probes is None else reset_probes[0]
        terrain = env.scene.terrain
        if terrain.cfg.terrain_type == "generator":
            origins = terrain.terrain_origins
            size = self.tile_size
            first = origins[0, 0, :2] - size / 2
            ij = ((xy - first) / size).floor().long()
            self.actual_tile.copy_(ij)
            inside = ((ij >= 0) & (ij < self.grid_size)).all(-1)
            self.family.copy_(self.column_families[ij[:, 1].clamp(0, origins.shape[1] - 1)])
            self.level.copy_(ij[:, 0].clamp(0, 9))
            assigned = torch.stack((terrain.terrain_levels, terrain.terrain_types), -1)
            self.outside.copy_(~inside | (ij != assigned).any(-1))
            away = (xy - env.scene.env_origins[:, :2]).abs().amax(-1) > c.cfg.off_platform_half_width
            self.off_platform_steps += away
        feet = c.robot_body_pos_w[:, c.foot_indices]
        if reset_ids is not None:
            # PhysX articulation link caches may still describe the old episode
            # until the next forward pass. The placed reset pose is already known.
            feet = feet.clone()
            if reset_probes is None:
                feet[reset_ids] = c.body_pos_w[reset_ids][:, c.foot_indices]
            else:
                feet[reset_ids, :, :2] = reset_probes[1]
        points = torch.cat((feet[..., :2], xy[:, None]), 1)
        heights, normals, valid = self.query(points)
        deferred = defer_check and reset_ids is None
        if deferred:
            # Never propagate a ray miss (infinity) to the queued kernels.
            # The environment raises with the original points before sampling
            # or storing any transition. Resets are always checked immediately.
            heights = heights.masked_fill(~valid, 0.0)
            normals = normals.masked_fill(~valid[..., None], 0.0)
        else:
            self.validate_rays(points, valid, reset_ids)
        height, root_h = heights[:, :-1], heights[:, -1]
        self.foot_height, self.foot_normal, self.foot_valid = height, normals[:, :-1], valid[:, :-1]
        # Reference contact selects support; flight uses terrain under root (keeps reference flight clearance).
        labels = c.reference_contacts[:, c.foot_indices] & c.reference_contact_valid[:, c.foot_indices]
        target = torch.where(
            labels.any(-1),
            (height * labels).sum(-1) / labels.sum(-1).clamp_min(1),
            root_h,
        )
        self.support_z.lerp_(target, self.support_blend)
        self.support_z.copy_(torch.where(self.initialized, self.support_z, target))
        self.initialized[:] = True
        if reset_ids is not None:
            self.support_z[reset_ids] = target[reset_ids]
            self.off_platform_steps[reset_ids] = 0
        if deferred:
            return points, valid

    def tolerance(self, error, maximum):
        from .terrain_math import tolerance_error

        return tolerance_error(
            error,
            self.level,
            self.family,
            maximum,
            (self.command.cfg.tolerance_alpha if self.command.cfg.enable_tolerance else 0.0),
        )
