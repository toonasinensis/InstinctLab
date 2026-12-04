"""One terrain query convention for PGMT resets, targets, contacts and metrics."""

import numpy as np
import torch

from isaaclab.utils.warp import raycast_mesh

from ..selection import TERRAIN_FAMILIES, terrain_column_names
from ..stair_lane_terrain import LANE_NAMES, stair_lane_layout, stair_lane_spawn_x, stair_lane_start_x


class TerrainSupportMiss(FloatingPointError):
    def __init__(self, ids, message):
        super().__init__(message)
        self.ids = ids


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
        self.column_names = []
        if self.env.scene.terrain.cfg.terrain_type == "generator":
            generator = self.env.scene.terrain.cfg.terrain_generator
            if not generator.curriculum or generator.num_rows != 10:
                raise ValueError("PGMT requires the curriculum terrain grid with ten difficulty rows L0--L9")
            self.column_names = terrain_column_names(generator.sub_terrains, generator.num_cols)
        self.column_families = torch.tensor(
            [TERRAIN_FAMILIES[name] for name in self.column_names], device=device, dtype=torch.long
        )
        lane_columns = [name in LANE_NAMES for name in self.column_names]
        self.has_stair_lanes = any(lane_columns)
        self.sample_fault = torch.zeros(n, dtype=torch.bool, device=device)
        self.raster_recoveries = 0
        if self.has_stair_lanes:
            self.stair_lane_columns = torch.tensor(lane_columns, dtype=torch.bool, device=device)
            self.stair_lane_spawn_x = stair_lane_spawn_x(generator.size[0] / 2)
            self.stair_lane_start_x = stair_lane_start_x(generator.size[0] / 2)
            lanes = {
                index: generator.sub_terrains[name].replace(size=generator.size)
                for index, name in enumerate(self.column_names)
                if lane_columns[index]
            }
            max_cycles = max(lane.cycles for lane in lanes.values())
            sections = np.zeros((len(self.column_names), generator.num_rows, max_cycles, 2), dtype=np.float32)
            landings = np.zeros((*sections.shape[:-1], 2, 2), dtype=np.float32)
            cycle_counts = np.ones(len(self.column_names), dtype=np.int64)
            for index, lane in lanes.items():
                cycle_counts[index] = lane.cycles
                segments = 2 * (lane.steps_per_flight + 1)
                for level in range(generator.num_rows):
                    edges, widths, _ = stair_lane_layout(lane, level, generator.seed)
                    top_start = np.arange(lane.cycles) * segments + lane.steps_per_flight - 1
                    bottom_start = np.arange(1, lane.cycles + 1) * segments - 2
                    starts = np.stack((top_start, bottom_start), axis=-1)
                    landings[index, level, : lane.cycles] = np.stack((edges[starts], edges[starts + 2]), axis=-1)
                    row = sections[index, level]
                    row[: lane.cycles] = np.column_stack((edges[segments::segments], widths / 2))
                    row[lane.cycles :] = row[lane.cycles - 1]
            self.stair_lane_sections = torch.as_tensor(sections, device=device)
            if (
                command.cfg.stair_top_standing_probability
                or command.motion.generative
                or getattr(command, "uses_landing_edges", False)
            ):
                self.stair_landing_edges = torch.as_tensor(landings, device=device)
                self.stair_cycle_counts = torch.as_tensor(cycle_counts, device=device)

    def stair_lane_parameters(self, ids=slice(None)):
        terrain = self.env.scene.terrain
        columns = terrain.terrain_types[ids]
        return (
            terrain.env_origins[ids, :2],
            self.stair_lane_sections[columns, terrain.terrain_levels[ids]],
            self.stair_lane_columns[columns],
        )

    def query(self, xy):
        """World xy of ANY shape [...,2] -> height, upward normal, validity."""
        shape = xy.shape[:-1]
        if self.env.scene.terrain.cfg.terrain_type == "plane":
            h = xy.new_zeros(shape)
            normal = xy.new_zeros(*shape, 3)
            normal[..., 2] = 1
            return h, normal, torch.ones(shape, dtype=torch.bool, device=xy.device)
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
        mesh = self._mesh
        starts = xy.new_zeros(xy.numel() // 2, 3)
        starts[:, :2] = xy.reshape(-1, 2)
        starts[:, 2] = 100.0
        directions = torch.zeros_like(starts)
        directions[:, 2] = -1
        hits, _, normals, _ = raycast_mesh(starts, directions, mesh, return_normal=True)
        valid = torch.isfinite(hits).all(-1) & torch.isfinite(normals).all(-1)
        normals = normals * torch.where(normals[:, 2:3] < 0, -1, 1)
        field = getattr(self.env, "pgmt_heightfield", None)
        if self.has_stair_lanes and field is not None and not valid.all():
            missing = (~valid & torch.isfinite(starts[:, :2]).all(-1)).nonzero().flatten()
            if len(missing):
                points = starts[missing, :2]
                eps = field.resolution
                offsets = points.new_tensor([[0, 0], [eps, 0], [-eps, 0], [0, eps], [0, -eps]])
                samples, inside = field.query(points[:, None] + offsets)
                usable = (inside & samples.isfinite()).all(-1)
                rows = missing[usable]
                heights = samples[usable]
                slope = torch.stack(
                    (
                        heights[:, 2] - heights[:, 1],
                        heights[:, 4] - heights[:, 3],
                        torch.full_like(heights[:, 0], 2 * eps),
                    ),
                    dim=-1,
                )
                normals[rows] = torch.nn.functional.normalize(slope, dim=-1)
                hits[rows, 2] = heights[:, 0]
                valid[rows] = True
                self.raster_recoveries += len(rows)
        return (
            hits[:, 2].reshape(shape),
            normals.reshape(*shape, 3),
            valid.reshape(shape),
        )

    def update(self, reset_ids=None):
        c, env = self.command, self.env
        xy = c.robot_anchor_pos_w[:, :2]
        if reset_ids is not None:
            # Root caches can still contain the preceding episode during a reset.
            xy = xy.clone()
            xy[reset_ids] = c.anchor_pos_w[reset_ids, :2]
        terrain = env.scene.terrain
        if terrain.cfg.terrain_type == "generator":
            origins = terrain.terrain_origins
            size = xy.new_tensor(terrain.cfg.terrain_generator.size)
            first = origins[0, 0, :2] - size / 2
            ij = ((xy - first) / size).floor().long()
            self.actual_tile.copy_(ij)
            inside = ((ij >= 0) & (ij < ij.new_tensor(origins.shape[:2]))).all(-1)
            self.family.copy_(self.column_families[ij[:, 1].clamp(0, origins.shape[1] - 1)])
            self.level.copy_(ij[:, 0].clamp(0, 9))
            assigned = torch.stack((terrain.terrain_levels, terrain.terrain_types), -1)
            self.outside.copy_(~inside | (ij != assigned).any(-1))
            local_xy = xy - env.scene.env_origins[:, :2]
            away = local_xy.abs().amax(-1) > c.cfg.off_platform_half_width
            if self.has_stair_lanes:
                lane = self.stair_lane_columns[terrain.terrain_types]
                away = torch.where(lane, local_xy[:, 0] >= self.stair_lane_start_x, away)
        feet = c.robot_body_pos_w[:, c.foot_ids]
        if reset_ids is not None:
            # PhysX articulation link caches may still describe the old episode
            # until the next forward pass. The placed reset pose is already known.
            feet = feet.clone()
            feet[reset_ids] = c.body_pos_w[reset_ids][:, c.foot_ids]
        height, normal, valid = self.query(feet[..., :2])
        root_h, _, root_valid = self.query(xy)
        if not (valid.all() and root_valid.all()):
            ids = (~(valid.all(-1) & root_valid)).nonzero().flatten()
            examples = ids[:3]
            raise TerrainSupportMiss(
                ids,
                f"Terrain support missing for {len(ids)} environments: ids={examples.tolist()} "
                f"tiles={self.actual_tile[examples].tolist()} root_xy={xy[examples].tolist()} "
                f"foot_xy={feet[examples, :, :2].tolist()}",
            )
        if terrain.cfg.terrain_type == "generator":
            self.off_platform_steps += away
        self.foot_height, self.foot_normal, self.foot_valid = height, normal, valid
        # Reference contact selects support; flight uses terrain under root (keeps reference flight clearance).
        labels = c.reference_contacts[:, c.foot_ids] & c.reference_contact_valid[:, c.foot_ids]
        target = torch.where(
            labels.any(-1),
            (height * labels).sum(-1) / labels.sum(-1).clamp_min(1),
            root_h,
        )
        blend = 1 - torch.exp(xy.new_tensor(-env.step_dt / c.cfg.support_filter_seconds))
        self.support_z.lerp_(target, blend)
        self.support_z[~self.initialized] = target[~self.initialized]
        self.initialized[:] = True
        if reset_ids is not None:
            self.support_z[reset_ids] = target[reset_ids]
            self.off_platform_steps[reset_ids] = 0

    def tolerance(self, error, maximum):
        from .terrain_math import tolerance_error

        return tolerance_error(
            error,
            self.level,
            self.family,
            maximum,
            (self.command.cfg.tolerance_alpha if self.command.cfg.enable_tolerance else 0.0),
        )
