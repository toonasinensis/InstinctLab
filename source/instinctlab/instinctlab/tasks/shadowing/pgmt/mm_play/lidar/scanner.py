import copy
import math
import numpy as np

import mujoco

from .mapping import RollingElevationMap
from .native import kernels


class LidarRays:
    period = 0.1
    rays_per_scan = 20000
    blind_range = 0.75
    maximum_range = 40.0
    waist_from_lidar_translation = np.array([0.02271807797593216, 0.0, 0.3989440916574808])
    waist_from_lidar_quaternion = np.array(
        [0.033324459504576145, 0.9993838849336025, 0.0019589800118928196, -0.010839434074752031]
    )

    def __init__(self, model, extra_groups=()):
        self.model = model
        self.robot_root = model.body("pelvis").id
        self.waist = model.body("waist_yaw_link").id
        self.housing = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.mount = np.empty(9)
        mujoco.mju_quat2Mat(self.mount, self.waist_from_lidar_quaternion)
        self.mount = self.mount.reshape(3, 3)
        index = np.arange(self.rays_per_scan, dtype=np.float64)
        low, high = np.sin(np.deg2rad([-7.0, 52.0]))
        z = low + (high - low) * (index + 0.5) / self.rays_per_scan
        radial = np.sqrt(1.0 - z * z)
        azimuth = index * (math.pi * (3.0 - math.sqrt(5.0)))
        self.directions = np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), z))
        self.ids = np.empty(self.rays_per_scan, np.int32)
        self.distances = np.empty(self.rays_per_scan)
        self.groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        self.groups[list(extra_groups)] = 1
        self.hfields = np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD) & (model.geom_group == 0))
        self.ray_model = copy.copy(model) if self.hfields.size else model
        if self.hfields.size:
            self.ray_model.geom_group[self.hfields] = 5

    def cast(self, data, frame):
        waist_rotation = data.xmat[self.waist].reshape(3, 3)
        origin = data.xpos[self.waist] + waist_rotation @ self.waist_from_lidar_translation
        phase = frame * (2.0 * math.pi * (math.sqrt(2.0) - 1.0))
        c, s = math.cos(phase), math.sin(phase)
        spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        beams = self.directions @ (waist_rotation @ self.mount @ spin).T
        mujoco.mj_multiRay(
            self.ray_model,
            data,
            origin,
            beams.ravel(),
            self.groups,
            True,
            self.housing,
            self.ids,
            self.distances,
            None,
            len(beams),
            self.maximum_range,
        )
        for geom in self.hfields:
            field = self.model.geom_dataid[geom]
            rows = self.model.hfield_nrow[field]
            cols = self.model.hfield_ncol[field]
            start = self.model.hfield_adr[field]
            rotation = data.geom_xmat[geom].reshape(3, 3)
            kernels().intersect_heightfield(
                self.model.hfield_data[start : start + rows * cols],
                cols,
                rows,
                self.model.hfield_size[field],
                (origin - data.geom_xpos[geom]) @ rotation,
                np.ascontiguousarray(beams @ rotation),
                len(beams),
                geom,
                self.maximum_range,
                self.ids,
                self.distances,
            )
        hit = (self.distances > self.blind_range) & (self.distances <= self.maximum_range)
        hit &= self.ids >= 0
        bodies = self.model.geom_bodyid[self.ids[hit]]
        hit[hit] = self.model.body_rootid[bodies] != self.robot_root
        points = origin + self.distances[hit, None] * beams[hit]
        return origin, points


class LidarHeightScanner:
    def __init__(self, model, xy, extra_groups=()):
        self.xy = np.asarray(xy, dtype=np.float64)
        if self.xy.shape != (187, 2):
            raise ValueError("MID-360 height sampling requires a 17 x 11 PGMT policy grid")
        self.pelvis = model.body("pelvis").id
        self.rays = LidarRays(model, extra_groups)
        self.map = RollingElevationMap()
        self.reset()

    def reset(self):
        self.map.reset()
        self.last_valid_stamp = None
        self.frame = 0
        self.stamp = None
        self.heights = np.zeros((1, len(self.xy)), np.float32)
        self.points = np.empty((0, 3))
        self.returns = np.empty((0, 3))

    def update(self, data):
        stamp = float(data.time)
        if self.stamp is not None:
            if stamp < self.stamp or stamp - self.stamp > 10:
                self.reset()
            elif stamp - self.stamp < self.rays.period - 1e-9:
                return
        origin, self.returns = self.rays.cast(data, self.frame)
        self.map.update(self.returns, origin, stamp)
        pelvis = data.xpos[self.pelvis]
        forward = data.xmat[self.pelvis].reshape(3, 3)[:2, 0]
        yaw = math.atan2(forward[1], forward[0])
        c, s = math.cos(yaw), math.sin(yaw)
        xy = self.xy @ np.array([[c, s], [-s, c]]) + pelvis[:2]
        heights = self.map.sample(xy, pelvis[2])
        if np.isfinite(heights).all():
            self.last_valid_stamp = stamp
            self.heights = heights[None]
            self.points = np.column_stack((xy, pelvis[2] + heights))
        self.stamp = stamp
        self.frame += 1

    def scan(self, data, root_pos, root_quat):
        self.update(data)
        return self.heights, self.points
