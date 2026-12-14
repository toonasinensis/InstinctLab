import math
import numpy as np
from functools import lru_cache

from ..msic.pgmt_terrain import yaw_rotation
from . import escalator, spiral_staircase
from .stair_course import STAIR_COURSES, stair_course_layout

TERRAINS = {
    "flat": "平地",
    "stairs_up": "上楼梯",
    "stairs_down": "下楼梯",
    "spiral_staircase": "室外天桥回转楼梯",
    "escalator": "双向自动扶梯",
    **{kind: f"先上后下楼梯（上 {up} 级 · 下 {down} 级）" for kind, (up, down, _) in STAIR_COURSES.items()},
    "slope_up": "上坡",
    "slope_down": "下坡",
}
SCAN_MODES = ("real", "flat", "off", "shuffled")


class SceneCatalog:
    display_commands = ("lidar_points", "velocity_correction")
    height_sources = {"truth": "地形真值", "lidar": "雷达点云估计"}

    def __init__(self, terrain, seed, files):
        self.terrain = terrain
        self.seed = seed
        self.files = files

    def public(self):
        return dict(
            terrains={**TERRAINS, **self.files.labels},
            files=list(self.files.labels),
            fixed_levels=["flat", *STAIR_COURSES, *self.files.labels],
            stair_courses=list(STAIR_COURSES),
            levels=list(range(10)),
            staircase_stops=spiral_staircase.LABELS,
            escalator_stops=escalator.LABELS,
            height_sources=self.height_sources,
        )

    def layout(self, kind, level):
        if not isinstance(kind, str) or kind not in TERRAINS:
            raise ValueError("请选择有效地形")
        level = self.number(level, "难度", 0, 9)
        if not level.is_integer():
            raise ValueError("难度必须为整数")
        if kind == "spiral_staircase":
            return spiral_staircase.layout(int(level))
        if kind == "escalator":
            return escalator.layout(int(level))
        if kind in STAIR_COURSES:
            return stair_course_layout(kind)
        return self.terrain.terrain_layout(kind, 0 if kind == "flat" else int(level), self.seed)

    @staticmethod
    def number(value, label, lower, upper):
        if isinstance(value, bool):
            raise ValueError(f"{label}必须是数值")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{label}必须是数值") from None
        if not lower <= value <= upper:
            raise ValueError(f"{label}必须在 {lower:g} 到 {upper:g} 之间")
        return value

    def validate(self, settings):
        if not isinstance(settings, dict) or not isinstance(settings.get("paused"), bool):
            raise ValueError("请选择应用后播放或暂停")
        kind = settings.get("terrain")
        if kind in self.files:
            bounds = self.files.get(kind).bounds
            level = 0
        else:
            info = self.layout(kind, settings.get("level"))
            bound = info["tile_size_m"] / 2 - 0.1
            bounds, level = info.get("spawn_bounds", [[-bound, bound]] * 2), info["level"]
        return dict(
            terrain=kind,
            level=level,
            x=self.number(settings.get("x"), "X", *bounds[0]),
            y=self.number(settings.get("y"), "Y", *bounds[1]),
            heading_deg=self.number(settings.get("heading_deg"), "朝向", -180, 180),
            paused=settings["paused"],
        )

    @lru_cache(maxsize=12)
    def preview(self, kind, level):
        if kind in self.files:
            return self.files.get(kind).preview(kind, 101)
        info = self.layout(kind, level)
        extent = info["tile_size_m"] / 2
        axis = np.linspace(-extent, extent, 101)
        x, y = np.meshgrid(axis, axis)
        xy = np.stack((x, y), axis=-1)
        if kind == "spiral_staircase":
            heights = spiral_staircase.spawn_heights(xy, info["level"])
        elif kind == "escalator":
            heights = escalator.preview_heights(xy, info["level"])
        else:
            heights = self.terrain.layout_heights(info, xy)
        return dict(
            terrain=info["kind"],
            level=info["level"],
            bounds=[[-extent, extent]] * 2,
            spawn_bounds=info.get("spawn_bounds", [[0.1 - extent, extent - 0.1]] * 2),
            center=info.get("start_xy", [0.0, 0.0]),
            heading_deg=info.get("start_heading", 0),
            heights=heights.tolist(),
        )


def state(sim, window, step, update, mode, revision, result, timer, last_reset):
    rotation = yaw_rotation(sim.data.xquat[sim.pelvis])
    lidar_frame_age = None
    if sim.height_source == "lidar" and sim.height_scanner.last_valid_stamp is not None:
        lidar_frame_age = sim.height_scanner.stamp - sim.height_scanner.last_valid_stamp
    return dict(
        checkpoint=update,
        step=step,
        scene=dict(
            terrain=sim.terrain["kind"],
            level=sim.terrain["level"],
            x=float(sim.start_xy[0]),
            y=float(sim.start_xy[1]),
            heading_deg=(math.degrees(sim.heading) + 180) % 360 - 180,
            revision=revision,
        ),
        root_pos=sim.root_pos.tolist(),
        height=sim.scan.reshape(sim.scan_shape).T.tolist(),
        joint_rmse_rad=float(np.sqrt(np.mean(np.square(sim.data.qpos[sim.qpos] - sim.joints[0])))),
        root_heading_deg=math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])),
        paused=window.paused,
        reference_visible=window.ghost,
        scan_visible=window.scan,
        lidar_points_visible=window.lidar_points,
        lidar_points_drawn=window.drawn_returns,
        lidar_points_error=window.lidar_error,
        height_source=sim.height_source,
        velocity_correction=sim.velocity_correction,
        lidar_frame_age_s=lidar_frame_age,
        scan_mode=mode,
        reset_seconds=sim.reset_seconds,
        automatic_reset="file_surface" not in sim.terrain,
        episode_time_s=float(sim.steps * sim.model.opt.timestep * sim.decimation),
        control_status=result,
        timer_status=timer,
        last_reset=last_reset,
    )
