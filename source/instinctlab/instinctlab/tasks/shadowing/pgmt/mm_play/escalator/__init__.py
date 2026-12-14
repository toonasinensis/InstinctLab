import numpy as np
from copy import deepcopy
from functools import lru_cache

import mujoco

from ..spiral_staircase import StaircaseScanner
from . import hall

LABELS = ("地下层上行入口", "一层下行入口")
TREAD_GROUP = 4
TREAD_TRIM_GROUP = 5
LIDAR_GROUPS = (1, TREAD_GROUP)


def layout(level):
    if level not in range(len(LABELS)):
        raise ValueError("请选择地下层上行入口或一层下行入口")
    direction = hall.LANES[level][2]
    approach = [-14.9, -hall.COVER_END] if level == 0 else [hall.COVER_END, 14.9]
    return dict(
        kind="escalator",
        level=level,
        tile_size_m=30.0,
        plane_height_m=-2.0,
        boxes=[],
        start_xy=[-direction * hall.APPROACH_X, hall.LANES[level][1]],
        start_heading=0 if level == 0 else 180,
        spawn_height=level * hall.RISE,
        spawn_bounds=[approach, [-2.0, 2.0]],
    )


@lru_cache(maxsize=1)
def hall_geometry():
    return hall.build_hall()


def preview_heights(xy, level):
    root, _ = hall_geometry()
    xi, yi = np.moveaxis(xy, -1, 0)
    z = np.full(xi.shape, layout(level)["plane_height_m"])
    for geom in root.find("worldbody"):
        name = geom.get("name", "")
        if not name.startswith(("floor_", "pit_", "upper_pit_", "west_2f", "east_2f", "north_2f", "south_2f")):
            continue
        px, py, pz = np.fromstring(geom.get("pos"), sep=" ")
        sx, sy, sz = np.fromstring(geom.get("size"), sep=" ")
        top = pz + sz
        if level == 0 and top > hall.RISE / 2:
            continue
        inside = (abs(xi - px) <= sx) & (abs(yi - py) <= sy)
        z = np.where(inside, np.maximum(z, top), z)
    for _, y, _ in hall.LANES:
        inside = (abs(xi) <= hall.COVER_END) & (abs(yi - y) <= hall.TREAD_HALF)
        steps = hall.PITCH * (np.floor((xi + hall.TURN_X) / hall.PITCH) + 0.5) - hall.TURN_X
        tread_z = hall.track_profile(steps)[0]
        z = np.where(inside, np.maximum(z, tread_z), z)
    return z


def add_hall(root, world):
    scene, files = hall_geometry()
    for asset in scene.find("asset"):
        if asset.get("type") != "skybox":
            root.find("asset").append(deepcopy(asset))
    radians = root.find("compiler").get("angle") == "radian"
    for element in scene.find("worldbody"):
        element = deepcopy(element)
        for child in element.iter():
            if radians and "euler" in child.attrib:
                child.set("euler", hall.numbers(np.deg2rad(np.fromstring(child.get("euler"), sep=" "))))
        for geom in element.iter("geom"):
            trim = geom.attrib.pop("class", None) == "trim"
            moving = element.tag == "body"
            group = int(geom.get("group", 0))
            if moving:
                group = TREAD_TRIM_GROUP if trim else TREAD_GROUP
            elif trim:
                group = 2
            elif group == 3:
                group = 0
            geom.set("group", str(group))
            geom.set("contype", "0" if trim else "1")
            geom.set("conaffinity", "0")
            geom.set("friction", "1 .01 .001")
            geom.set("type", geom.get("type", "box"))
        world.append(element)
    return files


class Escalators:
    def __init__(self, model):
        joints = [
            model.joint(f"{lane}_{i}_{axis}").id
            for lane, _, _ in hall.LANES
            for i in range(hall.COUNT)
            for axis in ("x", "z", "pitch")
        ]
        self.q = model.jnt_qposadr[joints].reshape(len(hall.LANES), hall.COUNT, 3)
        self.v = model.jnt_dofadr[joints].reshape(self.q.shape)
        self.offset = hall.PITCH * (np.arange(hall.COUNT) + 0.5)
        self.speed = np.array([lane[2] for lane in hall.LANES])[:, None] * hall.SPEED_X

    def drive(self, data):
        pose, derivative = hall.track_pose(self.offset + self.speed * data.time)
        data.qpos[self.q] = np.stack(pose, axis=-1)
        data.qvel[self.v] = self.speed[..., None] * np.stack(derivative, axis=-1)


class EscalatorScanner(StaircaseScanner):
    def __init__(self, scanner, model):
        super().__init__(scanner, model)
        self.model = model
        self.groups = np.zeros(6, dtype=np.uint8)
        self.groups[[0, TREAD_GROUP]] = 1
        self.direction = np.array([0.0, 0.0, -1.0])

    def heights(self, data, xy):
        ray_top = float(data.xpos[self.pelvis, 2])
        xy = np.asarray(xy, dtype=np.float64)
        heights = np.empty(xy.shape[:-1])
        hit = np.empty(1, dtype=np.int32)
        point = np.array([0.0, 0.0, ray_top])
        for i, center in enumerate(xy.reshape(-1, 2)):
            point[:2] = center
            distance = mujoco.mj_ray(self.model, data, point, self.direction, self.groups, True, -1, hit)
            heights.flat[i] = ray_top - distance if distance >= 0 else ray_top - 5.0
        return heights
