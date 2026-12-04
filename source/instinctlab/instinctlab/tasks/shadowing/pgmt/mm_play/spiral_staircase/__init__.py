import numpy as np
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco

from ...msic.pgmt_terrain import yaw_rotation

ASSET = Path(__file__).with_name("staircase.xml")
STOPS = ("ground_entry", "landing_1", "landing_2", "landing_3", "bridge_exit")
HEADINGS = (0, 180, 0, 180, 0)
LABELS = ("入口", "第一平台", "第二平台", "第三平台", "天桥出口")


def add_staircase(root, world):
    scene = ET.parse(ASSET)
    for asset in scene.find("asset"):
        if asset.get("type") != "skybox":
            root.find("asset").append(asset)
    for element in scene.find("worldbody"):
        if element.tag == "light":
            continue
        if element.tag == "body":
            element.tag = "frame"
        for geom in element.iter("geom"):
            if geom.get("group") == "1":
                geom.set("group", "0")
            geom.set("friction", "0.9 0.005 0.0001")
        world.append(element)


@lru_cache(maxsize=1)
def surfaces():
    model = mujoco.MjModel.from_xml_path(str(ASSET))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    stops = [data.site_xpos[model.site(name).id].copy() for name in STOPS]
    boxes = []
    for i in range(model.ngeom):
        name = model.geom(i).name or ""
        if name == "pavement" or "_tread_" in name or (name.startswith("landing_") and name.endswith("_stone")):
            center = data.geom_xpos[i]
            half = np.abs(data.geom_xmat[i].reshape(3, 3)) @ model.geom_size[i]
            boxes.append((center[:2] - half[:2], center[:2] + half[:2], center[2] + half[2]))
    return stops, boxes


def layout(level):
    stops, _ = surfaces()
    if level not in range(len(stops)):
        raise ValueError("请选择入口、回转平台或天桥出口")
    return dict(
        kind="spiral_staircase",
        level=level,
        tile_size_m=18.0,
        plane_height_m=-0.2,
        boxes=[],
        start_xy=stops[level][:2].tolist(),
        start_heading=HEADINGS[level],
    )


def spawn_heights(xy, level):
    stops, boxes = surfaces()
    ceiling = stops[min(level + 1, len(stops) - 1)][2] + 1e-5
    xy = np.asarray(xy)
    heights = np.full(xy.shape[:-1], -0.2)
    for lo, hi, top in boxes:
        if top <= ceiling:
            inside = ((xy >= lo) & (xy <= hi)).all(axis=-1)
            heights = np.where(inside, np.maximum(heights, top), heights)
    return heights


class StaircaseScanner:
    def __init__(self, scanner, model):
        self.scanner = scanner
        self.xy = scanner.xy
        self.pelvis = model.body("pelvis").id

    def heights(self, data, xy):
        return self.scanner.heights(data, xy, ray_top=float(data.xpos[self.pelvis, 2]))

    def scan(self, data, root_pos, root_quat):
        xy = self.xy @ yaw_rotation(root_quat).T + root_pos[:2]
        z = self.heights(data, xy)
        return np.clip(z - root_pos[2], -5, 5).astype(np.float32)[None], np.column_stack((xy, z))
