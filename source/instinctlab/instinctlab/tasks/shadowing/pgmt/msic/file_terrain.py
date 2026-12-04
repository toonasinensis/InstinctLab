import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
from threading import Lock

import mujoco

from .scene_model import build_scene_model


def add_terrain_file_args(parser):
    parser.add_argument("--terrain-file", type=Path, action="append", default=[], metavar="OBJ")
    parser.add_argument("--terrain-dir", type=Path, action="append", default=[], metavar="DIRECTORY")


class TerrainFiles:
    def __init__(self, files=(), directories=()):
        paths = list(files)
        for directory in directories:
            if not directory.is_dir():
                raise ValueError(f"地形目录不存在：{directory}")
            found = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".obj")
            if not found:
                raise ValueError(f"地形目录没有 OBJ 文件：{directory}")
            paths.extend(found)
        paths = list(dict.fromkeys(path.resolve() for path in paths))
        for path in paths:
            if not path.is_file() or path.suffix.lower() != ".obj":
                raise ValueError(f"指定一个可读取的 OBJ 地形文件：{path}")
        self.paths = {f"obj-{index}": path for index, path in enumerate(paths, start=1)}
        self.labels = {key: path.name for key, path in self.paths.items()}
        self.initial = next(iter(self.paths)) if files else None
        self.loaded = {}
        self.lock = Lock()

    def __contains__(self, kind):
        return isinstance(kind, str) and kind in self.paths

    def get(self, kind):
        with self.lock:
            if kind not in self.loaded:
                self.loaded[kind] = FileTerrain(self.paths[kind])
            return self.loaded[kind]


def read_obj(path):
    vertices, faces = [], []
    try:
        with path.open(encoding="utf-8") as mesh:
            for line in mesh:
                fields = line.split("#", 1)[0].split()
                if not fields:
                    continue
                if fields[0] == "v":
                    vertices.append([float(value) for value in fields[1:4]])
                if fields[0] == "f":
                    polygon = [int(value.split("/", 1)[0]) for value in fields[1:]]
                    if len(polygon) < 3 or 0 in polygon:
                        raise ValueError("OBJ 面必须包含三个或更多有效顶点")
                    polygon = [index - 1 if index > 0 else index + len(vertices) for index in polygon]
                    faces.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1))
        vertices = np.asarray(vertices, dtype=float)
        faces = np.asarray(faces, dtype=np.intp)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("OBJ 顶点必须有有限的 XYZ 坐标")
        if not faces.size or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("OBJ 没有有效的三角面")
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"无法加载地形 {path.name}：{error}") from error
    return vertices[faces]


def axis_for(values):
    unique = np.unique(values)
    low, high = unique[0], unique[-1]
    if high <= low:
        raise ValueError("地形在 X 和 Y 方向都需要有面积")
    count = min(768, max(len(unique), int(np.ceil((high - low) / 0.05)) + 1))
    return np.linspace(low, high, count)


def rasterize(triangles, axes):
    x, y = axes
    heights = np.full((len(x), len(y)), -np.inf)
    for triangle in triangles:
        a, b, c = triangle
        first, second = b - a, c - a
        area = first[0] * second[1] - first[1] * second[0]
        if abs(area) < 1e-12:
            continue
        lo, hi = triangle[:, :2].min(0), triangle[:, :2].max(0)
        i = slice(x.searchsorted(lo[0] - 1e-9), x.searchsorted(hi[0] + 1e-9))
        j = slice(y.searchsorted(lo[1] - 1e-9), y.searchsorted(hi[1] + 1e-9))
        u, v = x[i, None] - a[0], y[None, j] - a[1]
        s = (u * second[1] - v * second[0]) / area
        t = (first[0] * v - first[1] * u) / area
        inside = (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1 + 1e-7)
        z = a[2] + s * first[2] + t * second[2]
        region = heights[i, j]
        np.maximum(region, np.where(inside, z, -np.inf), out=region)
    return heights


class FileTerrain:
    def __init__(self, path):
        self.path = path
        triangles = read_obj(path)
        self.axes = [axis_for(triangles[..., dim]) for dim in (0, 1)]
        self.grid = rasterize(triangles, self.axes)
        observed = np.isfinite(self.grid)
        if not observed.any():
            raise ValueError(f"OBJ 没有可用的向上投影地形：{path.name}")
        self.floor = float(self.grid[observed].min() - 0.05)
        self.top = float(self.grid.max())
        self.grid[~observed] = self.floor
        self.bounds = [[float(axis[0]), float(axis[-1])] for axis in self.axes]
        self.spacing = np.array([axis[1] - axis[0] for axis in self.axes])
        self.shape = np.array(self.grid.shape)
        self.origin = np.array([axis[0] for axis in self.axes])
        center = np.array([axis.mean() for axis in self.axes])
        if self.heights(np.zeros((1, 2)))[0] > self.floor:
            self.start_xy = (0.0, 0.0)
        else:
            coords = np.argwhere(observed)
            points = self.origin + self.spacing * coords
            self.start_xy = tuple(points[np.argmin(np.linalg.norm(points - center, axis=1))])

    def add_heightfield(self, root, world):
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        base = float(self.grid.min())
        rise = max(self.top - base, 0.01)
        half_x, half_y = self.spacing * (self.shape - 1) / 2
        center_x, center_y = self.origin + [half_x, half_y]
        elevation = (self.grid.T[::-1] - base) / rise
        ET.SubElement(
            asset,
            "hfield",
            name="file_terrain_surface",
            nrow=str(self.shape[1]),
            ncol=str(self.shape[0]),
            size=f"{half_x} {half_y} {rise} 0.1",
            elevation=" ".join(f"{value:.9g}" for value in elevation.flat),
        )
        ET.SubElement(
            world,
            "geom",
            name="file_terrain_surface",
            type="hfield",
            hfield="file_terrain_surface",
            pos=f"{center_x} {center_y} {base}",
            group="0",
            contype="1",
            conaffinity="1",
            rgba="0.36 0.48 0.53 1",
            friction="1.0 0.005 0.0001",
        )

    def build(self, kind, dt, mjcf):
        info = dict(
            kind=kind,
            level=0,
            geometry=f"OBJ · {self.path.name}",
            tile_size_m=float(max(axis[-1] - axis[0] for axis in self.axes)),
            plane_height_m=self.floor,
            boxes=[],
            file_surface=self,
        )
        return build_scene_model(info, dt, mjcf)

    def heights(self, xy):
        points = (np.asarray(xy) - self.origin) / self.spacing
        high = self.shape - 1
        inside = ((points >= -1e-7) & (points <= high + 1e-7)).all(-1)
        coords = np.clip(points[inside], 0, high)
        corners = np.minimum(np.floor(coords).astype(np.intp), high - 1)
        x, y = corners.T
        u, v = (coords - corners).T
        h00, h10 = self.grid[x, y], self.grid[x + 1, y]
        h01, h11 = self.grid[x, y + 1], self.grid[x + 1, y + 1]
        result = np.full(points.shape[:-1], self.floor)
        result[inside] = np.where(
            u >= v,
            (1 - u) * h00 + (u - v) * h10 + v * h11,
            (1 - v) * h00 + (v - u) * h01 + u * h11,
        )
        return result

    def preview(self, kind, size):
        x, y = np.meshgrid(*(np.linspace(*bounds, size) for bounds in self.bounds))
        return dict(
            terrain=kind,
            level=0,
            bounds=self.bounds,
            spawn_bounds=self.bounds,
            center=list(self.start_xy),
            heights=self.heights(np.stack((x, y), axis=-1)).tolist(),
            plane_height=self.floor,
            boxes=[],
            detail=dict(file=self.path.name),
        )

    def valid_spawn(self, xy):
        if not all(np.isfinite(value) and lo <= value <= hi for value, (lo, hi) in zip(xy, self.bounds, strict=True)):
            raise ValueError(f"复位位置超出 {self.path.name} 的 XY 范围")


class FileTerrainScanner:
    def __init__(self, surface, model, xy):
        self.surface, self.model, self.xy = surface, model, xy
        self.groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.direction = np.array([0.0, 0.0, -1.0])

    def heights(self, data, xy, ray_top=20.0):
        xy = np.asarray(xy)
        top = max(self.surface.top + 1, ray_top)
        heights = np.empty(xy.shape[:-1])
        hit_id = np.zeros(1, dtype=np.int32)
        for index, point in enumerate(xy.reshape(-1, 2)):
            start = np.array([*point, top])
            distance = mujoco.mj_ray(self.model, data, start, self.direction, self.groups, True, -1, hit_id)
            if distance < 0 or self.model.geom_bodyid[hit_id[0]] != 0:
                raise RuntimeError(f"Terrain ray missed or hit robot at {point}: {hit_id[0]}")
            heights.flat[index] = top - distance
        return heights

    def scan(self, data, root_pos, root_quat):
        from .pgmt_terrain import yaw_rotation

        xy = self.xy @ yaw_rotation(root_quat).T + root_pos[:2]
        heights = self.heights(data, xy)
        points = np.column_stack((xy, heights))
        return np.clip(heights - root_pos[2], -5, 5).astype(np.float32)[None], points
