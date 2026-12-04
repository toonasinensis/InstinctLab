import numpy as np

from . import pgmt_terrain
from .file_terrain import FileTerrainScanner
from .mujoco_robot import G1_MJCF
from .pgmt_runtime import PGMTMuJoCo
from .pgmt_scene import SceneCatalog


class FileMotionPlayback(PGMTMuJoCo):
    def __init__(self, model, cfg, motion, contacts, info, *placement, **options):
        self.file_info = info
        super().__init__(model, cfg, motion, contacts, {**info, "kind": "flat"}, *placement, **options)

    def reset(self):
        if not isinstance(self.scanner, FileTerrainScanner):
            self.terrain_info = self.file_info
            self.scanner = FileTerrainScanner(self.file_info["file_surface"], self.model, self.scanner.xy)
        super().reset()

    def observations(self):
        obs = super().observations()
        width = len(self.qpos_ids) * len(self.future_offsets)
        held = self.frame + self.future_offsets >= self.motion.num_frames - 1
        reference = obs["rbt_cmd_mf"][0]
        reference[width : 2 * width].reshape(len(held), -1)[held] = 0
        reference[-3 * len(held) :].reshape(len(held), 3)[held] = 0
        return obs


class FileMotionCatalog(SceneCatalog):
    def __init__(self, motion_dir, contacts, seed, files):
        super().__init__(motion_dir, contacts, seed)
        self.files = files

    def public(self):
        catalog = super().public()
        catalog["terrains"].extend(
            dict(value=key, label=label, fixed_level=0, file=True) for key, label in self.files.labels.items()
        )
        return catalog

    def validate(self, settings):
        if not isinstance(settings, dict) or settings.get("terrain") not in self.files:
            return super().validate(settings)
        surface = self.files.get(settings["terrain"])
        normalized = super().validate({**settings, "terrain": "flat", "x": 0, "y": 0})
        return {
            **normalized,
            "terrain": settings["terrain"],
            "level": 0,
            "x": self._number(settings.get("x"), "X", *surface.bounds[0]),
            "y": self._number(settings.get("y"), "Y", *surface.bounds[1]),
        }

    def preview(self, kind, level):
        if kind in self.files:
            return self.files.get(kind).preview(kind, 81)
        return super().preview(kind, level)

    def open_file(self, kind, cfg, motion, start_frame, xy, heading, reset_seconds, previous=None):
        surface = self.files.get(kind)
        start_xy = surface.start_xy if xy is None else xy
        surface.valid_spawn(start_xy)
        changed = previous is None or previous.terrain_info["kind"] != kind
        if changed:
            mjcf = getattr(pgmt_terrain, "T3_MJCF", G1_MJCF)
            model, xml, info = surface.build(kind, cfg["sim"]["dt"], mjcf)
        else:
            model, xml, info = previous.model, None, previous.terrain_info
        sim = FileMotionPlayback(
            model,
            cfg,
            motion,
            self.contacts,
            info,
            start_frame,
            np.deg2rad(heading),
            start_xy,
            self.clearance,
            absolute_heading=True,
            surface_placement=True,
            reset_seconds=reset_seconds,
        )
        return sim, xml, changed

    def build(self, settings, cfg, previous):
        if settings["terrain"] not in self.files:
            return super().build(settings, cfg, previous)
        settings = self.validate(settings)
        return self.open_file(
            settings["terrain"],
            cfg,
            self.motion_dir / settings["motion"],
            settings["start_frame"],
            (settings["x"], settings["y"]),
            settings["heading_deg"],
            previous.reset_seconds,
            previous,
        )
