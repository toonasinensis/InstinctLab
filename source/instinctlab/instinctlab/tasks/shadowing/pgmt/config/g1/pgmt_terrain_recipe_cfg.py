"""Shared terrain, spawn, curriculum and query-grid recipe for both perception modes."""

from isaaclab.utils import configclass

from .pgmt_flat_warmup_cfg import FlatWarmupMotionCfg, G1PGMTFlatWarmupEnvCfg


@configclass
class TerrainRecipeMotionCfg(FlatWarmupMotionCfg):
    class_type: str = "instinctlab.tasks.shadowing.pgmt.mdp.curriculum_commands:Scan187Motion"
    terrain_sampling_weights: dict = {}


@configclass
class G1PGMTTerrainRecipeEnvCfg(G1PGMTFlatWarmupEnvCfg):
    height_scan: dict = dict(size=(1.6, 1.0), spacing=0.1, offset=(0.4, 0.0))
    heightfield_resolution: float = 0.05
    # "nearest": gridded elevation-map values for the policy/WM scan, no scan-coordinate gradient.
    heightfield_scan_mode: str = "bilinear"
    # > 0: straight-through Gaussian-blurred gradient (metres) for point terrain queries; values stay sharp.
    heightfield_grad_sigma: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion = TerrainRecipeMotionCfg(**self.commands.motion.to_dict())
        self.commands.motion.class_type = "instinctlab.tasks.shadowing.pgmt.mdp.curriculum_commands:Scan187Motion"
        motion = self.commands.motion
        motion.randomize_platform_spawn = motion.spawn_root_only = True
        motion.spawn_center_region_width = 1.0
        motion.off_platform_half_width = 0.5
        motion.spawn_platform_margin = 0.2
        generator = self.scene.terrain.terrain_generator
        # 29 rings * 2 sides * 0.30 m + 1 m plateau + 2 * 1 m border.
        generator.size = (20.4, 20.4)
        proportions = dict(flat=0.2, slope_up=0.1, slope_down=0.1, stairs_up=0.2, stairs_down=0.2, boxes=0.0, rough=0.2)
        import os
        if os.getenv("PGMT_BOX1M") == "1":
            proportions = {key: (0.10 if key == "boxes" else 0.9 * weight) for key, weight in proportions.items()}
            motion.terrain_sampling_weights = proportions.copy()
            generator.sub_terrains["boxes"].grid_width = 1.0
        for name, cfg in generator.sub_terrains.items():
            cfg.proportion = proportions[name]
            if hasattr(cfg, "platform_width"):
                cfg.platform_width = 1.0
            if hasattr(cfg, "step_width"):
                # Native stair platform_width is an upper quantization bound.
                # 1.3 selects 29 rings robustly; the resulting plateau is 1.0 m.
                cfg.platform_width = 1.3
