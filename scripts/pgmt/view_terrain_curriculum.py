"""View mixed PGMT terrain and the TGI stepping-stone curriculum in Isaac Lab."""

import argparse
import json
import numpy as np
import time
from pathlib import Path

from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import launch_simulation
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import PreviewSurfaceCfg, SimulationCfg, SimulationContext
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_head_camera_cfg import G1PGMTHeightLafanBoxEnvCfg
from instinctlab.tasks.shadowing.pgmt.terrain_cfg import with_stepping_stones


@configclass
class TerrainSceneCfg(InteractiveSceneCfg):
    terrain: TerrainImporterCfg | None = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stones-share", type=float, default=0.1)
    parser.add_argument("--num-cols", type=int, default=10)
    parser.add_argument("--tile-size", type=float, default=20.0, help="Square terrain patch side length in metres")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Zero keeps the interactive viewer open")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tile_size <= 0:
        parser.error("--tile-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    recipe = G1PGMTHeightLafanBoxEnvCfg()
    terrain = with_stepping_stones(recipe.scene.terrain.terrain_generator, args.stones_share)
    terrain.seed = args.seed
    terrain.sub_terrains["stepping_stones"].platform_width = recipe.commands.motion.spawn_center_region_width
    terrain.num_cols = args.num_cols
    terrain.size = (args.tile_size, args.tile_size)
    terrain.color_scheme = "none"
    # Difficulty intervals are L0=[0,.1), ..., L9=[.9,1), just as in native curriculum generation.
    names = list(terrain.sub_terrains)
    weights = np.array([item.proportion for item in terrain.sub_terrains.values()])
    cumulative = np.cumsum(weights / weights.sum())
    columns = [names[np.flatnonzero(i / args.num_cols + 0.001 < cumulative)[0]] for i in range(args.num_cols)]
    if not np.isclose(columns.count("stepping_stones") / args.num_cols, args.stones_share):
        raise ValueError("num-cols cannot represent the requested stepping-stone share exactly")
    if {name for name, weight in zip(names, weights) if weight > 0} - set(columns):
        raise ValueError("Increase num-cols so every nonzero terrain type has a column")
    report = dict(
        seed=args.seed,
        levels=list(range(10)),
        tile_size=terrain.size,
        columns=columns,
        configured_proportions=dict(zip(names, weights.tolist())),
        actual_column_proportions={name: columns.count(name) / args.num_cols for name in names},
        layout="X: L0 to L9; Y: column types in listed order",
    )
    (args.output / "layout.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    sim_cfg = SimulationCfg(
        physics=NewtonCfg(solver_cfg=FeatherstoneSolverCfg()),
        visualizer_cfgs=[] if args.headless else [VisualizerCfg(backend=NewtonGLBackendCfg(), headless=False)],
        log_dir=str(args.output),
    )
    with launch_simulation(sim_cfg):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(
            TerrainSceneCfg(
                num_envs=1,
                env_spacing=1.0,
                terrain=TerrainImporterCfg(
                    prim_path="/World/terrain",
                    terrain_type="generator",
                    terrain_generator=terrain,
                    visual_material=PreviewSurfaceCfg(diffuse_color=(0.65, 0.7, 0.75)),
                    num_envs=1,
                    max_init_terrain_level=0,
                    debug_vis=True,
                ),
            )
        )
        sim.reset()
        model = sim.backend_manager.get_model()
        if model.shape_count == 0:
            raise RuntimeError("Terrain did not enter the Newton scene")
        # Set an initial view once; subsequent camera movement is entirely user controlled.
        center = scene.terrain.terrain_origins[5, 0].cpu().numpy()
        sim.set_camera_view(tuple(center + np.array((7.0, -11.0, 9.0))), tuple(center))
        print(
            f"[TERRAIN READY] Mixed terrain: stepping stones {args.stones_share:.0%}; X follows L0 -> L9. Free camera.",
            flush=True,
        )
        frame = 0
        while sim.is_running() and (not args.frames or frame < args.frames):
            sim.render()
            frame += 1
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
