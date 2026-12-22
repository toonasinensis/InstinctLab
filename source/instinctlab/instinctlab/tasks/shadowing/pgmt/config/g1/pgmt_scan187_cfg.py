"""Heightscan policy specialization of the shared PGMT terrain recipe."""

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from instinctlab.envs.mdp import randomize_actuator_gains

from .pgmt_terrain_recipe_cfg import G1PGMTTerrainRecipeEnvCfg
from .pgmt_terrain_recipe_cfg import TerrainRecipeMotionCfg as Scan187MotionCfg  # noqa: F401


@configclass
class G1PGMTScan187EnvCfg(G1PGMTTerrainRecipeEnvCfg):
    """Keep the registered heightscan task name and its existing observation contract."""


@configclass
class G1PGMTSuperMimicEnvCfg(G1PGMTScan187EnvCfg):
    """Use collision-aware placement for the default Height187 SuperMimic task."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.spawn_height_mode = "collision"


@configclass
class G1PGMTSuperMimicDREnvCfg(G1PGMTSuperMimicEnvCfg):
    """Sample independent joint gains once per environment, keeping nominal action scales."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_gains = EventTermCfg(
            func=randomize_actuator_gains,
            mode="startup",
            params=dict(
                asset_cfg=SceneEntityCfg("robot"),
                stiffness_distribution_params=(0.85, 1.15),
                damping_distribution_params=(0.85, 1.15),
                operation="scale",
                distribution="uniform",
            ),
        )
