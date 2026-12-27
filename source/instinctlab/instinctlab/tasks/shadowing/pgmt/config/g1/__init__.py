from instinctlab.tasks.utils.backends import register_backend_tasks

from . import agents

task_entry = "instinctlab.tasks.shadowing.pgmt.config.g1"

register_backend_tasks(
    "Instinct-PGMT-Shadowing-G1",
    env_cfg_entry_point=f"{task_entry}.pgmt_shadowing_cfg:G1PGMTShadowingEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.pgmt_shadowing_cfg:G1PGMTShadowingEnvCfg_PLAY",
    entry_point="instinctlab.envs.manager_based_rl_env:InstinctRlEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.instinct_rl_ppo_cfg:G1PGMTShadowingPPORunnerCfg",
)

register_backend_tasks(
    "Instinct-PGMT-Terrain-G1",
    env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainEnvCfg_PLAY",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.instinct_rl_terrain_cfg:G1PGMTTerrainPPORunnerCfg",
)

register_backend_tasks(
    "Instinct-PGMT-TerrainFlat-G1",
    env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainFlatEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainFlatEnvCfg_PLAY",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.instinct_rl_terrain_cfg:G1PGMTTerrainPPORunnerCfg",
)

register_backend_tasks(
    "Instinct-PGMT-TerrainPPOValidation-G1",
    env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainPPOValidationEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainPPOValidationEnvCfg_PLAY",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{agents.__name__}.instinct_rl_terrain_cfg:G1PGMTTerrainPPORunnerCfg",
)


for suffix in ("NoForce", "NoContactForce"):
    register_backend_tasks(
        f"Instinct-PGMT-TerrainPPO{suffix}-G1",
        env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainPPO{suffix}EnvCfg",
        play_env_cfg_entry_point=f"{task_entry}.pgmt_terrain_cfg:G1PGMTTerrainPPO{suffix}EnvCfg_PLAY",
        entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
        instinct_rl_cfg_entry_point=f"{agents.__name__}.instinct_rl_terrain_cfg:G1PGMTTerrainPPORunnerCfg",
    )


for suffix, env_class, agent_class in (
    ("", "G1PGMTSuperMimicDREnvCfg", "Height187SamplingCfg"),
    ("D0A50", "G1PGMTSuperMimicDREnvCfg", "D0A50Cfg"),
    ("D0A10", "G1PGMTSuperMimicDREnvCfg", "D0A10Cfg"),
    ("D0A10Full", "G1PGMTSuperMimicDREnvCfg", "D0A10FullCfg"),
    ("D0B50", "G1PGMTSuperMimicDREnvCfg", "D0B50Cfg"),
    ("D0B10", "G1PGMTSuperMimicDREnvCfg", "D0B10Cfg"),
    ("D0C10", "G1PGMTSuperMimicDREnvCfg", "D0C10Cfg"),
    ("D0D10", "G1PGMTSuperMimicDREnvCfg", "D0D10Cfg"),
    ("D0J10LN", "G1PGMTSuperMimicDREnvCfg", "D0J10LNCfg"),
    ("D0D10LN", "G1PGMTSuperMimicDREnvCfg", "D0D10LNCfg"),
    ("D0C10LN", "G1PGMTSuperMimicDREnvCfg", "D0C10LNCfg"),
    ("D0Temporal", "G1PGMTSuperMimicDREnvCfg", "D0TemporalCfg"),
    ("D0B10LN", "G1PGMTSuperMimicDREnvCfg", "D0B10LNCfg"),
    ("Baseline", "G1PGMTSuperMimicEnvCfg", "G1PGMTSuperMimicBaselineCfg"),
):
    register_backend_tasks(
        f"Instinct-PGMT-SuperMimic{suffix}-G1",
        env_cfg_entry_point=f"{task_entry}.pgmt_scan187_cfg:{env_class}",
        play_env_cfg_entry_point=f"{task_entry}.pgmt_scan187_cfg:G1PGMTSuperMimicEnvCfg",
        entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
        instinct_rl_cfg_entry_point=f"{task_entry}.pgmt_supermimic_cfg:{agent_class}",
    )


register_backend_tasks(
    "Instinct-PGMT-Height187PPO-G1",
    env_cfg_entry_point=f"{task_entry}.pgmt_scan187_cfg:G1PGMTScan187EnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.pgmt_scan187_cfg:G1PGMTScan187EnvCfg",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{task_entry}.pgmt_supermimic_cfg:G1PGMTHeight187PPOCfg",
)


register_backend_tasks(
    "Instinct-PGMT-SuperMimicTF-G1",
    env_cfg_entry_point=f"{task_entry}.pgmt_supermimic_cfg:G1PGMTSuperMimicTFEnvCfg",
    play_env_cfg_entry_point=f"{task_entry}.pgmt_supermimic_cfg:G1PGMTSuperMimicTFEnvCfg",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{task_entry}.pgmt_supermimic_cfg:G1PGMTSuperMimicTFCfg",
)


for suffix, env_class, agent_class in (
    ("HeadDepth", "G1PGMTHeadDepthEnvCfg", "G1PGMTHeadDepthSMCfg"),
    ("HeadDepthLafanBox", "G1PGMTHeadDepthLafanBoxEnvCfg", "G1PGMTHeadDepthSMCfg"),
    ("HeightLafanBox", "G1PGMTHeightLafanBoxEnvCfg", "G1PGMTHeightContact5SMCfg"),
):
    register_backend_tasks(
        f"Instinct-PGMT-SuperMimic{suffix}-G1",
        env_cfg_entry_point=f"{task_entry}.pgmt_head_camera_cfg:{env_class}",
        play_env_cfg_entry_point=f"{task_entry}.pgmt_head_camera_cfg:{env_class}",
        entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
        instinct_rl_cfg_entry_point=f"{task_entry}.pgmt_head_camera_cfg:{agent_class}",
    )
