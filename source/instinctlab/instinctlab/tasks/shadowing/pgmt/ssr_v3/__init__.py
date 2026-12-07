"""PGMT SSR v3 task registrations."""

from instinctlab.tasks.utils.backends import register_backend_tasks

register_backend_tasks(
    "Instinct-PGMT-SSRv3-WalkRunPlain-G1",
    env_cfg_entry_point=f"{__name__}.config:WalkRunPlainEnvCfg",
    play_env_cfg_entry_point=f"{__name__}.config:WalkRunPlainEnvCfg",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{__name__}.config:WalkRunPlainRunnerCfg",
)

register_backend_tasks(
    "Instinct-PGMT-SSRv3-Height187-G1",
    env_cfg_entry_point="instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_scan187_cfg:G1PGMTScan187EnvCfg",
    play_env_cfg_entry_point="instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_scan187_cfg:G1PGMTScan187EnvCfg",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{__name__}.config:Height187RunnerCfg",
)
