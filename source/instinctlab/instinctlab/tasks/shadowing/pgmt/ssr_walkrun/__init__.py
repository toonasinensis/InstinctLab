"""Task-local online SSR prediction; existing PGMT tasks are unchanged."""

from instinctlab.tasks.utils.backends import register_backend_tasks

register_backend_tasks(
    "Instinct-PGMT-SSRWalkRun-G1",
    env_cfg_entry_point=f"{__name__}.config:WalkRunEnvCfg",
    play_env_cfg_entry_point=f"{__name__}.config:WalkRunEnvCfg",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{__name__}.config:WalkRunRunnerCfg",
)
