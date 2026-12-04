"""PGMT SSR v3 on the plain walk/jog/run subset; existing PGMT tasks are unchanged."""

from instinctlab.tasks.utils.backends import register_backend_tasks

register_backend_tasks(
    "Instinct-PGMT-SSRv3-WalkRunPlain-G1",
    env_cfg_entry_point=f"{__name__}.config:WalkRunPlainEnvCfg",
    play_env_cfg_entry_point=f"{__name__}.config:WalkRunPlainEnvCfg",
    entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
    instinct_rl_cfg_entry_point=f"{__name__}.config:WalkRunPlainRunnerCfg",
)
