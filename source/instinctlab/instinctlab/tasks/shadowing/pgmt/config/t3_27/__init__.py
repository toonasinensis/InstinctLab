import gymnasium as gym

from instinctlab.tasks.utils.backends import backend_entry_point

task_cfg = f"{__name__}.pgmt_heightscan_cfg"

for variant, env_cfg in (
    ("", "T3_27PGMTHeightScanEnvCfg"),
    ("-FlatTransition", "T3_27PGMTFlatTransitionEnvCfg"),
    ("-FlatTransitionBoxes", "T3_27PGMTFlatTransitionBoxesEnvCfg"),
    ("-FlatTransitionStairLane", "T3_27PGMTFlatTransitionStairLaneEnvCfg"),
    ("-OfflineMM", "T3_27PGMTPacketEnvCfg"),
    ("-OfflineMM-TorsoDR", "T3_27PGMTTorsoDREnvCfg"),
    ("-OfflineMM-TurnFootTracking", "T3_27PGMTTurnFootTrackingEnvCfg"),
    ("-OfflineMM-TurnFootTracking-PDGains", "T3_27PGMTTurnFootTrackingPDGainsEnvCfg"),
    ("-OfflineMM-TurnClearance", "T3_27PGMTTurnClearanceEnvCfg"),
    ("-OfflineMM-TurnClearance-SSR", "T3_27PGMTTurnClearanceEnvCfg"),
    ("-StairTopStanding", "T3_27PGMTStairTopStandingEnvCfg"),
):
    runner = "T3_27PGMTSuperMimicCfg"
    if variant.startswith("-OfflineMM"):
        runner = "T3_27PGMTSSRPacketRunnerCfg" if variant.endswith("-SSR") else "T3_27PGMTPacketRunnerCfg"
    for suffix in ("", "-Play"):
        gym.register(
            id=f"Instinct-PGMT-SuperMimic-T3_27-Newton{variant}{suffix}-v0",
            entry_point="instinctlab.tasks.shadowing.pgmt.terrain_env:PGMTTerrainEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": backend_entry_point(f"{task_cfg}:{env_cfg}", "newton"),
                "instinct_rl_cfg_entry_point": f"{task_cfg}:{runner}",
            },
        )
