"""MSIC floor visibility and temporal playback without external checkpoints."""

import numpy as np
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco

from instinctlab.tasks.shadowing.pgmt.msic.depth import DepthCamera, DepthPlayback
from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation import policy
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal import TemporalModel
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_live import TemporalConfig, TemporalInference

CAMERA = dict(
    convention="opengl",
    far_m=2.5,
    parent="torso",
    position=(0, 0, 0),
    rotation=(0, 0, 0, 1),
    resolution=(64, 36),
    crop_xy=(8, 2),
    fov_deg=(87, 58),
)


class TestDepthPlayback(unittest.TestCase):
    def test_floor_far_from_origin_and_optical_limit(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="0 0 0.1"/>'
            '<body name="torso" mocap="true"/></worldbody></mujoco>'
        )
        sim = SimpleNamespace(model=model, data=mujoco.MjData(model))
        camera = DepthCamera(CAMERA)
        for x, height, expected in [(0, 1.4, 1400), (3.9, 1.4, 1400), (6, 2.4, 2400), (6, 2.6, 0)]:
            sim.data.mocap_pos[0] = (x, 0, height)
            mujoco.mj_forward(model, sim.data)
            mm = camera.capture(sim)
            self.assertEqual(mm.shape, (1, 32, 48))
            self.assertTrue((mm == expected).all(), (x, height))

    def test_temporal_source_cadence_reset_and_ablation(self):
        sim = SimpleNamespace(dt=0.02, action_scale=np.ones(29))
        obs = dict(prop=np.zeros(930), rbt_cmd_mf=np.zeros(748))
        for arch, source in (("t1", "ema"), ("t4", "online"), ("t6", "online")):
            cfg = TemporalConfig("C10LN", architecture=arch, source=source)
            live = TemporalInference(torch.nn.Identity(), TemporalModel(arch).encoder.eval(), cfg)
            contract = dict(
                depth_schema="temporal-e0-ln-v2",
                camera=CAMERA,
                depth=dict(source=source),
                policy=dict(class_name="instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:LNActor"),
            )
            saved = dict(supermimic=dict(contract=contract))
            with patch.object(policy, "load_policy", return_value=(live, None)) as load:
                player = DepthPlayback(saved, "ema")
                load.assert_called_once_with(saved, 29, "cpu", "ema", encoder_weights=source)
            # Observe the features at the action boundary, using the actual temporal encoder.
            live.act = lambda obs, z: z[:, :29]
            with patch.object(
                player.camera, "capture", return_value=torch.full((1, 32, 48), 900, dtype=torch.int16)
            ) as capture:
                sim.steps = 0
                first = player.evaluate(sim, obs, "real")["actions"].copy()
                for sim.steps in range(1, 6):
                    result = player.evaluate(sim, obs, "real")
                    if sim.steps < 5:
                        np.testing.assert_array_equal(result["actions"], first)
                self.assertEqual(capture.call_count, 2)
                sim.steps = 0
                flat = player.evaluate(sim, obs, "flat")
                self.assertEqual(len(live.memory), 2)
                self.assertTrue((flat["depth_mm"] == 2500).all())
                self.assertTrue((player.evaluate(sim, obs, "off")["actions"] == 0).all())
                np.testing.assert_array_equal(player.evaluate(sim, obs, "real")["actions"], first)
