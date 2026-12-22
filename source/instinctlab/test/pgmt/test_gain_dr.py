"""Check the configured startup event against in-memory G1 joint buffers."""

import torch
import unittest
from types import SimpleNamespace

import warp as wp

from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_scan187_cfg import G1PGMTSuperMimicDREnvCfg, G1PGMTSuperMimicEnvCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_sim_context import simulator_context


class GainDRTests(unittest.TestCase):
    def test_base_and_action_scales_unchanged(self):
        dr, base = G1PGMTSuperMimicDREnvCfg(), G1PGMTSuperMimicEnvCfg()
        self.assertIsNone(base.events.randomize_actuator_gains)
        self.assertIsNone(dr.events.randomize_rigid_body_mass)
        self.assertEqual(dr.events.add_joint_default_pos.params, base.events.add_joint_default_pos.params)
        self.assertEqual(dr.actions.to_dict(), base.actions.to_dict())

    def test_applied_gains_in_privileged_context(self):
        cfg = G1PGMTSuperMimicDREnvCfg()
        term = cfg.events.randomize_actuator_gains
        self.assertEqual(term.mode, "startup")
        self.assertEqual(term.params["distribution"], "uniform")
        self.assertEqual(term.params["operation"], "scale")
        for name in ("stiffness", "damping"):
            self.assertEqual(term.params[f"{name}_distribution_params"], (0.85, 1.15))

        n = 64
        kp = torch.arange(1, 30, dtype=torch.float32).repeat(n, 1)
        kd = kp * 0.1
        data = SimpleNamespace(
            joint_stiffness=SimpleNamespace(torch=kp.clone()),
            joint_damping=SimpleNamespace(torch=kd.clone()),
            default_joint_pos=SimpleNamespace(torch=torch.zeros_like(kp)),
            default_joint_pos_nominal=torch.zeros_like(kp),
            body_com_pos_b=SimpleNamespace(torch=torch.zeros(n, 1, 3)),
        )

        # Exercise the actual event, replacing only the simulator's indexed writes.
        def write_kp(stiffness, joint_ids, env_ids):
            data.joint_stiffness.torch[:, joint_ids] = stiffness

        def write_kd(damping, joint_ids, env_ids):
            data.joint_damping.torch[:, joint_ids] = damping

        ids = torch.arange(28, -1, -1)
        drive = SimpleNamespace(is_implicit_model=True, joint_indices=ids, stiffness=kp[:, ids], damping=kd[:, ids])
        robot = SimpleNamespace(
            data=data,
            device="cpu",
            num_joints=29,
            actuators={"drive": drive},
            write_joint_stiffness_to_sim_index=write_kp,
            write_joint_damping_to_sim_index=write_kd,
        )
        env = SimpleNamespace(cfg=cfg, scene={"robot": robot})
        term.func = term.func(term, env)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            term.func(env, None, **term.params)
        material = SimpleNamespace(_impl=SimpleNamespace(_friction_binding=wp.from_torch(torch.ones(n, 1))))
        com = SimpleNamespace(default_com=torch.zeros(n, 1, 3), asset_cfg=SimpleNamespace(body_ids=[0]))
        events = {
            key: SimpleNamespace(mode="startup", func=value)
            for key, value in (("physics_material", material), ("add_joint_default_pos", None), ("base_com", com))
        }
        events["randomize_actuator_gains"] = term
        env.event_manager = SimpleNamespace(get_term_cfg=events.__getitem__)
        context = simulator_context(env)
        cfg.events.randomize_actuator_gains = None
        base = simulator_context(env)
        torch.testing.assert_close(context[:, :-58], base)
        ratios = context[:, -58:]
        torch.testing.assert_close(ratios[:, :29], data.joint_stiffness.torch / kp)
        torch.testing.assert_close(ratios[:, 29:], data.joint_damping.torch / kd)
        self.assertTrue(((ratios >= 0.85) & (ratios <= 1.15)).all())
        self.assertTrue((ratios.std(dim=0) > 0.04).all())
        self.assertTrue((ratios.std(dim=1) > 0.04).all())
        self.assertFalse(torch.equal(ratios[:, :29], ratios[:, 29:]))
