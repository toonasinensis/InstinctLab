"""Evaluate the saved SSR predictor on MuJoCo state and draw its next-contact XY estimates."""

import json
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mujoco

from instinctlab.tasks.shadowing.pgmt.msic.math_utils import matrix_from_quat

from .guidance import OnlineFootholdGuidance
from .model import ContactPredictor, PredictorCfg


@dataclass(frozen=True)
class FootstepDisplayCfg:
    point_radius: float = 0.025
    line_width: float = 0.003
    ground_offset: float = 0.025
    uncertainty_scale: float = 2.0
    ring_segments: int = 32
    colors: tuple = ((1.0, 0.18, 0.65, 1.0), (1.0, 0.76, 0.10, 1.0))


class SSRPlayback:
    def __init__(self, checkpoint, geometry, display=FootstepDisplayCfg()):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        predictor = saved["online_ssr"]
        self.geometry = json.loads(Path(geometry).read_text())
        self.display = display
        self.heights = None
        field = SimpleNamespace(local=self.local_heights)
        rewards = SimpleNamespace(command=SimpleNamespace(foot_ids=self.geometry["foot_ids"]), heightfield=field)
        self.guidance = OnlineFootholdGuidance(
            rewards, torch.tensor(self.geometry["sole_grid"]), self.geometry["ssr"], seed=0
        )
        self.guidance.model = ContactPredictor(PredictorCfg(predictor["model"]["input_mean"].numel()))
        self.guidance.model.load_state_dict(predictor["model"], strict=True)
        self.guidance.model.eval().requires_grad_(False)
        self.trained = predictor["normalized"]
        self.updates = predictor["updates"]
        self.accepted = bool(predictor["active"])

    def local_heights(self, position, yaw):
        return self.heights, torch.ones(len(position), dtype=torch.bool)

    @staticmethod
    def body_velocity(sim):
        """mjOBJ_BODY reports world COM twist; mjOBJ_XBODY would report the link-origin twist."""
        velocity = np.empty((len(sim.body_ids), 6))
        for i, body in enumerate(sim.body_ids):
            mujoco.mj_objectVelocity(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY, int(body), velocity[i], 0)
        return velocity

    @torch.inference_mode()
    def predict(self, sim, observations, action):
        if list(sim.body_names) != self.geometry["body_names"]:
            raise ValueError("MuJoCo tracked-body order differs from the SSR training export")
        velocity = self.body_velocity(sim)
        state = np.concatenate(
            (
                sim.root_pos,
                sim.root_quat[[1, 2, 3, 0]],  # MuJoCo WXYZ -> native training XYZW.
                velocity[sim.pelvis, 3:],
                velocity[sim.pelvis, :3],
                sim.data.qpos[sim.qpos_ids],
                sim.data.qvel[sim.qvel_ids],
            )
        )
        tensor = lambda value: torch.as_tensor(np.asarray(value).copy(), dtype=torch.float32)
        state = tensor(state)[None]
        bodies = (
            tensor(sim.data.xpos[sim.body_ids])[None],
            tensor(sim.data.xmat[sim.body_ids].reshape(-1, 3, 3))[None],
            tensor(velocity[:, 3:])[None],
        )
        context = dict(
            ref_q=tensor(sim.motion["joint_pos"][sim.frame])[None],
            ref_qd=tensor(sim.motion["joint_vel"][sim.frame])[None],
            ref_velocity=tensor(
                matrix_from_quat(sim.placement_quat) @ sim.motion["body_lin_vel_w"][sim.frame, sim.pelvis]
            )[None],
        )
        self.heights = tensor(observations["terrain"]).reshape(1, -1)
        features = self.guidance.features(
            state,
            tensor(action).reshape(1, -1),
            tensor(sim.last_action),
            context,
            torch.zeros(1, dtype=torch.long),
            bodies=bodies,
        )
        mean, std = self.guidance.model(features)
        yaw = np.arctan2(
            sim.data.xmat[sim.pelvis_id].reshape(3, 3)[1, 0], sim.data.xmat[sim.pelvis_id].reshape(3, 3)[0, 0]
        )
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        xy = mean[0].numpy() @ rotation.T + sim.root_pos[:2]
        ground = sim.scanner.heights(sim.data, xy)
        points = np.column_stack((xy, ground + self.display.ground_offset))
        centers = self.guidance.centers(bodies)[0].numpy()
        return dict(
            points=points.tolist(),
            mean_local=mean[0].tolist(),
            std_m=std[0].tolist(),
            current_feet=centers.tolist(),
            trained=bool(self.trained),
            accepted=self.accepted,
            predictor_updates=self.updates,
            definition=(
                "Next-contact XY, supervised only on swing frames; Z is projected terrain, not predicted. Rings: 2"
                " sigma."
            ),
        )

    def draw(self, scene, result):
        cfg = self.display

        def geom(kind, point, color, label="", end=None):
            if scene.ngeom >= scene.maxgeom:
                raise RuntimeError("MuJoCo SSR overlay capacity exceeded")
            item = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                item,
                kind,
                np.full(3, cfg.point_radius),
                np.asarray(point),
                np.eye(3).flatten(),
                np.asarray(color, dtype=np.float32),
            )
            if end is not None:
                mujoco.mjv_connector(item, kind, cfg.line_width, np.asarray(point), np.asarray(end))
            item.label = label
            scene.ngeom += 1

        for foot, (point, std, current, color) in enumerate(
            zip(result["points"], result["std_m"], result["current_feet"], cfg.colors)
        ):
            point = np.asarray(point)
            geom(mujoco.mjtGeom.mjGEOM_SPHERE, point, color, f"SSR {'L' if foot == 0 else 'R'}")
            geom(mujoco.mjtGeom.mjGEOM_CAPSULE, current, color, end=point)
            angles = np.linspace(0, 2 * np.pi, cfg.ring_segments + 1)
            circle = point + np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles))) * (
                cfg.uncertainty_scale * std
            )
            for a, b in zip(circle[:-1], circle[1:]):
                geom(mujoco.mjtGeom.mjGEOM_CAPSULE, a, color, end=b)
