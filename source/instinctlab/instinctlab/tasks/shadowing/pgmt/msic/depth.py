"""MuJoCo depth camera using the saved optical pose and cropped Z16 pixel centres."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import mujoco


class DepthCamera:
    def __init__(self, camera, *, depth_mode="v2", exclude_mount=False):
        self.exclude_mount = exclude_mount
        self.clip_first = depth_mode == "near"
        if camera["convention"] != "opengl" or camera["far_m"] != 2.5:
            raise ValueError("D0 expects an OpenGL camera with 2.5 m optical range")
        self.parent = camera["parent"]
        self.offset = np.asarray(camera["position"])
        self.rotation = Rotation.from_quat(camera["rotation"]).as_matrix()
        size = np.array(camera["resolution"])
        fx, fy = size / (2 * np.tan(np.deg2rad(camera["fov_deg"]) / 2))
        w, h = size - 2 * np.array(camera["crop_xy"])
        if (w, h) != (48, 32):
            raise ValueError("D0 v2 requires a centred 48 × 32 crop")
        y, x = np.indices((h, w))
        rays = np.stack(((x - (w - 1) / 2) / fx, ((h - 1) / 2 - y) / fy, -np.ones_like(x)), -1).reshape(-1, 3)
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        self.groups = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)  # world + robot visuals only
        self.ids = np.empty(w * h, np.int32)
        self.dist = np.empty(w * h)

    def capture(self, sim):
        torso = sim.data.body(self.parent)
        rotation = torso.xmat.reshape(3, 3)
        origin = torso.xpos + rotation @ self.offset
        rays = np.ascontiguousarray(self.rays @ (rotation @ self.rotation).T)
        # A finite geometry cutoff can cull the entire floor when its origin is far away.
        # Apply the camera range only to the optical depths below.
        mujoco.mj_multiRay(
            sim.model,
            sim.data,
            origin,
            rays.ravel(),
            self.groups,
            True,
            torso.id if self.exclude_mount else -1,
            self.ids,
            self.dist,
            nray=len(rays),
            cutoff=mujoco.mjMAXVAL,
            **({"normal": None} if "normal:" in mujoco.mj_multiRay.__doc__ else {}),
        )
        if self.clip_first:
            z = -self.rays[:, 2] * self.dist * 1000
            mm = np.where((self.dist >= 0) & np.isfinite(z), z.clip(100, 2500), 2500)
            return torch.from_numpy((mm + 0.5).astype(np.int16).reshape(1, 32, 48))
        # v2 starts each ray 10 cm from the camera. A closer hit may hide a second surface.
        for i in np.flatnonzero((self.dist >= 0) & (self.dist < 0.1)):
            hit = mujoco.mj_ray(
                sim.model, sim.data, origin + 0.1 * rays[i], rays[i], self.groups, True, -1, self.ids[i : i + 1]
            )
            self.dist[i] = hit + 0.1 if hit >= 0 else -1
        z = -self.rays[:, 2] * self.dist
        mm = np.where((z > 0) & (z <= 2.5), z * 1000 + 0.5, 0).astype(np.int16)
        return torch.from_numpy(mm.reshape(1, 32, 48))


class DepthPlayback:
    def __init__(self, saved, weights):
        from ..supermimic.evaluation.policy import load_policy

        contract = saved["supermimic"]["contract"]
        schema = contract["depth_schema"]
        self.temporal = schema == "temporal-e0-ln-v2"
        if not self.temporal and schema != "d0-elu-mm-32x48-e0-v2":
            raise ValueError(f"Unsupported MuJoCo depth schema: {schema}")
        actor = "LNActor" if self.temporal else "D0Actor"
        if contract["policy"]["class_name"] != f"instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0:{actor}":
            raise ValueError(f"Expected {actor} for {schema}")
        source = contract["depth"]["source"] if self.temporal else "ema"
        self.inference, _ = load_policy(saved, 29, "cpu", weights, encoder_weights=source)
        cfg = self.inference.cfg
        self.variant = f"{cfg.architecture}-{source}".upper() if self.temporal else cfg.variant
        # In msic/assets/g1.xml all three fixed visuals belong to torso_link.
        self.camera = DepthCamera(
            contract["camera"],
            depth_mode=contract["depth"].get("depth_mode", "v2"),
            exclude_mount=contract["depth"].get("hoi", "disabled") != "disabled",
        )
        self.period = cfg.period
        self.order = torch.randperm(32 * 48, generator=torch.Generator().manual_seed(42))

    def _expose(self, sim, physical, mode):
        raw = self.camera.capture(sim)
        self.input = raw
        if mode == "flat":
            self.input = torch.full_like(raw, 2500)
        elif mode == "shuffled":
            self.input = raw.flatten()[self.order].reshape_as(raw)

        if self.temporal:
            # Keep independent real and perturbed histories. Every mode/scene change resets the player.
            frames = raw if self.input is raw else torch.cat((raw, self.input))
            if sim.steps == 0:
                self.inference.initialize(len(frames), frames.device)
            features = self.inference.expose(frames, physical.expand(len(frames), -1))
            self.z, self.modified = features[:1], features[-1:]
        else:
            self.z = self.inference.encode(raw)
            self.modified = self.z if self.input is raw else self.inference.encode(self.input)
        if mode == "off":
            # D0 subtracts a running mean. Temporal actors consume normalized features directly.
            self.modified = (
                torch.zeros_like(self.z) if self.temporal else self.inference.policy.network.height_encoder.mean[None]
            )

    @torch.inference_mode()
    def evaluate(self, sim, obs, mode):
        physical = torch.as_tensor(np.concatenate((obs["prop"].reshape(-1), obs["rbt_cmd_mf"].reshape(-1))))
        physical = physical.float().reshape(1, 1678)
        if sim.steps % self.period == 0:
            self._expose(sim, physical, mode)
        real = self.inference.act(physical, self.z)
        counter = {}
        action = real
        if mode != "real":
            action = self.inference.act(physical, self.modified)
            diff = (action - real)[0].numpy() * sim.action_scale
            counter[mode] = dict(
                target_rmse_rad=float(np.sqrt(np.mean(diff**2))), target_max_rad=float(abs(diff).max())
            )
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite depth policy action")
        return dict(
            actions=action[0].numpy(),
            counterfactual=counter,
            depth_mm=self.input[0].numpy(),
            depth_variant=self.variant,
            depth_age=sim.steps % self.period,
            depth_hz=round(1 / (sim.dt * self.period)),
        )
