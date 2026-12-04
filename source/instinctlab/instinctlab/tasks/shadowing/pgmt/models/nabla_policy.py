import json
import numpy as np
import torch
from pathlib import Path
from torch import nn


def load_nabla_checkpoint(path):
    with np.load(path, allow_pickle=False) as source:
        metadata = json.loads(str(source["metadata"].item()))
        if metadata["format"] not in ("nablamimic-instinctlab-actor-v1", "nablamimic-instinctlab-actor-v2"):
            raise ValueError("Unsupported Nabla actor export")
        parameters = {
            name: torch.from_numpy(np.array(source[name], copy=True)) for name in source.files if name != "metadata"
        }
    return dict(
        iter=metadata["iteration"], nabla=metadata, nabla_parameters=parameters, scan187=dict(scan=metadata["scan"])
    )


def make_mlp(sizes, activation=nn.ELU):
    layers = []
    for i, (left, right) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(left, right))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class NablaActor(nn.Module):
    def __init__(self, saved):
        super().__init__()
        self.metadata = saved["nabla"]
        self.cnn = self.metadata.get("architecture") == "sm_cnn"
        parameters = saved["nabla_parameters"]
        if self.cnn:
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Flatten(),
            )
            self.terrain_head = make_mlp(self.metadata["terrain_head_sizes"], nn.SiLU)
            self.decoder = make_mlp(self.metadata["decoder_sizes"], nn.SiLU)
            for i, layer in enumerate(layer for layer in self.encoder if isinstance(layer, nn.Conv2d)):
                with torch.no_grad():
                    layer.weight.copy_(parameters[f"terrain_cnn_w{i}"])
                    layer.bias.copy_(parameters[f"terrain_cnn_b{i}"])
            modules = [("terrain_head", self.terrain_head), ("dec", self.decoder)]
            if self.metadata["rms"]:
                self.register_buffer("obs_mean", parameters["obs_rms_mean"])
                self.register_buffer("obs_var", parameters["obs_rms_var"])
        else:
            self.encoder = make_mlp(self.metadata["encoder_sizes"])
            self.decoder = make_mlp(self.metadata["decoder_sizes"])
            modules = [("enc", self.encoder), ("dec", self.decoder)]
        for prefix, module in modules:
            layers = [layer for layer in module if isinstance(layer, nn.Linear)]
            for i, layer in enumerate(layers):
                with torch.no_grad():
                    layer.weight.copy_(saved["nabla_parameters"][f"{prefix}_w{i}"].T)
                    layer.bias.copy_(saved["nabla_parameters"][f"{prefix}_b{i}"])
        self.register_buffer("source_default", torch.tensor(self.metadata["default_joint_pos"]))
        self.register_buffer("source_scale", torch.tensor(self.metadata["action_scale"]))
        self.register_buffer("control_lower", torch.tensor(self.metadata["control_lower"]))
        self.register_buffer("control_upper", torch.tensor(self.metadata["control_upper"]))
        self.widths = (30, 30, 290, 290, 290, 319, 319, 66, 11, 33, 187)
        self.names = (
            "projected_gravity",
            "base_ang_vel",
            "joint_pos",
            "joint_vel",
            "last_action",
            "joint_pos_ref",
            "joint_vel_ref",
            "motion_orientation",
            "motion_height",
            "corrected_velocity",
            "terrain",
        )
        self.bound = False

    def bind_environment(self, env):
        names = env.scene["robot"].joint_names
        source_names = self.metadata["joint_names"]
        if set(names) != set(source_names):
            raise ValueError("Evaluation and Nabla joint names differ")
        device = self.source_default.device
        self.register_buffer("to_source", torch.tensor([names.index(name) for name in source_names], device=device))
        self.register_buffer("to_native", torch.tensor([source_names.index(name) for name in names], device=device))
        term = env.action_manager.get_term("joint_pos")
        default = torch.as_tensor(term._offset, device=device).expand(env.num_envs, len(names))
        scale = torch.as_tensor(term._scale, device=device).expand_as(default)
        if not torch.equal(default, default[:1].expand_as(default)) or not torch.equal(
            scale, scale[:1].expand_as(scale)
        ):
            raise ValueError("Frozen common benchmark requires common joint defaults and scales")
        self.register_buffer("native_default", default[0].clone())
        self.register_buffer("native_scale", scale[0].clone())
        manager = env.observation_manager
        actual_names = tuple(manager._group_obs_term_names["policy"])
        actual_widths = tuple(int(np.prod(dim)) for dim in manager._group_obs_term_dim["policy"])
        if actual_names != self.names or actual_widths != self.widths:
            raise ValueError(f"Unexpected evaluation observation layout: {actual_names} {actual_widths}")
        self.bound = True

    def inputs(self, observation):
        if not self.bound:
            raise RuntimeError("Bind the Nabla actor to the common evaluation environment first")
        terms = dict(zip(self.names, observation.split(self.widths, -1)))
        batch = len(observation)
        order = self.to_source
        default_delta = self.native_default[order] - self.source_default
        history = []
        for name, width in zip(self.names[:5], (3, 3, 29, 29, 29)):
            value = terms[name].reshape(batch, 10, width)
            if width == 29:
                value = value[..., order]
            if name == "joint_pos":
                value = value + default_delta
            elif name == "last_action":
                value = (value * self.native_scale[order] + default_delta) / self.source_scale
            history.append(value)
        history = torch.cat(history, -1).flatten(1)
        position = terms["joint_pos_ref"].reshape(batch, 11, 29)[..., order] + default_delta
        velocity = terms["joint_vel_ref"].reshape(batch, 11, 29)[..., order]
        height = terms["motion_height"].reshape(batch, 11, 1)
        reference = torch.cat((position, velocity, height), -1).flatten(1)
        context = torch.cat((terms["motion_orientation"], terms["corrected_velocity"], terms["terrain"]), -1)
        return history, torch.cat((reference, context), -1)

    def from_inputs(self, history, goal):
        if self.cnn:
            observation = torch.cat((history, goal), -1)
            if self.metadata["rms"]:
                normalized = (observation - self.obs_mean) / (self.obs_var.clamp_min(0).sqrt() + 0.01)
                observation = torch.cat((normalized[:, :-187], observation[:, -187:]), -1)
            batch = len(observation)
            history = observation[:, :930].reshape(batch, 10, 93)
            goal = observation[:, 930:]
            reference = goal[:, :649].reshape(batch, 11, 59)
            parts = [
                history[:, :, left:right].flatten(1) for left, right in ((0, 3), (3, 6), (6, 35), (35, 64), (64, 93))
            ]
            features = torch.cat(
                (
                    *parts,
                    reference[:, :, :29].flatten(1),
                    reference[:, :, 29:58].flatten(1),
                    goal[:, 649:715],
                    reference[:, :, 58],
                    goal[:, 715:748],
                ),
                -1,
            )
            scan = goal[:, 748:].reshape(batch, 1, *self.metadata["scan_shape"])
            latent = self.terrain_head(self.encoder(scan))
            return self.decoder(torch.cat((features, latent), -1))
        latent = torch.tanh(self.encoder(goal[:, :649]))
        return self.decoder(torch.cat((latent, history, goal[:, 649:]), -1))

    def action(self, observation):
        action = self.from_inputs(*self.inputs(observation))
        target = (self.source_default + self.source_scale * action).clamp(self.control_lower, self.control_upper)
        return (target[:, self.to_native] - self.native_default) / self.native_scale
