"""Explicit W2 terrain branch: preserve learned state while adding one terrain category."""

import copy
import torch

from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_checkpoint import contract
from instinctlab.tasks.shadowing.pgmt.terrain_cfg import with_stepping_stones

from .runner import SSRRunnerV3


def configure_stones(env_cfg):
    generator = with_stepping_stones(env_cfg.scene.terrain.terrain_generator, proportion=0.1)
    generator.size = (20.0, 20.0)
    generator.sub_terrains["stepping_stones"].platform_width = env_cfg.commands.motion.spawn_center_region_width
    env_cfg.scene.terrain.terrain_generator = generator
    return env_cfg


class SteppingStoneRunner(SSRRunnerV3):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        command = env.unwrapped.command_manager.get_term("motion")
        generator = env.unwrapped.cfg.scene.terrain.terrain_generator
        stones = generator.sub_terrains["stepping_stones"]
        fields = (
            "stone_width_range",
            "stone_distance_range",
            "stone_height_limit",
            "holes_depth_range",
            "progression",
            "width_jitter",
            "gap_jitter",
            "platform_width",
            "floor_thickness",
        )
        command.sampling_contract["terrain_recipe"] = dict(
            version="tgi_base_stones_v2_platform_match",
            size=list(generator.size),
            seed=generator.seed,
            proportions={name: cfg.proportion for name, cfg in generator.sub_terrains.items()},
            stones={name: getattr(stones, name) for name in fields},
        )
        super().__init__(env, train_cfg, log_dir, device)


def insert_stone_column(tensor):
    """Critic features end in five terrain indicators then phase; insert before phase."""
    return torch.cat((tensor[:, :-1], torch.zeros_like(tensor[:, :1]), tensor[:, -1:]), dim=1)


def prepare_stone_checkpoint(saved, runner):
    """Adapt only the explicit terrain-related fields, leaving every other learned tensor intact.

    The simulator and replay restart on native resume. Existing terrain levels
    follow their type; a seeded 10% of environments start the new stones at L0.
    """
    result = copy.deepcopy(saved)
    payload = result["supermimic"]
    expected = contract(runner)
    previous = payload["contract"]
    assert previous["ssr"]["weight"] == expected["ssr"]["weight"] == 2.0
    assert {k: v for k, v in previous.items() if k != "sampling"} == {
        k: v for k, v in expected.items() if k != "sampling"
    }, "Terrain branching must not change optimization, reward or model options"
    old_sampling, new_sampling = previous["sampling"], expected["sampling"]
    allowed = {"terrain_columns", "platform_spawn", "terrain_recipe"}
    assert {k: v for k, v in old_sampling.items() if k not in allowed} == {
        k: v for k, v in new_sampling.items() if k not in allowed
    }
    old_spawn, new_spawn = dict(old_sampling["platform_spawn"]), dict(new_sampling["platform_spawn"])
    old_spawn.pop("terrain_size")
    new_spawn.pop("terrain_size")
    assert old_spawn == new_spawn, "Keep the W2 spawn distribution"
    payload["contract"] = copy.deepcopy(expected)
    policy = payload["policy"]
    key = "network.0.weight"
    weight = policy["value"][key]
    old_shape = tuple(weight.shape)
    assert runner.value.state_dict()[key].shape == (weight.shape[0], weight.shape[1] + 1)
    policy["value"][key] = insert_stone_column(weight)
    result["bptt"]["value"][key] = policy["value"][key].clone()

    # Composite Muon+Adam optimizers store separate state dictionaries. Expand
    # the first layer's momentum/moments, preserving their previous entries.
    expanded = []

    def expand_optimizer(node, path="value_optimizer"):
        if isinstance(node, dict):
            for name, value in node.items():
                if isinstance(value, torch.Tensor) and tuple(value.shape) == old_shape:
                    node[name] = insert_stone_column(value)
                    expanded.append(f"{path}.{name}")
                else:
                    expand_optimizer(value, f"{path}.{name}")

    expand_optimizer(policy["value_optimizer"])
    assert expanded, "Expected saved first-layer optimizer state"
    environment = payload["environment"]
    for name in ("failures", "visits"):
        assert environment[name].shape[0] == 5
        environment[name] = torch.cat((environment[name], torch.zeros_like(environment[name][:1])), dim=0)
    old_columns, new_columns = old_sampling["terrain_columns"], new_sampling["terrain_columns"]
    mapping = torch.tensor([new_columns.index(name) for name in old_columns])
    # Preserve duplicate-column placement where both old/new recipes have them.
    for index, name in enumerate(old_columns):
        matches = [i for i, value in enumerate(new_columns) if value == name]
        rank = old_columns[:index].count(name)
        mapping[index] = matches[rank % len(matches)]
    num_envs = len(environment["types"])
    generator = torch.Generator().manual_seed(42)
    selected = torch.randperm(num_envs, generator=generator)[: round(num_envs * 0.1)]
    for types, levels in (("types", "levels"), ("original_types", "original_levels")):
        environment[types] = mapping[environment[types]]
        environment[types][selected] = new_columns.index("stepping_stones")
        environment[levels][selected] = 0
    payload["world_model"]["frozen_validation"] = None  # Old coordinates describe a different terrain mesh.
    result["infos"]["sampling_contract"] = copy.deepcopy(new_sampling)
    # This branch adds one indicator, without changing the old critic function.
    x = torch.randn(64, old_shape[1], generator=generator)
    expanded_x = insert_stone_column(x)
    torch.testing.assert_close(x @ weight.T, expanded_x @ policy["value"][key].T, rtol=2e-5, atol=2e-5)
    for group in ("actor", "ema", "actor_optimizer"):
        # Actor optimizer is checked recursively below, since it has nested tensors.
        def equal(a, b):
            if isinstance(a, torch.Tensor):
                return torch.equal(a, b)
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
            if isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
            return a == b

        assert equal(saved["supermimic"]["policy"][group], policy[group]), group
    report = dict(
        parent_iteration=payload["iteration"],
        stones_envs=len(selected),
        num_envs=num_envs,
        stones_start_level=0,
        old_critic_width=old_shape[1],
        new_critic_width=old_shape[1] + 1,
        expanded_optimizer_tensors=expanded,
        old_columns=old_columns,
        new_columns=new_columns,
        actor_ema_optimizer_unchanged=True,
        previous_critic_columns_unchanged=True,
        replay_and_episodes_restart=True,
        old_world_model_holdout_cleared=True,
    )
    return result, report
