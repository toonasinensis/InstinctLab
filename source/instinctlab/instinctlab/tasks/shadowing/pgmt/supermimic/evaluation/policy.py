"""Load frozen heightscan/depth actors through their original training policy classes."""

import copy
import math

from instinctlab.tasks.shadowing.pgmt.supermimic.config import ExecutionCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.config import DepthCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.pgmt_models import DepthPolicyNormalizer, PGMTDepthPolicy
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTPolicy, PolicyNormalizer


def load_policy(saved, num_actions, device, weights, *, native=None, encoder_weights="ema"):
    from isaaclab.utils import string_to_callable

    if weights not in ("ema", "online", "raw"):
        raise ValueError("Unknown actor weight selection")
    policy_cfg = copy.deepcopy(saved["supermimic"]["contract"]["policy"])
    actor_type = string_to_callable(policy_cfg.pop("class_name"))
    if saved["supermimic"]["contract"].get("depth_schema") == "d0-elu-mm-48x64-e0-v1":
        policy_cfg["legacy"] = True
    actor = actor_type(num_actions, **policy_cfg).to(device).eval().requires_grad_(False)
    actor.load_state_dict(
        (
            saved["scan187"]["actor_ema"]
            if weights == "ema"
            else {k.removeprefix("actor."): v for k, v in saved["model_state_dict"].items() if k.startswith("actor.")}
        ),
        strict=True,
    )
    if "perception" in policy_cfg:
        spec = DepthCfg(**policy_cfg["perception"])
        norm = DepthPolicyNormalizer(spec.physical_width + spec.image_width, spec.height_points, spec)
        policy_type = PGMTDepthPolicy
    else:
        scan = saved["scan187"]["scan"]
        scan_width = math.prod(round(size / scan["spacing"]) + 1 for size in scan["size"])
        norm = PolicyNormalizer(saved["policy_normalizer_state_dict"]["_mean"].shape[-1], scan_width)
        policy_type = PGMTPolicy
    norm.load_state_dict(saved["policy_normalizer_state_dict"], strict=True)
    norm = norm.to(device).eval().requires_grad_(False)
    execution = ExecutionCfg(**saved["supermimic"]["contract"]["options"]["execution"])
    policy = policy_type(actor, norm, execution).eval()
    if "depth" in saved["supermimic"]["contract"]:
        from ..perception.d0_inference import D0Inference

        policy = D0Inference.from_checkpoint(policy, saved, device, native, encoder_weights=encoder_weights)
    return policy, norm
