"""T015 recovery. Real and imagined transitions use the same post-step convention."""
import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_inv, quat_mul, yaw_quat

ALL_CLIPS = False
WINDOW = 150  # 3 seconds at 50 Hz
FALL_CLIPS = frozenset((
    "fallAndGetUp1_subject1", "fallAndGetUp1_subject4", "fallAndGetUp1_subject5",
    "fallAndGetUp2_subject2", "fallAndGetUp2_subject3", "fallAndGetUp3_subject1",
))
SPEC = dict(version=3, scope="lafan40_all_after_warmup" if ALL_CLIPS else "lafan40_fall6_after_warmup", window=WINDOW, drift=2.5, height=.25, tilt=1., onset=4.,
            reset=.15, wm=.30, imagination=.10, ramp=3000)
NAMES = ("recovery/height", "recovery/pelvis", "recovery/torso", "recovery/onset")


def tilt_cos(actual, reference):
    return (actual[..., 2, :] * reference[..., 2, :]).sum(-1).clamp(-1., 1.)


def applicable(ref_h, ref_R):
    # Do not force upright when the reference itself is on the floor or inverted.
    return (ref_h > .45) & (ref_R[:, 2, 2] > .35)


def posture(pos, root, torso_z, torso, support, ref_pos, ref_q, ref_torso):
    ref_R = matrix_from_quat(ref_q)
    ref_h = ref_pos[:, 2]
    height = (pos[:, 2] - support - ref_h).abs()
    pelvis_cos = tilt_cos(root, ref_R)
    torso_cos = tilt_cos(torso, matrix_from_quat(ref_torso))
    tilt = torch.acos(torch.minimum(pelvis_cos, torso_cos).clamp(-.99999, .99999))
    error = torch.maximum(height / .25, tilt)
    error = torch.maximum(error, (.45 - (torso_z - support)) / .25)
    valid = applicable(ref_h, ref_R) & (matrix_from_quat(ref_torso)[:, 2, 2] > 0)
    gate = torch.sigmoid((error - 1.) / .05) * valid.float()
    return gate, height, pelvis_cos, torso_cos


def init_gains(rewards, extra, device):
    # Each of the two body groups contributes half the recovery imitation weight.
    weights = {"position": .25, "orientation": .25, "joint_position": .1}
    gains = []
    for key, term in rewards.terms.items():
        group, name = key.split("/")
        if name in ("action_rate", "joint_limits"):
            gains.append(1.)
        elif group in ("upper", "lower") and name in weights:
            gains.append(weights[name] / term.weight)
        else:
            gains.append(0.)
    rewards.recovery_gains = torch.tensor(gains + [0.]*extra, device=device)


def blend(rewards, weighted, pose, prev_gate):
    gate, height, pelvis_cos, torso_cos = pose
    mixed = weighted * (1. + gate[:, None] * (rewards.recovery_gains - 1.))
    # Offset scores to keep fallen states nonpositive. Use a broad height kernel
    # so that a robot lying flat still gets a gradient toward reference height.
    active = gate * rewards.dt
    extra = torch.stack((4. * active * (torch.exp(-(height / .7).square()) - 1.),
                         2. * active * (pelvis_cos - 1.), 2. * active * (torso_cos - 1.),
                         -4. * (gate - prev_gate).relu()), -1)
    return torch.cat((mixed, extra), -1)


def rebase(pos, q, height, target, ref_q, ref_torso, old_rotation, old_translation):
    """Detached planar placement. Keep Z, clip time, and local joint commands unchanged."""
    R, ref_R = matrix_from_quat(q), matrix_from_quat(ref_q)
    tilt = tilt_cos(R, ref_R)
    use = applicable(target[:, 2], ref_R) & (matrix_from_quat(ref_torso)[:, 2, 2] > 0)
    use = use & (((height - target[:, 2]).abs() > .25) | (tilt < .5403023))
    # A near-horizontal pelvis has an ill-defined heading. Align yaw once it rises.
    turn = yaw_quat(quat_mul(q, quat_inv(ref_q)))
    identity = torch.zeros_like(turn)
    identity[:, 3] = 1.
    turn = torch.where((use & (R[:, 2, 2] > .55))[:, None], turn, identity)
    rotation = quat_mul(turn, old_rotation)
    t = pos - quat_apply(turn, target - old_translation)
    translation = torch.where(use[:, None], t, old_translation)
    return rotation.detach(), torch.cat((translation[:, :2], torch.zeros_like(t[:, 2:])), -1).detach()


def transform(ctx, q, shift):
    out = dict(ctx)
    out["ref_position"] = quat_apply(q, ctx["ref_position"]) + shift
    out["ref_rotation"] = quat_mul(q, ctx["ref_rotation"])
    out["ref_velocity"] = quat_apply(q, ctx["ref_velocity"])
    for name in ("ref_body_position", "ref_body_velocity", "ref_body_angular", "window_velocity"):
        out[name] = quat_apply(q[:, None].expand(*ctx[name].shape[:-1], 4), ctx[name])
    for name in ("ref_body_rotation", "window_rotation"):
        out[name] = quat_mul(q[:, None].expand_as(ctx[name]), ctx[name])
    return out


def real_step(c):
    support = c.terrain.support_z
    p, q = c.robot_anchor_pos_w, c.robot_anchor_quat_w
    target = c.anchor_pos_w.clone()
    target[:, 2] -= support
    ref_q = c.anchor_quat_w
    torso = c.impact_ids[1]
    ref_torso = c.body_quat_w[:, torso]
    c.recovery_pose = posture(p, matrix_from_quat(q), c.robot_body_pos_w[:, torso, 2],
                              matrix_from_quat(c.robot_body_quat_w[:, torso]), support, target, ref_q, ref_torso)
    allow = c.fall_by_motion[c.motion_ids]
    c.recovery_pose = (c.recovery_pose[0] * allow, *c.recovery_pose[1:])
    c.previous_gate = c.recovery_gate.clone()
    c.recovery_gate.copy_(c.recovery_pose[0])
    c.last_age = c.recovery_age.clone()
    c.recovery_age.add_(1).mul_(c.recovery_gate >= .5)
    c.drift.copy_((p[:, :2] - target[:, :2]).norm(dim=-1))
    rot, offset = rebase(p, q, p[:, 2] - support, target, ref_q, ref_torso, c.rotation, c.offset)
    rot = torch.where(allow[:,None], rot, c.rotation)
    offset = torch.where(allow[:,None], offset, c.offset)
    c.rebased = (offset[:, :2] != c.offset[:, :2]).any(-1)
    c.rotation.copy_(rot)
    c.offset[:, :2] = offset[:, :2]


def initialize(c, ids, position, rotation, joints, velocities):
    c.recovery_age[ids] = 0
    c.recovery_gate[ids] = 0.
    c.drift[ids] = 0.
    if c.fall_probability == 0.:
        return rotation, joints, velocities
    fallen = torch.rand(len(ids), device=ids.device) < c.fall_probability
    fallen &= c.fall_by_motion[c.motion_ids[ids]]
    c.random_start[ids] = fallen
    c.recovery_gate[ids] = fallen.float()
    # Start above the local support in a randomized side/back/front drop.
    from isaaclab.utils.math import quat_from_euler_xyz
    angles = torch.rand(len(ids), 3, device=ids.device)
    a = 2 * torch.pi * angles[:, 0]
    pitch = (angles[:, 1] * .8 + 1.15)
    q = quat_from_euler_xyz(pitch * a.cos(), pitch * a.sin(), angles[:, 2] * 2 * torch.pi)
    rotation = torch.where(fallen[:, None], q, rotation)
    position[:, 2] = torch.where(fallen, c.terrain.support_z[ids] + 1.05, position[:, 2])
    default = c.robot.data.default_joint_pos.torch[ids]
    limits = c.robot.data.soft_joint_pos_limits.torch[ids]
    relaxed = (default + .5 * (torch.rand_like(default) - .5)).clamp(limits[..., 0], limits[..., 1])
    return rotation, torch.where(fallen[:, None], relaxed, joints), torch.where(
        fallen[:, None], torch.zeros_like(velocities), velocities)
