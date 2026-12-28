"""Six-joint ankle chains for the Height187 foot patch and support heights."""

import torch

import warp as wp

from .g1_body_fk import _array


@wp.kernel(enable_backward=False)
def _ankles(
    state: wp.array2d(dtype=float),
    joints: wp.array2d(dtype=int),
    offsets: wp.array2d(dtype=wp.vec3),
    rotation: wp.array2d(dtype=wp.mat33),
    axes: wp.array2d(dtype=wp.vec3),
    pose: wp.array3d(dtype=wp.vec3),
    jacobian: wp.array3d(dtype=wp.vec3),
):
    side, i = wp.tid()
    p = wp.vec3(state[i, 0], state[i, 1], state[i, 2])
    q = wp.quat(state[i, 3], state[i, 4], state[i, 5], state[i, 6])
    r = wp.quat_to_matrix(wp.normalize(q))
    for j in range(6):
        p = p + r * offsets[side, j]
        rest = r * rotation[side, j]
        axis = axes[side, j]
        jacobian[side, 2 * j, i] = p
        jacobian[side, 2 * j + 1, i] = rest * axis
        angle = state[i, 13 + joints[side, j]]
        r = rest * wp.quat_to_matrix(wp.quat_from_axis_angle(axis, angle))
    pose[i, side, 0] = p
    pose[i, side, 1] = r[0]
    pose[i, side, 2] = r[1]
    pose[i, side, 3] = r[2]


@wp.kernel(enable_backward=False)
def _pullback(
    state: wp.array2d(dtype=float),
    joints: wp.array2d(dtype=int),
    pose: wp.array3d(dtype=wp.vec3),
    jacobian: wp.array3d(dtype=wp.vec3),
    grad: wp.array3d(dtype=wp.vec3),
    out: wp.array2d(dtype=float),
):
    i = wp.tid()
    origin = wp.vec3(state[i, 0], state[i, 1], state[i, 2])
    force, torque = wp.vec3(), wp.vec3()
    for side in range(2):
        point = pose[i, side, 0]
        dp = grad[i, side, 0]
        r = wp.transpose(wp.matrix_from_rows(pose[i, side, 1], pose[i, side, 2], pose[i, side, 3]))
        dr = wp.transpose(wp.matrix_from_rows(grad[i, side, 1], grad[i, side, 2], grad[i, side, 3]))
        t = wp.cross(r[0], dr[0]) + wp.cross(r[1], dr[1]) + wp.cross(r[2], dr[2])
        # Each revolute column is its world axis and the velocity it
        # induces at the ankle. Quotient by the initial quaternion norm.
        for j in range(6):
            pivot = jacobian[side, 2 * j, i]
            axis = jacobian[side, 2 * j + 1, i]
            out[i, 13 + joints[side, j]] = wp.dot(axis, t + wp.cross(point - pivot, dp))
        force = force + dp
        torque = torque + t + wp.cross(point - origin, dp)
    xyz = wp.vec3(state[i, 3], state[i, 4], state[i, 5])
    scalar = state[i, 6]
    scale = 2.0 / (wp.dot(xyz, xyz) + scalar * scalar)
    dq = scale * (scalar * torque + wp.cross(torque, xyz))
    for k in range(3):
        out[i, k] = force[k]
        out[i, 3 + k] = dq[k]
    out[i, 6] = -scale * wp.dot(torque, xyz)


def _allocate(state):
    return state.new_empty((len(state), 2, 4, 3)), state.new_empty((2, 12, len(state), 3))


@torch.library.custom_op("instinctlab::pgmt_ankles", mutates_args=(), device_types="cuda")
def ankle_poses(
    state: torch.Tensor, joints: torch.Tensor, offsets: torch.Tensor, rotation: torch.Tensor, axes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    pose, jacobian = _allocate(state)
    wp.launch(
        _ankles,
        dim=(2, len(state)),
        inputs=[
            _array(state),
            _array(joints, wp.int32),
            _array(offsets, wp.vec3),
            _array(rotation, wp.mat33),
            _array(axes, wp.vec3),
        ],
        outputs=[_array(pose, wp.vec3), _array(jacobian, wp.vec3)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(state.device)),
    )
    return pose, jacobian


@ankle_poses.register_fake
def _fake_poses(state, joints, offsets, rotation, axes):
    return _allocate(state)


@torch.library.custom_op("instinctlab::pgmt_ankle_vjp", mutates_args=(), device_types="cuda")
def _vjp(
    state: torch.Tensor, joints: torch.Tensor, pose: torch.Tensor, jacobian: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor:
    out = state.new_zeros(state.shape)
    wp.launch(
        _pullback,
        dim=len(state),
        inputs=[
            _array(state),
            _array(joints, wp.int32),
            _array(pose, wp.vec3),
            _array(jacobian, wp.vec3),
            _array(grad, wp.vec3),
        ],
        outputs=[_array(out)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(state.device)),
    )
    return out


@_vjp.register_fake
def _fake_vjp(state, joints, pose, jacobian, grad):
    return state.new_empty(state.shape)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2], *output)
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _backward(ctx, grad, unused):
    return _vjp(*ctx.saved_tensors, grad.contiguous()), None, None, None, None


ankle_poses.register_autograd(_backward, setup_context=_save)
