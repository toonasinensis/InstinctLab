"""CUDA pose and twist propagation for G1 imagined rewards.

A thread walks the URDF in depth-first order. Only the root and torso have
multiple children, so the current and two branch frames fit in registers.
The reverse walk propagates spatial rotation adjoints (torques), avoiding
the per-link autograd tape and atomics across trajectories.
"""

import torch

import warp as wp


@wp.func
def _save(
    body: wp.array3d(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    i: int,
    slot: int,
    p: wp.vec3,
    r: wp.mat33,
    v: wp.vec3,
    w: wp.vec3,
):
    body[slot, 0, i] = p
    body[slot, 1, i] = r[0]
    body[slot, 2, i] = r[1]
    body[slot, 3, i] = r[2]
    body[slot, 4, i] = v + wp.cross(w, r * com[i, slot])
    body[slot, 5, i] = w


@wp.kernel(enable_backward=False)
def _forward(
    state: wp.array2d(dtype=float),
    base_com: wp.array(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    plan: wp.array(dtype=wp.vec4i),
    offsets: wp.array(dtype=wp.vec3),
    rotations: wp.array(dtype=wp.mat33),
    axes: wp.array(dtype=wp.vec3),
    body: wp.array3d(dtype=wp.vec3),
    tape: wp.array3d(dtype=wp.vec3),
):
    i = wp.tid()
    p0 = wp.vec3(state[i, 0], state[i, 1], state[i, 2])
    q = wp.quat(state[i, 3], state[i, 4], state[i, 5], state[i, 6])
    r0 = wp.quat_to_matrix(wp.normalize(q))
    w0 = wp.vec3(state[i, 10], state[i, 11], state[i, 12])
    v0 = wp.vec3(state[i, 7], state[i, 8], state[i, 9]) - wp.cross(w0, r0 * base_com[i])
    _save(body, com, i, plan[0][1], p0, r0, v0, w0)

    # Separate loop-carried variables. Warp aliases direct assignments of
    # the same register before the loop, including the saved branch frame.
    p, r, v, w = wp.vec3(), wp.mat33(), wp.vec3(), wp.vec3()
    pt, rt, vt, wt = wp.vec3(), wp.mat33(), wp.vec3(), wp.vec3()
    for k in range(1, plan.shape[0]):
        item = plan[k]
        if item[2] == 1:
            p, r, v, w = p0, r0, v0, w0
        elif item[2] == 2:
            p, r, v, w = pt, rt, vt, wt
        dp = r * offsets[k]
        rest = r * rotations[k]
        axis = rest * axes[k]
        tape[k - 1, 0, i] = dp
        tape[k - 1, 1, i] = axis
        tape[k - 1, 2, i] = w
        p = p + dp
        v = v + wp.cross(w, dp)
        w = w + axis * state[i, 42 + item[0]]
        r = rest * wp.quat_to_matrix(wp.quat_from_axis_angle(axes[k], state[i, 13 + item[0]]))
        if item[1] >= 0:
            _save(body, com, i, item[1], p, r, v, w)
        if item[3] != 0:
            pt, rt, vt, wt = p, r, v, w


@wp.kernel(enable_backward=False)
def _backward(
    state: wp.array2d(dtype=float),
    base_com: wp.array(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    plan: wp.array(dtype=wp.vec4i),
    body: wp.array3d(dtype=wp.vec3),
    tape: wp.array3d(dtype=wp.vec3),
    grad: wp.array3d(dtype=wp.vec3),
    out: wp.array2d(dtype=float),
):
    i = wp.tid()
    # Position, spatial rotation, linear velocity and angular velocity adjoints.
    f, t, a, b = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    f0, t0, a0, b0 = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    ft, tt, at, bt = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    for k in range(plan.shape[0] - 1, -1, -1):
        item = plan[k]
        if k == 0:
            f, t, a, b = f0, t0, a0, b0
        elif item[3] != 0:
            f, t, a, b = ft, tt, at, bt
        slot = item[1]
        if slot >= 0:
            r = wp.matrix_from_rows(body[slot, 1, i], body[slot, 2, i], body[slot, 3, i])
            dr = wp.matrix_from_rows(grad[slot, 1, i], grad[slot, 2, i], grad[slot, 3, i])
            cols = wp.transpose(r)
            dcols = wp.transpose(dr)
            center = r * com[i, slot]
            w = body[slot, 5, i]
            dv = grad[slot, 4, i]
            f = f + grad[slot, 0, i]
            a = a + dv
            b = b + grad[slot, 5, i] + wp.cross(center, dv)
            t = t + wp.cross(center, wp.cross(dv, w))
            t = t + wp.cross(cols[0], dcols[0]) + wp.cross(cols[1], dcols[1]) + wp.cross(cols[2], dcols[2])
            if k == 0:
                # Base velocity is specified at the COM, not the link origin.
                arm = r * base_com[i]
                b = b - wp.cross(arm, a)
                t = t - wp.cross(arm, wp.cross(a, w))
        if k > 0:
            dp = tape[k - 1, 0, i]
            axis = tape[k - 1, 1, i]
            parent_w = tape[k - 1, 2, i]
            out[i, 13 + item[0]] = wp.dot(t, axis)
            out[i, 42 + item[0]] = wp.dot(b, axis)
            t = t + wp.cross(axis * state[i, 42 + item[0]], b) + wp.cross(dp, f + wp.cross(a, parent_w))
            b = b + wp.cross(dp, a)
            if item[2] == 1:
                f0, t0, a0, b0 = f0 + f, t0 + t, a0 + a, b0 + b
            elif item[2] == 2:
                ft, tt, at, bt = ft + f, tt + t, at + a, bt + b
            if item[2] != 0:
                f, t, a, b = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()

    # Pull back a left perturbation of R(q / |q|) into (x, y, z, w).
    xyz = wp.vec3(state[i, 3], state[i, 4], state[i, 5])
    scalar = state[i, 6]
    scale = 2.0 / (wp.dot(xyz, xyz) + scalar * scalar)
    dq = scale * (scalar * t + wp.cross(t, xyz))
    for j in range(3):
        out[i, j] = f[j]
        out[i, 3 + j] = dq[j]
        out[i, 7 + j] = a[j]
        out[i, 10 + j] = b[j]
    out[i, 6] = -scale * wp.dot(t, xyz)


def _array(tensor, dtype=wp.float32):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)


def _buffers(state, com, plan):
    return state.new_empty((com.shape[1], 6, len(state), 3)), state.new_empty((len(plan) - 1, 3, len(state), 3))


@torch.library.custom_op("instinctlab::pgmt_body_fk", mutates_args=(), device_types="cuda")
def _body_fk(
    state: torch.Tensor,
    base_com: torch.Tensor,
    com: torch.Tensor,
    plan: torch.Tensor,
    offsets: torch.Tensor,
    rotations: torch.Tensor,
    axes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    body, tape = _buffers(state, com, plan)
    wp.launch(
        _forward,
        dim=len(state),
        inputs=[
            _array(state),
            _array(base_com, wp.vec3),
            _array(com, wp.vec3),
            _array(plan, wp.vec4i),
            _array(offsets, wp.vec3),
            _array(rotations, wp.mat33),
            _array(axes, wp.vec3),
        ],
        outputs=[_array(body, wp.vec3), _array(tape, wp.vec3)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(state.device)),
    )
    return body, tape


@_body_fk.register_fake
def _fake_body(state, base_com, com, plan, offsets, rotations, axes):
    return _buffers(state, com, plan)


@torch.library.custom_op("instinctlab::pgmt_body_fk_backward", mutates_args=(), device_types="cuda")
def _body_vjp(
    state: torch.Tensor,
    base_com: torch.Tensor,
    com: torch.Tensor,
    plan: torch.Tensor,
    body: torch.Tensor,
    tape: torch.Tensor,
    grad: torch.Tensor,
) -> torch.Tensor:
    result = state.new_empty(state.shape)
    wp.launch(
        _backward,
        dim=len(state),
        inputs=[
            _array(state),
            _array(base_com, wp.vec3),
            _array(com, wp.vec3),
            _array(plan, wp.vec4i),
            _array(body, wp.vec3),
            _array(tape, wp.vec3),
            _array(grad, wp.vec3),
        ],
        outputs=[_array(result)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(state.device)),
    )
    return result


@_body_vjp.register_fake
def _fake_vjp(state, base_com, com, plan, body, tape, grad):
    return state.new_empty(state.shape)


def _save_fk(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4], *output)
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _fk_backward(ctx, grad, unused):
    return (_body_vjp(*ctx.saved_tensors, grad.contiguous()),) + (None,) * 6


_body_fk.register_autograd(_fk_backward, setup_context=_save_fk)


class G1BodyKinematics:
    """Compile the actual URDF joint order into a depth-first walk once."""

    def __init__(self, rewards):
        self.rewards = rewards
        fk = rewards.kinematics
        children = [[j for j, p in enumerate(fk.parents) if p == i] for i in range(len(fk.parents))]
        branches = [i for i, links in enumerate(children) if len(links) > 1]
        if (
            len(branches) != 2
            or branches[0] != 0
            or sorted(fk.joint_ids) != list(range(-1, 29))
            or 0 not in fk.tracked
            or len(set(fk.tracked)) != len(fk.tracked)
        ):
            raise ValueError("Fused body FK requires the G1 pelvis, torso and 29 revolute joints")
        slots = {link: slot for slot, link in enumerate(fk.tracked)}
        torso = branches[1]
        order, rows = [], []

        def visit(link):
            parent = fk.parents[link]
            reset = 1 if parent == 0 else 2 if parent == torso else 0
            rows.append((fk.joint_ids[link], slots.get(link, -1), reset, int(link == torso)))
            order.append(link)
            for child in children[link]:
                visit(child)

        visit(0)
        plan = torch.tensor(rows, dtype=torch.int32, device=fk.offset.device)
        self.constants = (plan, fk.offset[order], fk.rotation[order], fk.axis[order])

    def __call__(self, state, ids):
        if state.dtype != torch.float32 or state.shape[-1] != 71:
            raise ValueError("G1 body FK expects a float32 [batch, 71] state")
        body, _ = _body_fk(state, self.rewards.root_com[ids], self.rewards.body_com[ids], *self.constants)
        p, r0, r1, r2, v, w = body.unbind(1)
        return p.transpose(0, 1), torch.stack((r0, r1, r2), 2).transpose(0, 1), v.transpose(0, 1), w.transpose(0, 1)
