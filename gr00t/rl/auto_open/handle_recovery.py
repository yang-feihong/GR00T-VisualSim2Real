"""Recover only EE commands transverse to the held door's articulation.

A revolute joint contributes a screw, (axis x (EE-pivot), axis), not an
independent wrist angle. Fit the finite one/two-joint orbit before retracting
its residual, so even a large legitimate angular lead retains its arc motion.
"""
import torch

from gr00t.rl.robot_control.motion_math import (
    _axis_angle_quat, _quat_conjugate, _quat_multiply, _quat_rotate,
    _quat_rotate_inverse,
)


def rotation_vector(q):
    q = q.double() / q.double().norm(dim=-1, keepdim=True).clamp_min(1e-15)
    q = torch.where(q[:, :1] < 0, -q, q)
    sine = q[:, 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, q[:, :1])
    return q[:, 1:] * torch.where(sine > 1e-10, angle / sine.clamp_min(1e-15), 2.)


def rotation_quaternion(vector):
    angle = vector.norm(dim=-1)
    return _axis_angle_quat(vector, angle)


def handle_geometry(fsm, state, rows):
    panel = state['door_body_state_w'][rows, fsm.panel_body_idx, 3:7].double()
    axis = _quat_rotate(panel, fsm.handle_joint_axis_panel_local[rows].double())
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    axle = state['door_body_state_w'][rows, fsm.handle_body_idx, :3].double()
    hinge = fsm.hinge_world[rows].double()
    unlocked = fsm.handle_unlocked(state, rows)
    return axle, axis, hinge, unlocked


def _orbit(p, q, axle, axis, hinge, angles):
    handle = _axis_angle_quat(axis, angles[:, 0])
    z = torch.zeros_like(axis); z[:, 2] = 1
    door = _axis_angle_quat(z, angles[:, 1])
    p = axle + _quat_rotate(handle, p - axle)
    p = hinge + _quat_rotate(door, p - hinge)
    q = _quat_multiply(door, _quat_multiply(handle, q))
    return p, q, _quat_rotate(door, axis), hinge + _quat_rotate(door, axle - hinge)


def project_handle_pose(p, q, measured_p, measured_q, axle, axis, hinge, unlocked):
    """Nearest pose on the measured grasp's finite articulation orbit.

    Rotation is weighted with a 10 cm characteristic length. This defines the
    metric for *mixed off-orbit* errors, never a spring toward zero joint lead.
    The analytic Jacobian couples translation and orientation for both joints.
    All arithmetic uses local differences in float64, including at tiled origins.
    """
    p, q, measured_p, measured_q, axle, axis, hinge = (
        x.double() for x in (p, q, measured_p, measured_q, axle, axis, hinge))
    angles = p.new_zeros(len(p), 2)
    z = torch.zeros_like(axis); z[:, 2] = 1
    length = .1
    for _ in range(16):
        pp, qq, aa, cc = _orbit(measured_p, measured_q, axle, axis, hinge, angles)
        ep = p - pp
        eq = rotation_vector(_quat_multiply(q, _quat_conjugate(qq)))
        linear = torch.stack((torch.cross(aa, pp-cc, dim=-1),
                              torch.cross(z, pp-hinge, dim=-1)), -1)
        angular = torch.stack((aa, z), -1)
        # Right inverse SO(3) Jacobian of Log(q_goal * inverse(q_fit)).
        e = eq[:, :, None].expand_as(angular).transpose(1, 2)
        a = angular.transpose(1, 2)
        theta = eq.norm(dim=-1, keepdim=True)
        coefficient = torch.where(theta > 1e-4,
            (1 - .5*theta / torch.tan(.5*theta).clamp_min(1e-15)) / theta.square().clamp_min(1e-15),
            1/12 + theta.square()/720)
        angular = (a + .5*torch.cross(e, a, dim=-1)
                   + coefficient[:, :, None]*torch.cross(e, torch.cross(e, a, dim=-1), dim=-1)).transpose(1, 2)
        jacobian = torch.cat((linear, length*angular), 1)
        jacobian[:, :, 1] *= unlocked[:, None]
        error = torch.cat((ep, length*eq), -1)
        first, second = jacobian.unbind(-1)
        a = first.square().sum(-1) + 1e-14
        b = (first*second).sum(-1)
        c = second.square().sum(-1) + torch.where(unlocked, 1e-14, 1.)
        u, v = (first*error).sum(-1), (second*error).sum(-1)
        determinant = (a*c - b.square()).clamp_min(1e-20)
        step = torch.stack(((c*u-b*v)/determinant, (a*v-b*u)/determinant), -1)
        scale = (.4 / step.abs().amax(-1).clamp_min(1e-15)).clamp_max(1)
        angles += step*scale[:, None]
    pp, qq, _, _ = _orbit(measured_p, measured_q, axle, axis, hinge, angles)
    return pp, qq, angles


class HandleCommandRecovery:
    """Continuously remove only the constrained part of dispatched pose error."""
    position_tolerance_m = .001
    orientation_tolerance_rad = .01
    required_frames = 10
    translation_speed_m_s = .03
    rotation_speed_rad_s = .3

    def __init__(self, count, device):
        self.active = torch.zeros(count, dtype=torch.bool, device=device)
        self.first = self.active.clone()
        self.streak = torch.zeros(count, dtype=torch.long, device=device)
        self.local = torch.zeros(count, 3, dtype=torch.float64, device=device)
        self.quaternion = torch.zeros(count, 4, dtype=torch.float64, device=device)
        self.quaternion[:, 0] = 1.
        self.stage = torch.zeros(count, dtype=torch.long, device=device)

    def begin(self, rows, position, quaternion, env, stage):
        origin, frame = env.get_goal_reference_origin()[rows], env.get_goal_reference_quat()[rows]
        center = env.get_goal_center_offset_local()[rows]
        self.local[rows] = _quat_rotate_inverse(frame.double(), position.double()-origin.double())-center.double()
        self.quaternion[rows] = quaternion.double()
        self.stage[rows] = stage
        self.active[rows] = True
        self.first[rows] = True
        self.streak[rows] = 0

    def reference(self, rows, env):
        origin, frame = env.get_goal_reference_origin()[rows], env.get_goal_reference_quat()[rows]
        center = env.get_goal_center_offset_local()[rows]
        return origin.double()+_quat_rotate(frame.double(), self.local[rows]+center.double()), self.quaternion[rows]

    def residual(self, rows, state, fsm):
        p, q = self.reference(rows, fsm.env)
        dispatched = state.get('ee_goal_cart_world')
        dispatched_q = state.get('ee_goal_orn_quat_world')
        p = p if dispatched is None else dispatched[rows].double()
        q = q if dispatched_q is None else dispatched_q[rows].double()
        target_p, target_q, _ = project_handle_pose(p, q,
            state['ee_pos'][rows], state['ee_orn'][rows], *handle_geometry(fsm, state, rows))
        return target_p-p, rotation_vector(_quat_multiply(target_q, _quat_conjugate(q)))

    def command(self, rows, state, fsm):
        env = fsm.env
        p, q = self.reference(rows, env)
        dp, dq = self.residual(rows, state, fsm)
        # A common scalar preserves the coupled correction direction. Do not
        # slew translation and wrist independently, or retract an allowed lead.
        scale = torch.minimum(
            (self.translation_speed_m_s*float(env.dt)/dp.norm(dim=-1).clamp_min(1e-15)).clamp_max(1),
            (self.rotation_speed_rad_s*float(env.dt)/dq.norm(dim=-1).clamp_min(1e-15)).clamp_max(1))
        scale = torch.where(self.first[rows], 0., scale)
        p = p + scale[:, None]*dp
        q = _quat_multiply(rotation_quaternion(scale[:, None]*dq), q)
        origin, frame = env.get_goal_reference_origin()[rows], env.get_goal_reference_quat()[rows]
        self.local[rows] = _quat_rotate_inverse(frame.double(), p-origin.double())-env.get_goal_center_offset_local()[rows].double()
        self.quaternion[rows] = q
        self.first[rows] = False
        return p, q

    def observe(self, rows, state, fsm, engaged):
        dp, dq = self.residual(rows, state, fsm)
        pe, qe = dp.norm(dim=-1), dq.norm(dim=-1)
        ready = engaged & (pe <= self.position_tolerance_m) & (qe <= self.orientation_tolerance_rad) & ~self.first[rows]
        self.streak[rows] = torch.where(ready, self.streak[rows]+1, 0)
        done = rows[self.streak[rows] >= self.required_frames]
        self.active[done] = False
        return done, pe, qe
