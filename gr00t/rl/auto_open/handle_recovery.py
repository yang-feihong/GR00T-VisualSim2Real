"""Feedback reference recovery before a held-handle takeover depresses it."""
import torch

from gr00t.rl.robot_control.motion_math import (
    _quat_distance, _quat_rotate, _quat_rotate_inverse, _slew_position, _slew_quaternion,
)


class HandleCommandRecovery:
    """Keep the command carrier in the live goal frame; measure error each tick."""
    position_tolerance_m = .01
    orientation_tolerance_rad = .05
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

    def begin(self, rows, position, quaternion, env):
        origin, frame = env.get_goal_reference_origin()[rows], env.get_goal_reference_quat()[rows]
        center = env.get_goal_center_offset_local()[rows]
        self.local[rows] = _quat_rotate_inverse(frame.double(), position.double()-origin.double())-center.double()
        self.quaternion[rows] = quaternion.double()
        self.active[rows] = True
        self.first[rows] = True
        self.streak[rows] = 0

    def reference(self, rows, env):
        origin, frame = env.get_goal_reference_origin()[rows], env.get_goal_reference_quat()[rows]
        center = env.get_goal_center_offset_local()[rows]
        return origin.double()+_quat_rotate(frame.double(), self.local[rows]+center.double()), self.quaternion[rows]

    def command(self, rows, state, env):
        p, q = self.reference(rows, env)
        # Re-evaluate the measured endpoint and moving frame every tick. Limit
        # reference motion with the same shared pose slew used by other stages.
        dispatched = state.get('ee_goal_cart_world')
        current = p if dispatched is None else dispatched[rows].double()
        # Close the error of the actual current command, including an existing
        # inverse bias. Integrate its correction on the reference carrier so
        # middleware compensation is neither reset nor counted twice.
        target = p + state['ee_pos'][rows].double()-current
        moved = _slew_position(p, target, self.translation_speed_m_s*float(env.dt))
        turned = _slew_quaternion(q, state['ee_orn'][rows].double(), self.rotation_speed_rad_s*float(env.dt))
        p = torch.where(self.first[rows, None], p, moved)
        q = torch.where(self.first[rows, None], q, turned)
        origin, frame = env.get_goal_reference_origin()[rows], env.get_goal_reference_quat()[rows]
        self.local[rows] = _quat_rotate_inverse(frame.double(), p-origin.double())-env.get_goal_center_offset_local()[rows].double()
        self.quaternion[rows] = q
        self.first[rows] = False
        return p, q

    def observe(self, rows, state, env, held):
        p, q = self.reference(rows, env)
        dispatched = state.get('ee_goal_cart_world')
        dispatched_q = state.get('ee_goal_orn_quat_world')
        pe = ((p if dispatched is None else dispatched[rows])-state['ee_pos'][rows]).norm(dim=-1)
        qe = _quat_distance(q if dispatched_q is None else dispatched_q[rows], state['ee_orn'][rows])
        ready = held & (pe <= self.position_tolerance_m) & (qe <= self.orientation_tolerance_rad) & ~self.first[rows]
        self.streak[rows] = torch.where(ready, self.streak[rows]+1, 0)
        done = rows[self.streak[rows] >= self.required_frames]
        self.active[done] = False
        return done, pe, qe
