"""Physical panel-entry conditions shared by formal execution and takeover."""
import math
import torch
from gr00t.rl.robot_control.motion_math import _quat_rotate, _yaw_quat, _quat_distance
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import fixed_dot, fixed_norm, fixed_normalize


def panel_standoff_measurement(fsm, state, rows, finger_clearance):
    hinge = state["door_joint_position"][rows, fsm.hinge_idx]
    current_normal = (
        _quat_rotate(_yaw_quat(fsm.hinge_axis_sign[rows] * hinge), fsm.door_normal[rows])
        * fsm.panel_contact_normal_sign[rows, None]
    )
    ee_error = state["ee_pos"][rows] - fsm.panel_contact_target_world[rows]
    signed = fixed_dot(ee_error, current_normal)
    tangent_error = fixed_norm(ee_error - signed[:, None] * current_normal)
    insertion_axis = _quat_rotate(state["ee_orn"][rows], fsm.depth_axis_local[rows])
    insertion_axis = fixed_normalize(insertion_axis, eps=1e-8)
    normal_axis_error = torch.acos(fixed_dot(insertion_axis, -current_normal).clamp(-1.0, 1.0))
    orientation_error = _quat_distance(
        state["ee_orn"][rows], fsm.panel_contact_command_orientation_world[rows]
    )
    axis_allowed = (
        normal_axis_error <= math.radians(30.0) + fsm.grasp_orientation_tolerance[rows]
    )
    ee_speed = fixed_norm(state["ee_vel"][rows, :3])
    clearance = finger_clearance[rows]
    fsm.panel_last_finger_clearance[rows] = clearance
    fsm.panel_last_lateral_error[rows] = tangent_error
    fsm.panel_last_axis_error[rows] = orientation_error
    fsm.panel_last_ee_speed[rows] = ee_speed
    sample = (
        (clearance >= 0.0)
        & (clearance <= fsm.panel_standoff_acceptance_clearance[rows])
        & (tangent_error < 0.035)
        & (orientation_error <= fsm.grasp_orientation_tolerance[rows])
        & axis_allowed
        & (ee_speed < 0.06)
    )
    gripper_closed = state["gripper_position"][rows, 0].abs() < 0.20
    return dict(sample=sample, gripper_closed=gripper_closed, clearance=clearance, tangent_error=tangent_error, orientation_error=orientation_error, axis_allowed=axis_allowed, normal_axis_error=normal_axis_error, ee_speed=ee_speed)
