"""Handle-frame constraints shared by grasp planning and held-handle motion."""
import torch

from gr00t.rl.robot_control.motion_math import _axis_angle_quat, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _normalize, _quat_rotate, _slerp, align_vectors


def aligned_handle_orientation(fsm, state, rows, start_q):
    """Nearest orientation whose jaw width is collinear with the live lever."""
    handle = state['door_body_state_w'][rows, fsm.handle_body_idx]
    lever = _normalize(_quat_rotate(handle[:, 3:7], fsm.handle_axis_local[rows]))
    jaw = _quat_rotate(start_q, start_q.new_tensor([0., 1., 0.]).expand(len(rows), -1))
    lever = torch.where((jaw * lever).sum(-1, keepdim=True) < 0, -lever, lever)
    # Preserve the available grasp pitch about the lever; do not snap to a
    # horizontal wrist or unnecessarily change its selected roll branch.
    return align_vectors(jaw, lever, start_q)


def handle_orbit_orientations(start_q, aligned_q, rotation, fraction):
    """Rotate normally while smoothly removing inherited error in that frame."""
    weight = fraction.square() * (3 - 2 * fraction)
    corrected = _slerp(start_q[:, None], aligned_q[:, None], weight)
    result = _quat_multiply(rotation, corrected)
    # Keep the inherited quaternion representation exact at reference zero.
    result[:, 0] = start_q
    return result


def horizontal_handle_reference(fsm, state):
    """Copy only door reference tensors; robot feedback/commands remain live."""
    reference = dict(state)
    bodies = state['door_body_state_w'].clone()
    joints = state['door_joint_position'].clone()
    panel_q = bodies[:, fsm.panel_body_idx, 3:7]
    axis = _normalize(_quat_rotate(panel_q, fsm.handle_joint_axis_panel_local))
    undo = _axis_angle_quat(axis, -joints[:, fsm.handle_joint_idx])
    bodies[:, fsm.handle_body_idx, 3:7] = _quat_multiply(
        undo, bodies[:, fsm.handle_body_idx, 3:7])
    joints[:, fsm.handle_joint_idx] = 0
    reference['door_body_state_w'] = bodies
    reference['door_joint_position'] = joints
    return reference


def fingertip_axis_coverage(fsm, state, rows):
    """Project each authored distal cap onto the lever axis about its axle.

    Only the fingertip caps participate, not pad/palm/wrist bounds. Inclusive
    interval coverage is geometric and independent of contact sensor samples.
    """
    from gr00t.rl.auto_open.joint_grasp_endpoint import _endpoint_tip_vertices
    model = fsm.joint_grasp_model
    fixed, moving = _endpoint_tip_vertices(model)
    p, q = state['ee_pos'][rows].double(), state['ee_orn'][rows].double()
    angle = state['gripper_position'][rows, 0].double()
    moving = _quat_rotate(model.moving_pose(angle)[:, None], moving[None]) + model.pivot
    handle = state['door_body_state_w'][rows, fsm.handle_body_idx].double()
    axis = _normalize(_quat_rotate(handle[:, 3:7], fsm.handle_axis_local[rows].double()))
    intervals = []
    for points in (fixed[None].expand(len(rows), -1, -1), moving):
        relative = p[:, None] - handle[:, None, :3] + _quat_rotate(q[:, None], points)
        lateral = (relative * axis[:, None]).sum(-1)
        intervals.append(torch.stack((lateral.amin(-1), lateral.amax(-1)), -1))
    bounds = torch.stack(intervals, 1)
    covers = (bounds[..., 0] <= 0) & (bounds[..., 1] >= 0)
    return covers.any(-1), bounds
