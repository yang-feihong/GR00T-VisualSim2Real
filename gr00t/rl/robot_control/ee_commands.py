"""Explicit EE command continuation, separate from measured collision/IK state."""
import torch


def ee_command_start(state, rows, env=None):
    """Only a joint-to-Cartesian handoff may seed a path from measurement.

    A missing Cartesian command is an error, never permission to silently
    re-anchor a running Cartesian trajectory to measured feedback.
    """
    joint = state.get('arm_joint_control_mask')
    if joint is None and env is not None:
        joint = getattr(env, 'teleop_arm_joint_control_mask', None)
    if joint is None:
        joint = torch.zeros(state['ee_pos'].shape[0], device=rows.device, dtype=torch.bool)
    joint = torch.as_tensor(joint, device=rows.device)[rows].bool()
    measured_p = torch.as_tensor(state['ee_pos'], device=rows.device)[rows]
    measured_q = torch.as_tensor(state['ee_orn'], device=rows.device)[rows]
    p, q = state.get('ee_goal_cart_world'), state.get('ee_goal_orn_quat_world')
    if p is None or q is None:
        if not bool(joint.all()):
            raise ValueError('Cartesian continuation requires the previous EE command')
        return measured_p, measured_q
    p = torch.as_tensor(p, device=rows.device)[rows]
    q = torch.as_tensor(q, device=rows.device)[rows]
    return (torch.where(joint[:, None], measured_p, p),
            torch.where(joint[:, None], measured_q, q))


def ee_command_route_state(state, rows, env=None):
    p, q = ee_command_start(state, rows, env)
    return dict(ee_pos=p, ee_orn=q, root_states=state['root_states'][rows])
