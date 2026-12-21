"""Persist accepted handle-base poses across expert/model handoffs."""
import torch

from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz


def memory(fsm):
    if not hasattr(fsm, 'handle_station_approved'):
        fsm.handle_station_approved = torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.bool)
        fsm.handle_station_anchor = torch.zeros((fsm.num_envs, 3), device=fsm.device)
    return fsm.handle_station_approved, fsm.handle_station_anchor


def base_pose(state, rows):
    root = state['root_states'][rows]
    return torch.cat((root[:, :2], _yaw_from_wxyz(root[:, 3:7])[:, None]), -1)


def approve(fsm, state, rows):
    """Remember an actual pose accepted by formal approach or station admission."""
    approved, anchor = memory(fsm)
    anchor[rows] = base_pose(state, rows)
    approved[rows] = True


def retained(fsm, state, rows):
    """Use the approach outer bounds around a fixed anchor, never a moving one."""
    from gr00t.rl.auto_open.control import APPROACH_ARRIVAL
    approved, anchor = memory(fsm)
    pose = base_pose(state, rows)
    yaw = pose[:, 2] - anchor[rows, 2]
    yaw = torch.atan2(yaw.sin(), yaw.cos()).abs()
    good = (torch.isfinite(pose).all(-1)
            & ((pose[:, :2] - anchor[rows, :2]).norm(dim=-1) <= APPROACH_ARRIVAL.outer_distance_m)
            & (yaw <= APPROACH_ARRIVAL.outer_yaw_rad))
    approved[rows] &= good
    return approved[rows].clone()
