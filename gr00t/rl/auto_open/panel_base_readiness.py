"""Physical base admission before retaining a push-panel manipulation stance."""
import math
import torch

from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz

PANEL_BASE_YAW_TOLERANCE_RAD = math.radians(10.)
PANEL_FRAME_SIDE_MARGIN_M = .05
PANEL_FRAME_WIDTH_FAILURE_CODE = 63


def measure_envelope(local, root, center, forward, half_width):
    """Project the measured dog (no arm) into the fixed doorway frame."""
    yaw=_yaw_from_wxyz(root[:,3:7])
    error=yaw-torch.atan2(forward[:,1],forward[:,0])
    error=torch.atan2(error.sin(),error.cos())
    tangent=torch.stack((-forward[:,1],forward[:,0]),-1)
    lateral=((root[:,:2]-center[:,:2])*tangent).sum(-1)
    projection=(local[...,0]*error.sin()[:,None,None]
                +local[...,1]*error.cos()[:,None,None]+lateral[:,None,None])
    left=half_width+projection.amin((-1,-2))
    right=half_width-projection.amax((-1,-2))
    aligned_low=local[...,1].amin((-1,-2));aligned_high=local[...,1].amax((-1,-2))
    fits=(aligned_high-aligned_low+2*PANEL_FRAME_SIDE_MARGIN_M <= 2*half_width+1e-6)
    finite=torch.isfinite(local).all((-1,-2,-3)) & torch.isfinite(root).all(-1)
    ready=(finite & (error.abs()<=PANEL_BASE_YAW_TOLERANCE_RAD+1e-6)
           & (left>=PANEL_FRAME_SIDE_MARGIN_M-1e-6)
           & (right>=PANEL_FRAME_SIDE_MARGIN_M-1e-6))
    return dict(ready=ready,fits=fits&finite,yaw_error_rad=error,
                left_clearance_m=left,right_clearance_m=right,
                target_lateral_m=-(aligned_low+aligned_high)/2)


def panel_base_measurement(fsm,state,rows):
    from gr00t.rl.auto_open.pull_station import robot_motion_envelope
    root=state['root_states'][rows]
    local=robot_motion_envelope(root,state['robot_body_state_w'][rows],
        fsm.panel_dog_motion_points,fsm.panel_dog_motion_body_indices)
    return measure_envelope(local,root,fsm.initial_door_root[rows],
                            fsm.door_forward[rows,:2],fsm.door_frame_half_width[rows])


def prepare_panel_base_alignment(fsm,state,rows):
    """Aim the dog envelope at the frame center, without target yaw noise."""
    measurement=panel_base_measurement(fsm,state,rows)
    forward=fsm.door_forward[rows,:2];tangent=torch.stack((-forward[:,1],forward[:,0]),-1)
    current=((fsm.panel_station_command_xy[rows]-fsm.initial_door_root[rows,:2])*tangent).sum(-1)
    target=fsm.panel_station_command_xy[rows]+(measurement['target_lateral_m']-current)[:,None]*tangent
    fsm.panel_station_command_xy[rows]=target
    fsm.panel_station_xy[rows]=target
    fsm.panel_station_command_yaw[rows]=torch.atan2(forward[:,1],forward[:,0])
