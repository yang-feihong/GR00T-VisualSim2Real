"""Physical base admission before retaining a push-panel manipulation stance."""
import math
import torch

from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz

PANEL_BASE_YAW_TOLERANCE_RAD = math.radians(10.)
PANEL_FRAME_SIDE_MARGIN_M = .05
PANEL_BASE_ENTRY_YAW_RAD = math.radians(7.)
PANEL_FRAME_ENTRY_MARGIN_M = .07
PANEL_FRAME_WIDTH_FAILURE_CODE = 63


def measure_envelope(local, root, center, forward, half_width):
    """Project the default-leg dog (no arm) into the fixed doorway frame."""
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
                left_clearance_m=left,right_clearance_m=right)


def panel_base_measurement(fsm,state,rows):
    """Check takeover admission once, using runtime default standing legs.

    Keep the measured root pose, but ignore gait joint excursions. Subsequent
    movement uses the existing panel-station execution and completion criteria.
    """
    from gr00t.rl.robot_control.locomotion_geometry import locomotion_state
    from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
    from gr00t.rl.robot_control.robot_collision_model import arm_mask
    local=locomotion_state(fsm.env,state,rows)
    checker=RobotPoseCollision.from_env(fsm.env,local,None)
    dog=checker.corners[:,~arm_mask(fsm.env._shared_robot_collision_model,fsm.env)]
    measured = measure_envelope(dog,local['root_states'],fsm.initial_door_root[rows],
                               fsm.door_forward[rows,:2],fsm.door_frame_half_width[rows])
    if not hasattr(fsm, 'panel_base_approved'):
        fsm.panel_base_approved = torch.zeros(len(state['root_states']), device=rows.device, dtype=torch.bool)
    # Never relax the required 5cm physical clearance. The entry region is
    # narrower; repeated takeovers use the outer region until approval is lost.
    span = dog[..., 1].amax((-1, -2)) - dog[..., 1].amin((-1, -2))
    centered_margin = fsm.door_frame_half_width[rows] - span / 2
    entry_margin = centered_margin.clamp_max(PANEL_FRAME_ENTRY_MARGIN_M)
    inner = (measured['ready'] & (measured['yaw_error_rad'].abs() <= PANEL_BASE_ENTRY_YAW_RAD)
             & (measured['left_clearance_m'] >= entry_margin - 1e-6)
             & (measured['right_clearance_m'] >= entry_margin - 1e-6))
    ready = torch.where(fsm.panel_base_approved[rows], measured['ready'], inner) & measured['fits']
    fsm.panel_base_approved[rows] = ready
    measured.update(ready=ready, entry_ready=inner, entry_margin_m=entry_margin)
    return measured
