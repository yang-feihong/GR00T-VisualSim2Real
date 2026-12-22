"""Conservative soft handle-return envelope; never a collision exemption."""
from copy import copy
import torch
from gr00t.rl.robot_control.motion_math import _axis_angle_quat,_quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

WITHDRAWAL_CLEARANCE_M=.020
MAX_RETURN_POSES=9


def return_cover(angle,radius):
    """Angle samples and a proved chord bound between every adjacent pair.

    Every handle point has hinge radius <= radius. Nearest angle sample is at
    most half an interval away, hence its displacement <=2R sin(interval/4).
    Subtracting this bound from sample distances cannot hide an intervening
    incursion. Extra angular samples are capped; the bound remains valid.
    """
    intervals=min(MAX_RETURN_POSES-1,max(1,int(torch.ceil((angle.abs()*radius).max()/WITHDRAWAL_CLEARANCE_M))))
    fractions=torch.linspace(0,1,intervals+1,device=angle.device,dtype=angle.dtype)
    slack=2*radius*torch.sin((angle.abs()/(4*intervals)).clamp_max(torch.pi/2))
    return fractions,slack


def handle_return_envelope(lever,fsm,state,rows):
    """Current-to-closed hinge range, independent of any recorded door motion."""
    if not all(hasattr(fsm,key) for key in ('hinge_world','hinge_axis_sign','hinge_idx')):
        return (),torch.zeros(len(rows),device=rows.device,dtype=torch.float64)
    angle=fsm.hinge_axis_sign[rows].double()*state['door_joint_position'][rows,fsm.hinge_idx].double()
    hinge=fsm.hinge_world[rows].double();pose=lever.pose[rows]
    local_radius=lever.points[rows].norm(dim=-1).amax(-1)
    radius=(pose[:,:2]-hinge[:,:2]).norm(dim=-1)+local_radius
    fractions,slack=return_cover(angle,radius)
    handle_index=getattr(fsm,'handle_joint_idx',None)
    if handle_index is not None:
        press=state['door_joint_position'][rows,handle_index].double()
        slack=slack+2*local_radius*torch.sin(press.abs().clamp_max(torch.pi)/2)
    if not bool((slack>1e-10).any()):return (),torch.zeros_like(angle)
    axis=torch.zeros((len(rows),3),device=rows.device,dtype=torch.float64);axis[:,2]=1
    targets=[]
    for fraction in fractions[1:]:
        undo=_axis_angle_quat(axis,-angle*fraction)
        target=copy(lever);target.pose=lever.pose.clone()
        target.pose[rows,:3]=hinge+_quat_rotate(undo,pose[:,:3]-hinge)
        target.pose[rows,3:7]=_quat_multiply(undo,pose[:,3:7])
        targets.append(target)
    return tuple(targets),slack
