"""Height-conditioned kinematics; no handle CAD or scene collision queries.

The datum is an abstract grasp point. Only the robot's clamp-to-TCP transform
is applied. Runtime fits that point to the real handle and checks collisions.
Route proposals, path IK and press/turn/return IK are shared with execution.
"""
from types import SimpleNamespace
import math
import torch
from gr00t.rl.auto_open.grasp_routes import ROUTE_OFFSETS, sample_grasp_route
from gr00t.rl.auto_open.joint_grasp_precheck import grasp_followup_inverse
from gr00t.rl.auto_open.grasp_kinematics import endpoint_inverse
from gr00t.rl.robot_control.pose_planning import (
    PosePlanningMixin, validate_pose_path,
)
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
from gr00t.rl.robot_control.precision import published_tensor


def _qualify_target(case, roots, joints, context, limits, *, dt=.02, capacity=1024):
    n,device=len(roots),roots.device
    def repeat(value):
        value=torch.as_tensor(value,dtype=roots.dtype,device=device)
        return value[None].expand(n,*value.shape)
    start,rotation,_=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],joints)
    start_q=_matrix_to_quaternion_wxyz(rotation)
    bodies=roots.new_zeros(n,2,13);bodies[...,3]=1;bodies[:,0,:3]=repeat(case['axle'])
    state=dict(root_states=roots,dof_pos=joints,door_body_state_w=bodies,
               door_joint_position=roots.new_zeros(n,1))
    planner=PosePlanningMixin();planner.arm_joint_ids=torch.arange(6,device=device);planner.joint_limits=limits
    fsm=SimpleNamespace(device=device,handle_body_idx=0,panel_body_idx=1,handle_joint_idx=0,
        handle_joint_axis_panel_local=repeat(case['press_axis']),hinge_world=repeat(case['hinge']),
        hinge_axis_sign=roots.new_ones(n),turn_gap_margin=roots.new_zeros(n),
        turn_gap_angle=roots.new_full((n,),case['hinge_angle']-math.radians(2)))
    count=context['quat'].shape[1]
    valid=torch.zeros(n,count,device=device,dtype=torch.bool)
    checked=torch.zeros_like(valid)
    endpoint_ok=torch.zeros_like(valid);followup_ok=torch.zeros_like(valid)
    for pitch in range(count):
        rows=torch.where(~valid.any(-1))[0]
        if not len(rows):break
        checked[rows,pitch]=True
        end=published_tensor(context['position'][:,pitch].expand(len(rows),-1))
        end_q=published_tensor(context['quat'][:,pitch].expand(len(rows),-1))
        reachable,seed=endpoint_inverse(end,end_q,roots[rows],joints[rows],limits)
        endpoint_ok[rows,pitch]=reachable
        local=torch.where(reachable)[0]
        if len(local):
            total,*_=grasp_followup_inverse(planner,fsm,state,rows[local],end[local],end_q[local],seed[local])
            reachable[local]&=total==0
        followup_ok[rows,pitch]=reachable
        for route in range(len(ROUTE_OFFSETS)):
            local=torch.where(reachable&~valid[rows,pitch])[0]
            if not len(local):break
            owners=rows[local]
            zero=roots.new_zeros(len(owners));opened=zero-math.pi/3
            p,q,_,length=sample_grasp_route(start[owners],start_q[owners],end[local],end_q[local],
                zero,opened,zero,route,dt=dt,capacity=capacity)
            fits=torch.where(length<=capacity)[0]
            if not len(fits):continue
            interior=torch.arange(capacity,device=device)[None]<(length[fits]-1)[:,None]
            okay,_=validate_pose_path(p[fits],q[fits],length[fits],roots[owners[fits]],joints[owners[fits]],
                limits,start_residual_fade_m=.05,deduplicate_requests=True,checked_mask=interior)
            valid[owners[fits],pitch]=okay
    return dict(valid=valid,joint_checked=checked,endpoint_reachable=endpoint_ok,followup_reachable=followup_ok)


def qualify(case, roots, joints, context, limits, *, dt=.02, capacity=1024):
    """Existence of one complete candidate/pitch/route, never all probes."""
    if 'candidate_positions' not in context:
        return _qualify_target(case,roots,joints,context,limits,dt=dt,capacity=capacity)
    n,count=len(roots),context['quat'].shape[1]
    valid=torch.zeros(n,count,device=roots.device,dtype=torch.bool)
    checked=torch.zeros_like(valid)
    selected=torch.full((n,count),-1,device=roots.device,dtype=torch.long)
    endpoint_ok=torch.zeros_like(valid);followup_ok=torch.zeros_like(valid)
    for pitch in range(count):
        for candidate,position in enumerate(context['candidate_positions']):
            rows=torch.where(~valid.any(-1))[0]
            if not len(rows):break
            checked[rows,pitch]=True
            variant=dict(position=position[pitch][None,None],
                quat=context['quat'][:,pitch:pitch+1])
            result=_qualify_target(case,roots[rows],joints[rows],variant,limits,
                dt=dt,capacity=capacity)
            endpoint_ok[rows,pitch]|=result.get('endpoint_reachable',result['valid'])[:,0]
            followup_ok[rows,pitch]|=result.get('followup_reachable',result['valid'])[:,0]
            good=rows[result['valid'][:,0]]
            valid[good,pitch]=True
            selected[good,pitch]=candidate
        if valid.any(-1).all():break
    return dict(valid=valid,joint_checked=checked,selected_candidate=selected,
                endpoint_reachable=endpoint_ok,followup_reachable=followup_ok)
