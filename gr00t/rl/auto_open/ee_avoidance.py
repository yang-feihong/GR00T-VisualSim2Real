"""Cartesian avoidance references with a continuous joint-space feasibility witness.

Joint guides are proposal data only. The executor publishes these physical EE
references; their inverse and original geometry must be certified separately.
"""
from dataclasses import fields
import torch
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.robot_control.pose_planning import solve_pose_grid, validate_pose_path, PLANNING_POSITION_TOLERANCE_M


def realize(positions, orientations, roots, guide, lengths, initial, limits, dt):
    """Retain a whole continuous FK witness or solve the exact published grid."""
    from legged_gym.utils.ee_steady_inverse_gpu import (
        _orientation_error, _matrix_to_quaternion_wxyz, BatchedSteadyEeInverseResult)
    p=positions.float();q=orientations.float()
    active=torch.arange(p.shape[1],device=p.device)[None]<lengths[:,None]
    r=roots.double()
    if r.ndim==2:r=r[:,None].expand(-1,p.shape[1],-1)
    gp,gr,_=b2z1_gripper_pose_and_jacobian(r[...,:3].reshape(-1,3),r[...,[4,5,6,3]].reshape(-1,4),guide.double().reshape(-1,6))
    pe=gp.reshape_as(p)-p.double()
    oe=_orientation_error(q.double().reshape(-1,4),gr).reshape(*q.shape[:2],3)
    okay=(pe.norm(dim=-1)<=PLANNING_POSITION_TOLERANCE_M)&(oe.norm(dim=-1)<=1e-4)
    okay &= torch.isfinite(guide).all(-1)&(guide>=limits[:,0]).all(-1)&(guide<=limits[:,1]).all(-1)
    witness=(okay|~active).all(-1)
    inverse=BatchedSteadyEeInverseResult(gp.reshape_as(p),_matrix_to_quaternion_wxyz(gr).reshape_as(q),guide.double(),guide.double(),pe,oe,witness[:,None].expand_as(active))
    other=solve_pose_grid(p,q,r,initial,limits,query_mask=active&~witness[:,None],sample_seeds=guide)
    if other is not None:
        inverse=type(inverse)(**{f.name:torch.where(witness.reshape(len(witness),*([1]*(getattr(inverse,f.name).ndim-1))),getattr(inverse,f.name),getattr(other,f.name))for f in fields(inverse)})
    valid,detail=validate_pose_path(p,q,lengths,r,initial,limits,sample_seeds=guide,
        max_joint_step_rad=float(dt)+1e-5,start_residual_fade_m=.05,inverse_result=inverse)
    tick=torch.arange(p.shape[1],device=p.device)[None].minimum((lengths-1)[:,None])
    joints=inverse.arm_joint_positions.gather(1,tick[...,None].expand(-1,-1,6)).float()
    return p,q,joints,valid,detail


def fixed_base_guide(state, rows, guide, lengths, limits, dt, env, capacity):
    """Continue the inherited EE command; bound Cartesian reference increments."""
    from gr00t.rl.robot_control.ee_commands import ee_command_start,prepare_ee_command_path
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    roots=state['root_states'][rows].double()
    r=roots[:,None].expand(-1,guide.shape[1],-1)
    p,rotation,_=b2z1_gripper_pose_and_jacobian(r[...,:3].reshape(-1,3),r[...,[4,5,6,3]].reshape(-1,4),guide.double().reshape(-1,6))
    p=p.reshape(len(rows),-1,3);q=_matrix_to_quaternion_wxyz(rotation).reshape(len(rows),-1,4)
    start,start_q=ee_command_start(state,rows,env)
    original_p=torch.cat((start[:,None].double(),p.double()),1)
    original_q=torch.cat((start_q[:,None].double(),q.double()),1)
    original_q=original_q/original_q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    distance=(original_p[:,1:]-original_p[:,:-1]).norm(dim=-1)
    a,b=original_q[:,1:],original_q[:,:-1]
    chord=torch.minimum((a-b).norm(dim=-1),(a+b).norm(dim=-1))
    angle=4*torch.asin((chord/2).clamp(0,1))
    active=torch.arange(guide.shape[1],device=p.device)[None]<lengths[:,None]
    steps=torch.where(active,torch.maximum(distance/.003,angle/.025).ceil().clamp(1,capacity+1).long(),0)
    steps[:,0]=torch.where((distance[:,0]<=1e-12)&(angle[:,0]<=1e-12),0,steps[:,0])
    ends=steps.cumsum(1)
    p,q,L,within=prepare_ee_command_path(p,q,lengths,start,start_q,capacity=capacity)
    tick=torch.arange(capacity,device=p.device)[None].minimum((L-1)[:,None])
    segment=torch.searchsorted(ends.contiguous(),tick.contiguous(),right=False).clamp_max(guide.shape[1]-1)
    previous=torch.nn.functional.pad(ends[:,:-1],(1,0)).gather(1,segment)
    alpha=(tick-previous).double()/steps.gather(1,segment).clamp_min(1)
    initial=state['dof_pos'][rows][:,env.arm_joint_ids]
    joint_vertices=torch.cat((initial[:,None].to(guide),guide),1)
    a=joint_vertices.gather(1,segment[...,None].expand(-1,-1,6))
    b=joint_vertices.gather(1,(segment+1)[...,None].expand(-1,-1,6))
    seeds=torch.lerp(a,b,alpha[...,None].to(a))
    seeds[:,0]=initial.to(seeds)
    p,q,joints,valid,_=realize(p,q,roots,seeds,L,initial,limits,dt)
    return p,q,joints,L,valid&within
