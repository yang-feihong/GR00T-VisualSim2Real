"""Batched geometric initialization of the shared fixed-endpoint search.

Candidates are geometry/IK probes, not independently optimized trajectories.
No candidate prescribes the optimizer's release height, aperture, or duration.
"""
import torch
from .ee_gradient_route import nlerp,QUERIES
from .gripper_soft_region import GripperObjectSoftRegions,MAX_RED_QUERY_CELLS
from .gripper_soft_objective import distance_penalty
from .grasp_kinematics import endpoint_inverse
from gr00t.rl.robot_control import motion_limits


def field_values(field,p,q,a,owner):
    shape=a.shape;p=p.reshape(-1,3);q=q.reshape(-1,4);a=a.reshape(-1)
    owner=owner.reshape(-1);values=[]
    block=max(1,min(512,MAX_RED_QUERY_CELLS//field.cover.points.shape[-2]))
    for begin in range(0,len(p),block):
        stop=begin+block;ix=owner[begin:stop]
        values.append(field.select(ix).distance(p[begin:stop,None],q[begin:stop,None],
                                                 a[begin:stop,None])[:,0].to(p))
    values=torch.cat(values)
    return values.reshape(*shape,*values.shape[1:])


def object_penalty(gap,aperture):
    value=distance_penalty(gap)
    return value.sum(-1) if gap.ndim>aperture.ndim else value


def fk_curve(roots,first,last,start,start_q,end,end_q):
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    from gr00t.rl.robot_control.ee_commands import inherit_ee_path_start
    u=torch.linspace(0,1,QUERIES,device=start.device,dtype=start.dtype)
    joints=torch.lerp(first[:,None],last[:,None],u[None,:,None])
    body=roots[:,None].expand(-1,QUERIES,-1).reshape(-1,13)
    p,r,_=b2z1_gripper_pose_and_jacobian(body[:,:3],body[:,[4,5,6,3]],joints.reshape(-1,6))
    p=p.reshape(len(start),QUERIES,3);q=_matrix_to_quaternion_wxyz(r).reshape(len(start),QUERIES,4)
    p,q=inherit_ee_path_start(p,q,start,start_q,torch.ones(len(start),device=start.device,dtype=torch.bool))
    p[:,-1],q[:,-1]=end,end_q
    return p,q,joints


def aperture_seed(field,p,q,initial,opened,closed):
    n,t=p.shape[:2];grid=opened[:,None]*torch.linspace(0,1,17,device=p.device)[None]
    a=grid[:,None].expand(-1,t,-1).clone()
    a[:,0]=initial[:,None];a[:,-1]=closed[:,None]
    owner=torch.arange(n,device=p.device)[:,None,None].expand_as(a)
    gap=field_values(field,p[:,:,None].expand(-1,-1,17,-1),q[:,:,None].expand(-1,-1,17,-1),a,owner)
    costs=object_penalty(gap,a)
    # Optimize contact exposure on the rate-bounded outgoing clock. Pointwise
    # clearance greedily opens farther to save a tiny proximity cost while
    # extending panel contact by whole control ticks. The finite DAG includes
    # exactly the required single-open-then-close aperture histories.
    travel=(p[:,1:]-p[:,:-1]).norm(dim=-1)/motion_limits.EE_TRANSLATION_SPEED_M_S
    unit=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    chord=torch.minimum((unit[:,1:]-unit[:,:-1]).norm(dim=-1),(unit[:,1:]+unit[:,:-1]).norm(dim=-1))
    rotation=4*(chord/2).clamp_max(1).asin()/(motion_limits.EE_ROTATION_STEP_RAD/.02)
    spatial=torch.maximum(travel,rotation)
    value=p.new_full((n,2,17),torch.inf);value[:,0]=0
    parents=[];owner=torch.arange(n,device=p.device)
    for tick in range(1,t):
        before,after=a[:,tick-1,:,None],a[:,tick,None,:]
        seconds=torch.maximum(spatial[:,tick-1,None,None],
            (after-before).abs()/motion_limits.GRIPPER_COMMAND_MAX_SPEED_RAD_S)
        exposure=(costs[:,tick-1,:,None]+costs[:,tick,None,:])*.5*seconds
        transition=exposure*1500+seconds*.03+after.abs()*1e-8
        opening=(value[:,0,:,None]+transition).masked_fill(before<after,torch.inf)
        closing=(value[:,:,:,None]+transition[:,None]).masked_fill((before>after)[:,None],torch.inf).flatten(1,2)
        op,oi=opening.min(1);cl,ci=closing.min(1)
        value=torch.stack((op,cl),1);parents.append(torch.stack((oi,ci),1))
    flat=value.flatten(1).argmin(-1);phase=flat//17;index=flat%17
    nodes=[index]
    for parent in reversed(parents):
        previous=parent[owner,phase,nodes[-1]]
        phase=torch.where(phase==1,previous//17,0);nodes.append(previous%17)
    selected=torch.stack(nodes[::-1],-1)
    return a.gather(-1,selected[...,None])[...,0]


@torch.no_grad()
def initialize_route(model,scene,lever,rows,start,start_q,end,end_q,initial,opened,closed,
                     roots,joints,limits,*,release):
    n=len(start);device=start.device
    first_ok,first=endpoint_inverse(start,start_q,roots,joints,limits)
    end_ok,last=endpoint_inverse(end,end_q,roots,first,limits)
    field=GripperObjectSoftRegions(model,scene,rows,None,lever=lever)
    if not release:
        p,q,witness=fk_curve(roots,first,last,start,start_q,end,end_q)
        a=aperture_seed(field,p,q,initial,opened,closed)
        return p,q,a,witness,first,start.new_zeros(n),dict(start_ik=first_ok,end_ik=end_ok)

    from .ee_route_lattice import lattice_seed
    p,q,a,witness,fraction,metrics=lattice_seed(field,model,start,start_q,end,end_q,
        initial,opened,closed,roots,first,last,limits)
    metrics.update(start_ik=first_ok,end_ik=end_ok)
    return p,q,a,witness,first,fraction,metrics
