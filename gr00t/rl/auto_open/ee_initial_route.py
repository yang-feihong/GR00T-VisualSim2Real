"""One contact-directed EE curve, without a bank of route candidates."""
import torch
from gr00t.rl.robot_control.planning_geometry import _slerp,_quat_rotate
from .grasp_routes import retime_grasp_knots


def initial_grasp_route(start,start_q,end,end_q,initial,opened,closed,*,dt,capacity):
    """Hermite transit followed by a smooth, contact-plane capture segment.

    The wrist reaches the grasp orientation before capture. The final spatial
    tangent follows the grasp approach axis; the downward arch has zero slope
    at both ends. No alternative curves or collision decisions are made here.
    """
    if dt<=0 or capacity<2:
        raise ValueError('Positive timestep and at least two samples required')
    n=len(start)
    u=torch.linspace(0,1,65,device=start.device,dtype=start.dtype)[None].expand(n,-1)
    direction=_quat_rotate(end_q,start.new_tensor([1.,0.,0.]).expand(n,-1))
    normal=_quat_rotate(end_q,start.new_tensor([0.,0.,1.]).expand(n,-1))
    distance=(end-start).norm(dim=-1)
    tail=torch.minimum(distance*.5,torch.full_like(distance,.06))
    entry=end-tail[:,None]*direction
    f=(u/.65).clamp_max(1)
    delta=entry-start
    tangent=direction*torch.maximum(tail,delta.norm(dim=-1)*.5)[:,None]
    transit=((2*f**3-3*f**2+1)[...,None]*start[:,None]
        +(f**3-2*f**2+f)[...,None]*delta[:,None]
        +(-2*f**3+3*f**2)[...,None]*entry[:,None]
        +(f**3-f**2)[...,None]*tangent[:,None])
    c=((u-.65)/.35).clamp(0,1)
    capture=entry[:,None]+c[...,None]*(end-entry)[:,None]
    arch=torch.minimum(distance*.15,torch.full_like(distance,.012))
    capture-=arch[:,None,None]*torch.sin(torch.pi*c).square()[...,None]*normal[:,None]
    p=torch.where((u<=.65)[...,None],transit,capture)
    q=_slerp(start_q[:,None],end_q[:,None],f)
    p[:,0],p[:,-1]=start,end
    q[:,0],q[:,-1]=start_q,end_q
    return retime_grasp_knots(p,q,initial,opened,closed,dt=dt,capacity=capacity)
