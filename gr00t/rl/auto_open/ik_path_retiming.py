"""Time-scale a confirmed continuous inverse on the published Cartesian path.

The same old 3rad/s-derived certificate remains authoritative. This is rate
allocation, not a joint-interpolated motion or a new trajectory admission gate.
Uncertain/different inverse branches do not obtain arbitrarily long timings.
"""
import torch
from gr00t.rl.robot_control.pose_planning import solve_pose_grid,validate_pose_path
from gr00t.rl.robot_control.planning_geometry import _slerp
from gr00t.rl.robot_control.precision import published_tensor


def _warp(p,q,a,length,seconds):
    n,width=p.shape[:2];rows=torch.arange(n,device=p.device)
    clock=torch.cat((seconds[:,:1]*0,seconds.cumsum(-1)),1)
    count=clock[:,-1].ceil().long()+1
    time=torch.minimum(torch.arange(width,device=p.device)[None].expand(n,-1),clock[:,-1:]).contiguous()
    index=torch.searchsorted(clock.contiguous(),time,right=True).sub(1).clamp(0,width-2)
    denominator=seconds.gather(1,index).clamp_min(1e-12)
    fraction=((time-clock.gather(1,index))/denominator).clamp(0,1)
    owner=rows[:,None]
    pp=torch.lerp(p[owner,index],p[owner,index+1],fraction[...,None])
    first,second=q[owner,index],q[owner,index+1]
    if torch.is_grad_enabled() and (first.requires_grad or second.requires_grad):
        exact=_slerp(first.detach(),second.detach(),fraction)
        second=torch.where((first*second).sum(-1,keepdim=True)<0,-second,second)
        live=torch.lerp(first,second,fraction[...,None])
        live=live/live.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        qq=exact+(live-live.detach())
    else:qq=_slerp(first,second,fraction)
    qq=torch.where((fraction==0)[...,None],first,qq)
    qq=torch.where((fraction==1)[...,None],second,qq)
    aa=torch.lerp(a[owner,index],a[owner,index+1],fraction)
    last=(length-1).clamp(0,width-1)
    terminal=time==clock[:,-1:]
    pp=torch.where(terminal[...,None],p[rows,last,None],pp)
    qq=torch.where(terminal[...,None],q[rows,last,None],qq)
    aa=torch.where(terminal,a[rows,last,None],aa)
    pp[:,0],qq[:,0],aa[:,0]=p[:,0],q[:,0],a[:,0]
    return published_tensor(pp),published_tensor(qq),published_tensor(aa),count


def retime_continuous_inverse(guide,p,q,a,length,*,dt):
    owners=torch.arange(len(p),device=p.device)
    # Two fixed numerical corrections handle the curvature between command
    # samples. No wall-clock stopping or additional objective evaluations.
    for _ in range(2):
        active=torch.arange(p.shape[1],device=p.device)[None]<length[:,None]
        with torch.no_grad():
            seeds=guide.inverse_seeds(p.detach(),length,owners,q=q.detach())
            inverse=solve_pose_grid(p.detach(),q.detach(),guide.roots,guide.joints,
                guide.limits,sample_seeds=seeds,query_mask=active)
            joints=inverse.arm_joint_positions
            previous=torch.cat((joints[:,:1],joints[:,:-1]),1)
            continuation=solve_pose_grid(p.detach(),q.detach(),guide.roots,guide.joints,
                guide.limits,sample_seeds=previous,query_mask=active)
            options=dict(start_residual_fade_m=.05,
                terminal_residual_fade_m=.05 if getattr(guide,'terminal_residual_fade',False)else None)
            pose_ok,_=validate_pose_path(p.detach(),q.detach(),length,guide.roots,
                guide.joints,guide.limits,inverse_result=inverse,**options)
            transported_ok,_=validate_pose_path(p.detach(),q.detach(),length,guide.roots,
                guide.joints,guide.limits,inverse_result=continuation,**options)
            same=((joints-continuation.arm_joint_positions).abs().amax(-1)<=3*dt+1e-7)|~active
            stable=pose_ok&transported_ok&same.all(-1)
            delta=(joints[:,1:]-joints[:,:-1]).abs().amax(-1)
            intervals=active[:,1:]&active[:,:-1]
            # The small reserve affects numerical clock proposals only. Final
            # checking still uses exactly the original threshold, never this
            # reserve. Already compliant intervals are not slowed.
            stretch=torch.where(delta>3*dt+1e-7,delta/(.95*3*dt),1.)
            stretch=torch.where(stable[:,None]&intervals,stretch,1.)
            ticks=torch.where(intervals,stretch,0.)
            changed=stable&((stretch>1)&intervals).any(-1)
        warped=_warp(p,q,a,length,ticks)
        p,q,a=(torch.where(changed[:,None,None]if value.ndim==3 else changed[:,None],new,value)
               for value,new in zip((p,q,a),warped[:3]))
        length=torch.where(changed,warped[3],length)
    return p,q,a,length
