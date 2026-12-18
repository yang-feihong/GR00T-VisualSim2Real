"""Continuous EE-reference recovery on the current arm branch, without a plan retry."""
import torch
from types import SimpleNamespace

RECOVERY_CAPACITY=256


def build_recovery(request, selected, positions, orientations, initial):
    import warp as wp
    from .approach_recovery_kernel import recover
    env=request.env;device=initial.device;n=len(selected);capacity=RECOVERY_CAPACITY
    roots=request.state['root_states'][selected].double().contiguous()
    q=initial.double().contiguous();p=positions.double().contiguous();orn=orientations.double().contiguous()
    limits=env.dof_pos_limits[env.arm_joint_ids].double().contiguous()
    speed=getattr(env,'teleop_arm_joint_speed_limits',torch.ones(6,device=device)).double().clamp_max(min(1.,getattr(env,'arm_joint_target_speed_limit',1.))).contiguous()
    config=getattr(getattr(env,'cfg',None),'goal_ee',None)
    damping=float(getattr(config,'ik_damping',.05));gain=float(getattr(config,'teleop_ik_orientation_gain',2.))
    pp=torch.zeros(n,capacity,3,device=device,dtype=torch.float64);qq=torch.zeros(n,capacity,4,device=device,dtype=torch.float64);jj=torch.zeros(n,capacity,6,device=device,dtype=torch.float64)
    lengths=torch.zeros(n,device=device,dtype=torch.int64);valid=torch.zeros(n,device=device,dtype=torch.bool)
    wp.launch(recover,dim=n,inputs=[wp.from_torch(x)for x in (roots,q,p,orn,limits,speed)]+[float(env.dt),damping,gain,capacity]+[wp.from_torch(x)for x in (pp,qq,jj,lengths,valid)],stream=wp.stream_from_torch(torch.cuda.current_stream(device)))
    end=(lengths-1).clamp_min(0);row=torch.arange(n,device=device);target_p=pp[row,end];target_q=qq[row,end];end_j=jj[row,end]
    width=len(request.q0);rec=SimpleNamespace(length=torch.ones(width,device=device,dtype=torch.long),valid=torch.ones(width,device=device,dtype=torch.bool),positions=pp.new_zeros(width,capacity,3),orientations=qq.new_zeros(width,capacity,4),commands=jj.new_zeros(width,capacity,6),target_p=pp.new_zeros(width,3),target_q=qq.new_zeros(width,4))
    rec.length[selected]=lengths;rec.valid[selected]=valid;rec.positions[selected]=pp;rec.orientations[selected]=qq;rec.commands[selected]=jj;rec.target_p[selected]=target_p;rec.target_q[selected]=target_q
    request.recovery=rec
    return end_j,valid


def prefix_extra(request, owners):
    rec=getattr(request,'recovery',None)
    return torch.zeros_like(owners) if rec is None else (rec.length[owners]-1).clamp_min(0)


def prepend(request, owners, poses, commands, lengths):
    extra=prefix_extra(request,owners)
    if not bool(extra.any()):return poses,commands,lengths
    new_lengths=lengths+extra;width=min(int(new_lengths.max()),request.capacity)
    tick=torch.arange(width,device=poses.device)[None].expand(len(owners),-1)
    main=(tick-extra[:,None]).clamp(0,poses.shape[1]-1);row=torch.arange(len(owners),device=poses.device)[:,None]
    p=poses[row,main];q=commands[row,main]
    prefix=tick<extra[:,None];j=request.recovery.commands[owners[:,None],tick.clamp_max(RECOVERY_CAPACITY-1)]
    p=torch.where(prefix[...,None],poses[:,:1],p);q=torch.where(prefix[...,None],j.to(q),q)
    return p,q,new_lengths


def main_grid(request, owners, value):
    extra=prefix_extra(request,owners);width=value.shape[1]
    index=(torch.arange(width,device=value.device)[None]+extra[:,None]).clamp_max(width-1)
    return value.gather(1,index[...,None].expand(-1,-1,value.shape[-1]))


def restore_grid(request,owners,main,prefix):
    extra=prefix_extra(request,owners);width=main.shape[1]
    tick=torch.arange(width,device=main.device)[None].expand(len(owners),-1)
    index=(tick-extra[:,None]).clamp_min(0)
    value=main.gather(1,index[...,None].expand(-1,-1,main.shape[-1]))
    if prefix is not None:
        owned=prefix[owners[:,None],tick.clamp_max(RECOVERY_CAPACITY-1)].to(value)
        value=torch.where((tick<extra[:,None])[...,None],owned,value)
    return value
