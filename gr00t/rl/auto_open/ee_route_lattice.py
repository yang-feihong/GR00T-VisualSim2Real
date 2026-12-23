"""A geometric Z/aperture lattice for fixed-endpoint route initialization.

Only initial reference values are selected here. The shared continuous joint
optimizer and its original whole-path acceptance remain authoritative.
"""
import torch
from .ee_gradient_route import QUERIES,nlerp
from .ee_route_initialization import field_values,object_penalty
from .route_progress import sample_progress
from .grasp_kinematics import endpoint_inverse
from gr00t.rl.robot_control import motion_limits as rates


def _choose(cost,seconds,parent):
    best=cost.amin(-1,keepdim=True)
    tied=cost==best
    elapsed=seconds.masked_fill(~tied,torch.inf)
    ix=elapsed.argmin(-1)
    return best[...,0],elapsed.gather(-1,ix[...,None])[...,0],parent.gather(-1,ix[...,None])[...,0]


@torch.no_grad()
def lattice_seed(field,model,start,start_q,end,end_q,initial,opened,closed,
                 roots,first,last,limits):
    n=len(start);device=start.device;dtype=start.dtype
    nz,na,nt=33,17,17;count=nz*na
    corners=torch.cat((model.fixed_box_corners.reshape(-1,3),
        model.moving_box_corners.reshape(-1,3)+model.pivot),0)
    span=(corners.amax(0)-corners.amin(0)).norm().clamp_min(.02)
    zunit=torch.linspace(-1,1,nz,device=device,dtype=dtype)
    offsets=span*zunit*zunit.abs()
    angle_grid=opened[:,None]*torch.linspace(0,1,na,device=device,dtype=dtype)[None]
    dz=offsets[:,None].expand(nz,na).reshape(-1)
    angle=angle_grid[:,None].expand(-1,nz,-1).reshape(n,count)
    s=torch.linspace(0,1,nt,device=device,dtype=dtype).square()
    p=torch.lerp(start[:,None,None],end[:,None,None],s[None,:,None,None]).expand(-1,-1,count,-1).clone()
    p[...,2]+=dz[None,None]
    p[:,-1]=end[:,None]
    q=nlerp(start_q[:,None],end_q[:,None],s[None].pow(4))
    q[:,0],q[:,-1]=start_q,end_q
    a=angle[:,None].expand(-1,nt,-1).clone();a[:,-1]=closed[:,None]
    owner=torch.arange(n,device=device)[:,None,None].expand_as(a)
    gap=field_values(field,p,q[:,:,None].expand(-1,-1,count,-1),a,owner)
    penalty=object_penalty(gap,a)

    # Both independent channel saturation and simultaneous arrival are
    # scored; neither imposes a vertical direction, aperture or release time.
    rise=dz.abs()[None]/rates.EE_TRANSLATION_SPEED_M_S
    turn=(angle-initial[:,None]).abs()/rates.GRIPPER_COMMAND_MAX_SPEED_RAD_S
    duration=torch.maximum(rise,turn).clamp_min(1e-6)
    u=(torch.arange(9,device=device,dtype=dtype)+.5)/9
    time=duration[...,None]*u
    zp=torch.cat(((time/rise[...,None].clamp_min(1e-9)).clamp_max(1),u.expand(n,count,-1)),-1)
    ap=torch.cat(((time/turn[...,None].clamp_min(1e-9)).clamp_max(1),u.expand(n,count,-1)),-1)
    pp=start[:,None,None].expand(-1,count,18,-1).clone();pp[...,2]+=dz[None,:,None]*zp
    aa=initial[:,None,None]+(angle-initial[:,None])[...,None]*ap
    prefix_gap=field_values(field,pp,start_q[:,None,None].expand(-1,count,18,-1),aa,
        torch.arange(n,device=device)[:,None,None].expand_as(aa))
    prefix_scores=object_penalty(prefix_gap,aa).reshape(n,count,2,9).mean(-1)*duration[...,None]
    prefix_score,mode=prefix_scores.min(-1)
    free=gap[:,0,:,field.target_object]>0
    eligible=free|~free.any(-1,keepdim=True)

    # Local grid neighbors are a numerical proposal stencil, never a hard
    # constraint on the continuous optimizer or on accepted trajectories.
    zindex=torch.arange(nz,device=device)[:,None].expand(nz,na).reshape(-1)
    aindex=torch.arange(na,device=device)[None].expand(nz,na).reshape(-1)
    shifts=torch.tensor([[z,a] for z in (-1,0,1) for a in (-1,0,1)],device=device)
    source_z=zindex[:,None]+shifts[None,:,0]
    source_a=aindex[:,None]+shifts[None,:,1]
    valid=(source_z>=0)&(source_z<nz)&(source_a>=0)&(source_a<na)
    source=source_z.clamp(0,nz-1)*na+source_a.clamp(0,na-1)
    previous_p=p[:,:-1,:,None].expand(-1,-1,-1,9,-1)
    previous_p=torch.gather(previous_p,2,source[None,None,:,:,None].expand(n,nt-1,-1,-1,3))
    next_p=p[:,1:,:,None].expand(-1,-1,-1,9,-1)
    previous_a=torch.gather(a[:,:-1,:,None].expand(-1,-1,-1,9),2,source[None,None].expand(n,nt-1,-1,-1))
    next_a=a[:,1:,:,None].expand(-1,-1,-1,9)
    mid_p=(previous_p+next_p)*.5
    mid_q=nlerp(q[:,:-1],q[:,1:],q.new_full((n,nt-1),.5))
    mid_a=(previous_a+next_a)*.5
    mid_gap=field_values(field,mid_p,mid_q[:,:,None,None].expand(-1,-1,count,9,-1),mid_a,
        torch.arange(n,device=device)[:,None,None,None].expand_as(mid_a))
    mid_penalty=object_penalty(mid_gap,mid_a)
    previous_penalty=torch.gather(penalty[:,:-1,:,None].expand(-1,-1,-1,9),2,
        source[None,None].expand(n,nt-1,-1,-1))
    translation=(next_p-previous_p).norm(dim=-1)/rates.EE_TRANSLATION_SPEED_M_S
    unit=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    chord=torch.minimum((unit[:,1:]-unit[:,:-1]).norm(dim=-1),(unit[:,1:]+unit[:,:-1]).norm(dim=-1))
    rotation=4*(chord/2).clamp_max(1).asin()/(rates.EE_ROTATION_STEP_RAD/.02)
    seconds=torch.maximum(translation,torch.maximum(rotation[:,:,None,None],
        (next_a-previous_a).abs()/rates.GRIPPER_COMMAND_MAX_SPEED_RAD_S))
    exposure=(previous_penalty*.25+mid_penalty*.5+penalty[:,1:,:,None]*.25)*seconds
    opening=valid[None,None]&(previous_a>=next_a)
    closing=valid[None,None]&(previous_a<=next_a)
    value=start.new_full((n,2,count),torch.inf)
    elapsed=torch.full_like(value,torch.inf)
    first_open=eligible&(angle<=initial[:,None])
    first_close=eligible&(angle>=initial[:,None])
    value[:,0]=prefix_score.masked_fill(~first_open,torch.inf)
    value[:,1]=prefix_score.masked_fill(~first_close,torch.inf)
    elapsed[:,0]=duration.masked_fill(~first_open,torch.inf)
    elapsed[:,1]=duration.masked_fill(~first_close,torch.inf)
    parents=[]
    for tick in range(nt-1):
        prev=value[:,:,source];prev_time=elapsed[:,:,source]
        edge=exposure[:,tick];edge_time=seconds[:,tick]
        op=(prev[:,0]+edge).masked_fill(~opening[:,tick],torch.inf)
        optime=prev_time[:,0]+edge_time
        op_parent=source[None].expand(n,-1,-1)
        ov,ot,oi=_choose(op,optime,op_parent)
        cl=(prev+edge[:,None]).masked_fill(~closing[:,tick,None],torch.inf)
        cltime=prev_time+edge_time[:,None]
        clparent=(source[None,None]+torch.arange(2,device=device)[None,:,None,None]*count).expand(n,-1,-1,-1)
        cv,ct,ci=_choose(cl.permute(0,2,1,3).flatten(-2),
            cltime.permute(0,2,1,3).flatten(-2),clparent.permute(0,2,1,3).flatten(-2))
        value=torch.stack((ov,cv),1);elapsed=torch.stack((ot,ct),1)
        parents.append(torch.stack((oi,ci),1))
    final_cost=value.flatten(1);final_time=elapsed.flatten(1)
    _,total_time,at=_choose(final_cost,final_time,
        torch.arange(2*count,device=device)[None].expand(n,-1))
    nodes=[at%count];phase=at//count;batch=torch.arange(n,device=device)
    for parent in reversed(parents):
        at=parent[batch,phase,nodes[-1]];nodes.append(at%count);phase=at//count
    selected=torch.stack(nodes[::-1],-1)
    source_index=selected[:,0]
    release_p=p[batch,0,source_index];release_a=angle[batch,source_index]
    out_p=p.gather(2,selected[...,None,None].expand(-1,-1,1,3))[:,:,0]
    out_a=a.gather(2,selected[...,None])[...,0]
    grid=torch.linspace(0,1,QUERIES,device=device,dtype=dtype)[None].expand(n,-1)
    out_p=sample_progress(out_p,grid);out_q=sample_progress(q,grid,quaternion=True)
    out_a=sample_progress(out_a[...,None],grid)[...,0]
    release_ok,release_joints=endpoint_inverse(release_p,start_q,roots,first,limits)
    out_joints=torch.lerp(release_joints[:,None],last[:,None],grid[...,None])
    prefix_seconds=duration[batch,source_index]
    fraction=(prefix_seconds/total_time.clamp_min(1e-6)).clamp(0,1)
    fraction=(fraction*(QUERIES-1)).round().clamp(1,QUERIES-2)/(QUERIES-1)
    before=(grid/fraction[:,None].clamp_min(1e-9)).clamp_max(1)
    after=((grid-fraction[:,None])/(1-fraction[:,None]).clamp_min(1e-9)).clamp(0,1)
    prefix_time=prefix_seconds[:,None]*before
    zp=(prefix_time/rise.expand(n,-1)[batch,source_index,None].clamp_min(1e-9)).clamp_max(1)
    ap=(prefix_time/turn[batch,source_index,None].clamp_min(1e-9)).clamp_max(1)
    sync=mode[batch,source_index].bool()
    zp=torch.where(sync[:,None],before,zp);ap=torch.where(sync[:,None],before,ap)
    result_p=out_p.clone()
    result_p[...,2]=torch.where(grid<=fraction[:,None],
        start[:,2,None]+(release_p[:,2]-start[:,2])[:,None]*zp,sample_progress(out_p,after)[...,2])
    result_a=torch.where(grid<=fraction[:,None],initial[:,None]+(release_a-initial)[:,None]*ap,
                         sample_progress(out_a[...,None],after)[...,0])
    witness=torch.where((grid<=fraction[:,None])[...,None],
        torch.lerp(first[:,None],release_joints[:,None],before[...,None]),sample_progress(out_joints,after))
    result_p[:,0],result_p[:,-1]=start,end
    out_q[:,0],out_q[:,-1]=start_q,end_q
    result_a[:,0],result_a[:,-1]=initial,closed
    metrics=dict(release_ik=release_ok,release_z_probe_m=release_p[:,2]-start[:,2],
        release_aperture_probe_rad=release_a,release_prefix_seconds=prefix_seconds,
        release_coordinated_initial_channels=sync,lattice_exposure=final_cost.amin(-1),
        lattice_states=count,lattice_layers=nt,lattice_total_seconds=total_time)
    return result_p,out_q,result_a,witness,fraction,metrics
