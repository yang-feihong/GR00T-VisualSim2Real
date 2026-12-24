"""Bounded-frontier Cartesian lattice initialization shared by both tasks.

The original33x17 state grid and17 time layers are retained. Only numerical
proposal work is pruned: every layer preserves aperture/phase diversity and
then the cheapest remaining states. Full published-path certificates decide
admission; no beam predicate becomes a new acceptance rule.
"""
import torch
from .ee_gradient_route import QUERIES,nlerp
from .ee_route_initialization import field_values,object_penalty
from .route_progress import sample_progress
from .grasp_kinematics import endpoint_inverse
from .seed_material_selection import material_probe_rejections
from .jaw_transit_acceptance import jaw_transit_counts
from gr00t.rl.robot_control import motion_limits as rates


def frontier(cost,seconds,state,*,nz,na,width):
    """Return candidate slots, merging equal phase/Z/aperture states on GPU."""
    n,count=cost.shape;device=cost.device;states=2*nz*na
    # Stable ordering preserves duration and candidate order on exposure ties.
    order=seconds.argsort(dim=-1,stable=True)
    order=order.gather(1,cost.gather(1,order).argsort(dim=-1,stable=True))
    ordered_states=state.gather(1,order)
    rank=torch.arange(count,device=device)[None].expand(n,-1)
    first=torch.full((n,states),count,device=device,dtype=torch.long)
    first.scatter_reduce_(1,ordered_states,rank,reduce='amin',include_self=True)
    candidate=order.gather(1,first.clamp_max(count-1))
    value=cost.gather(1,candidate).masked_fill(first==count,torch.inf)
    elapsed=seconds.gather(1,candidate)
    # Keep one state for every aperture and opening/closing phase, plus the
    # globally best remaining states. This prevents a narrow cluster of cheap
    # low-opening seeds from erasing all alternate opening proposals.
    shape=(n,2,nz,na)
    grouped_value=value.reshape(shape).transpose(2,3)
    grouped_time=elapsed.reshape(shape).transpose(2,3)
    zorder=grouped_time.argsort(dim=-1,stable=True)
    zorder=zorder.gather(3,grouped_value.gather(3,zorder).argsort(dim=-1,stable=True))
    aperture=torch.arange(na,device=device)[None,None]
    phase=torch.arange(2,device=device)[None,:,None]
    diverse=(phase*nz*na+zorder[...,0]*na+aperture).reshape(n,-1)
    best=elapsed.argsort(dim=-1,stable=True)
    best=best.gather(1,value.gather(1,best).argsort(dim=-1,stable=True))[:,:width]
    proposals=torch.cat((diverse,best),-1)
    slots=torch.arange(proposals.shape[1],device=device)[None].expand(n,-1)
    first_proposal=torch.full((n,states),proposals.shape[1],device=device,dtype=torch.long)
    first_proposal.scatter_reduce_(1,proposals,slots,reduce='amin',include_self=True)
    unique=first_proposal.gather(1,proposals)==slots
    usable=unique&torch.isfinite(value.gather(1,proposals))
    compact=(~usable).long().argsort(dim=-1,stable=True)[:,:width]
    chosen=proposals.gather(1,compact)
    return candidate.gather(1,chosen)


@torch.no_grad()
def lattice_seed(field,model,lever,rows,start,start_q,end,end_q,initial,opened,closed,
                 roots,first,last,limits):
    n=len(start);device=start.device;dtype=start.dtype
    nz,na,nt,width=33,17,17,48;count=nz*na
    batch=torch.arange(n,device=device)
    corners=torch.cat((model.fixed_box_corners.reshape(-1,3),
        model.moving_box_corners.reshape(-1,3)+model.pivot),0)
    span=(corners.amax(0)-corners.amin(0)).norm().clamp_min(.02)
    zunit=torch.linspace(-1,1,nz,device=device,dtype=dtype)
    offsets=span*zunit*zunit.abs()
    dz=offsets[:,None].expand(nz,na).reshape(-1)
    angle=(opened[:,None]*torch.linspace(0,1,na,device=device,dtype=dtype)[None])
    angle=angle[:,None].expand(-1,nz,-1).reshape(n,count)
    rise=dz.abs()[None]/rates.EE_TRANSLATION_SPEED_M_S
    turn=(angle-initial[:,None]).abs()/rates.GRIPPER_COMMAND_MAX_SPEED_RAD_S
    duration=torch.maximum(rise,turn).clamp_min(1e-6)
    release_p=start[:,None].expand(-1,count,-1).clone();release_p[...,2]+=dz
    node_gap=field_values(field,release_p,start_q[:,None].expand(-1,count,-1),angle,
        batch[:,None].expand_as(angle))
    free=node_gap[...,field.target_object]>0
    eligible=free|~free.any(-1,keepdim=True)

    def prefix(u):
        time=duration[...,None]*u
        zp=torch.stack(((time/rise[...,None].clamp_min(1e-9)).clamp_max(1),u.expand(n,count,-1)),2)
        ap=torch.stack(((time/turn[...,None].clamp_min(1e-9)).clamp_max(1),u.expand(n,count,-1)),2)
        pp=start[:,None,None,None].expand(-1,count,2,len(u),-1).clone()
        pp[...,2]+=dz[None,:,None,None]*zp
        aa=initial[:,None,None,None]+(angle-initial[:,None])[...,None,None]*ap
        return pp,aa

    midpoint=(torch.arange(9,device=device,dtype=dtype)+.5)/9
    pp,aa=prefix(midpoint)
    gap=field_values(field,pp,start_q[:,None,None,None].expand(-1,count,2,9,-1),aa,
        batch[:,None,None,None].expand_as(aa))
    scores=object_penalty(gap,aa).mean(-1)*duration[...,None]
    dense_p,dense_a=prefix(torch.linspace(0,1,65,device=device,dtype=dtype))
    witnessed_bad=material_probe_rejections(model,lever,rows,dense_p,dense_a,start_q)
    safe_scores=scores.masked_fill(witnessed_bad,torch.inf)
    # An all-unsafe initializer row remains a numerical proposal for the
    # optimizer. It never obtains any exemption from the final material guard.
    no_unknown=~torch.isfinite(safe_scores).flatten(1).any(-1)
    safe_scores=torch.where(no_unknown[:,None,None],scores,safe_scores)
    prefix_score,mode=safe_scores.min(-1)
    start_open=eligible&(angle<=initial[:,None])
    start_close=eligible&(angle>=initial[:,None])
    initial_cost=torch.stack((prefix_score.masked_fill(~start_open,torch.inf),
                              prefix_score.masked_fill(~start_close,torch.inf)),1).flatten(1)
    initial_time=duration[:,None].expand(-1,2,-1).flatten(1)
    initial_state=torch.arange(2*count,device=device)[None].expand(n,-1)
    chosen=frontier(initial_cost,initial_time,initial_state,nz=nz,na=na,width=width)
    state=initial_state.gather(1,chosen)
    origin=state%count
    origin_mode=mode.gather(1,origin)
    base_state=state.clone();base_mode=origin_mode.clone()
    base_cost=initial_cost.gather(1,chosen)
    base_elapsed=initial_time.gather(1,chosen)
    s=torch.linspace(0,1,nt,device=device,dtype=dtype).square()
    q=nlerp(start_q[:,None],end_q[:,None],s[None].pow(4))
    q[:,0],q[:,-1]=start_q,end_q
    def search(entry_cost):
        state=base_state.clone()
        origin_mode=base_mode.clone()
        cost=entry_cost.clone()
        elapsed=base_elapsed.clone()
        history=origin[...,None]
        current_p=release_p[batch[:,None],origin]
        current_a=angle.gather(1,origin)
        current_penalty=object_penalty(node_gap,angle).gather(1,origin)
        shifts=torch.tensor([[z,a]for z in (-1,0,1)for a in(-1,0,1)],device=device)
        candidate_phase=torch.arange(2,device=device)[None,:,None,None]
        phase_restoration=torch.zeros(n,device=device,dtype=torch.long)
        for tick in range(nt-1):
            index=state%count
            z=index//na;aindex=index%na
            next_z=z[...,None]+shifts[None,None,:,0]
            next_aindex=aindex[...,None]+shifts[None,None,:,1]
            inside=(next_z>=0)&(next_z<nz)&(next_aindex>=0)&(next_aindex<na)
            next_index=next_z.clamp(0,nz-1)*na+next_aindex.clamp(0,na-1)
            np=torch.lerp(start[:,None,None],end[:,None,None],s[tick+1]).expand(-1,width,9,-1).clone()
            np[...,2]+=dz[next_index]
            na_value=angle[batch[:,None,None],next_index]
            if tick==nt-2:
                np=end[:,None,None].expand_as(np)
                na_value=closed[:,None,None].expand_as(na_value)
            nq=q[:,tick+1,None,None].expand(-1,width,9,-1)
            ng=field_values(field,np,nq,na_value,batch[:,None,None].expand_as(na_value))
            node_penalty=object_penalty(ng,na_value)
            mp=(current_p[:,:,None]+np)*.5
            ma=(current_a[...,None]+na_value)*.5
            mq=nlerp(q[:,tick],q[:,tick+1],q.new_full((n,),.5))[:,None,None].expand_as(nq)
            mg=field_values(field,mp,mq,ma,batch[:,None,None].expand_as(ma))
            mid_penalty=object_penalty(mg,ma)
            travel=(np-current_p[:,:,None]).norm(dim=-1)/rates.EE_TRANSLATION_SPEED_M_S
            first_q=q[:,tick]/q[:,tick].norm(dim=-1,keepdim=True).clamp_min(1e-12)
            second_q=q[:,tick+1]/q[:,tick+1].norm(dim=-1,keepdim=True).clamp_min(1e-12)
            chord=torch.minimum((first_q-second_q).norm(dim=-1),(first_q+second_q).norm(dim=-1))
            rotate_time=4*(chord/2).clamp_max(1).asin()/(rates.EE_ROTATION_STEP_RAD/.02)
            seconds=torch.maximum(travel,torch.maximum(rotate_time[:,None,None],
                (na_value-current_a[...,None]).abs()/rates.GRIPPER_COMMAND_MAX_SPEED_RAD_S))
            exposure=(current_penalty[...,None]*.25+mid_penalty*.5+node_penalty*.25)*seconds
            opening=(current_a[...,None]>=na_value)&((state//count)==0)[...,None]&inside
            closing=(current_a[...,None]<=na_value)&inside
            values=(cost[:,:,None]+exposure)[:,None].expand(-1,2,-1,-1)
            values=values.masked_fill(~torch.stack((opening,closing),1),torch.inf)
            # The existing phase constraint requires contact-free handle transit.
            # Enforce it on numerical graph proposals, instead of allowing a short
            # forbidden recontact to compensate for extra permissible prefix time.
            # If no clear proposal exists, retain the relaxed numerical frontier
            # for feasibility restoration; final acceptance is never relaxed.
            clear=(ng[...,field.target_object]>0)&(mg[...,field.target_object]>0)
            preferred=values.masked_fill(~clear[:,None],torch.inf)
            restoring=~torch.isfinite(preferred).flatten(1).any(-1)
            phase_restoration+=restoring.long()
            values=torch.where(restoring[:,None,None,None],values,preferred)
            times=(elapsed[:,:,None]+seconds)[:,None].expand_as(values)
            next_state=next_index[:,None]+candidate_phase*count
            chosen=frontier(values.flatten(1),times.flatten(1),next_state.flatten(1),
                nz=nz,na=na,width=width)
            parent=(chosen%(width*9))//9
            edge=chosen%9
            cost=values.flatten(1).gather(1,chosen)
            elapsed=times.flatten(1).gather(1,chosen)
            state=next_state.flatten(1).gather(1,chosen)
            history=history.gather(1,parent[...,None].expand(-1,-1,history.shape[-1]))
            history=torch.cat((history,(state%count)[...,None]),-1)
            origin_mode=origin_mode.gather(1,parent)
            current_p=np[batch[:,None],parent,edge]
            current_a=na_value[batch[:,None],parent,edge]
            current_penalty=node_penalty[batch[:,None],parent,edge]
        order=elapsed.argsort(dim=-1,stable=True)
        order=order.gather(1,cost.gather(1,order).argsort(dim=-1,stable=True))
        at=order[:,0]
        selected=history[batch,at]
        selected_mode=origin_mode[batch,at]
        total_time=elapsed[batch,at]
        return selected,selected_mode,total_time,cost[batch,at],phase_restoration

    selected,selected_mode,total_time,selected_cost,phase_restoration=search(base_cost)
    source_index=selected[:,0]
    def full_counts(owners,index,mode):
        shape=index.shape
        owners=owners.reshape(-1);index=index.reshape(-1);mode=mode.reshape(-1)
        values=jaw_transit_counts(model,lever,rows[owners],dense_p[owners,index,mode],
            start_q[owners,None].expand(-1,65,-1),dense_a[owners,index,mode],
            torch.full_like(owners,65))
        return values.reshape(*shape,2)
    selected_counts=full_counts(batch,source_index,selected_mode)
    full_checked=torch.ones(n,device=device,dtype=torch.long)
    numerical_fallback=selected_counts.sum(-1)>0
    retry=torch.where(numerical_fallback&~no_unknown)[0]
    safe_count=(~numerical_fallback).long()
    if len(retry):
        owners=retry[:,None].expand(-1,width)
        full=full_counts(owners,origin[retry],base_mode[retry])
        safe=full.sum(-1)==0
        safe_count[retry]=safe.sum(-1)
        full_checked[retry]+=width
        found=(safe&torch.isfinite(base_cost[retry])).any(-1)
        trial=base_cost.clone()
        trial[retry]=base_cost[retry].masked_fill(~safe&found[:,None],torch.inf)
        selected,selected_mode,total_time,selected_cost,phase_restoration=search(trial)
        source_index=selected[:,0]
        matches=(origin[retry]==source_index[retry,None])&(base_mode[retry]==selected_mode[retry,None])
        slot=matches.long().argmax(-1)
        selected_counts[retry]=full[torch.arange(len(retry),device=device),slot]
        numerical_fallback[retry]=~found
    out_p=torch.lerp(start[:,None],end[:,None],s[None,:,None]).clone()
    out_p[...,2]+=dz[selected]
    out_p[:,-1]=end
    out_a=angle.gather(1,selected);out_a[:,-1]=closed
    grid=torch.linspace(0,1,QUERIES,device=device,dtype=dtype)[None].expand(n,-1)
    out_p=sample_progress(out_p,grid);out_q=sample_progress(q,grid,quaternion=True)
    out_a=sample_progress(out_a[...,None],grid)[...,0]
    rp=release_p[batch,source_index];ra=angle[batch,source_index]
    release_ok,_=endpoint_inverse(rp,start_q,roots,first,limits)
    prefix_seconds=duration[batch,source_index]
    fraction=(prefix_seconds/total_time.clamp_min(1e-6)*(QUERIES-1)).round().clamp(1,QUERIES-2)/(QUERIES-1)
    before=(grid/fraction[:,None]).clamp_max(1)
    after=((grid-fraction[:,None])/(1-fraction[:,None])).clamp(0,1)
    time=prefix_seconds[:,None]*before
    zp=(time/rise.expand(n,-1)[batch,source_index,None].clamp_min(1e-9)).clamp_max(1)
    ap=(time/turn[batch,source_index,None].clamp_min(1e-9)).clamp_max(1)
    sync=selected_mode.bool()
    zp=torch.where(sync[:,None],before,zp);ap=torch.where(sync[:,None],before,ap)
    result_p=out_p.clone()
    result_p[...,2]=torch.where(grid<=fraction[:,None],
        start[:,2,None]+(rp[:,2]-start[:,2])[:,None]*zp,sample_progress(out_p,after)[...,2])
    result_a=torch.where(grid<=fraction[:,None],initial[:,None]+(ra-initial)[:,None]*ap,
        sample_progress(out_a[...,None],after)[...,0])
    result_p[:,0],result_p[:,-1]=start,end
    out_q[:,0],out_q[:,-1]=start_q,end_q
    result_a[:,0],result_a[:,-1]=initial,closed
    # Numerical inverse seed only; reference continuation replaces this.
    witness=first[:,None].expand(-1,QUERIES,-1).clone()
    witness[:,-1]=last
    metrics=dict(release_ik=release_ok,release_z_probe_m=rp[:,2]-start[:,2],
        release_aperture_probe_rad=ra,release_prefix_seconds=prefix_seconds,
        release_coordinated_initial_channels=sync,lattice_states=count,lattice_layers=nt,
        lattice_frontier=width,lattice_phase_restoration_layers=phase_restoration,lattice_total_seconds=total_time,lattice_exposure=selected_cost,
        initial_material_subset_rejections=witnessed_bad.sum((-1,-2)),
        initial_material_full_safe_states=safe_count,initial_material_full_candidates_checked=full_checked,
        initial_material_selected_transits=selected_counts,initial_material_no_safe_fallback=numerical_fallback)
    return result_p,out_q,result_a,witness,fraction,metrics
