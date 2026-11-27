"""Existential certificates; unvisited candidates are UNKNOWN, never failures."""
from gr00t.rl.auto_open.gap_yaw_config import gap_ee_yaw_deg
import math
import numpy as np
import torch
from gr00t.rl.auto_open.gap_stance_reachability import fixed_height_suffix, fixed_height_depth_width_suffix
from gr00t.rl.auto_open.pull_insert_planning import unflipped_horizontal_orientation
from gr00t.rl.auto_open.pull_pry_planning import coupled_tip_pose
from gr00t.rl.robot_control.insertion_math import quat_rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.robot_control.pose_planning import solve_pose_grid, PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.robot_control.precision import planning_precision, published_tensor

@planning_precision
def evaluate_angle_field(roots,joints,limits,*,hinge,contact_zero,tip_local,depth_local,
                         roll_sign,hinge_sign,heights,angles_deg,yaw_deg,
                         reference,comfort_radius,inverse_solver=None,pose_filter=None,yaw_chunk=12,pose_adjuster=None):
    if angles_deg.ndim!=1 or not len(angles_deg) or not torch.isfinite(angles_deg).all() or not (angles_deg[1:]>angles_deg[:-1]).all() or abs(float(angles_deg[-1])-30.)>1e-9:
        raise ValueError('Ordered door-angle axis must end at30')
    n,h,a,y=len(roots),len(heights),len(angles_deg),len(yaw_deg)
    field=torch.zeros((n,h,a),device=roots.device,dtype=torch.bool)
    known=torch.zeros_like(field);witness=torch.full_like(field,-1,dtype=torch.long)
    active=torch.ones((n,h),device=roots.device,dtype=torch.bool)
    origin,ref,offset=reference
    yaw=yaw_deg[None].expand(n,-1)*math.pi/180
    if not torch.all(roll_sign == 1):
        raise ValueError('Only the canonical 0-degree jaw flip is supported')
    q=unflipped_horizontal_orientation(yaw,depth_local[:,None])
    # Prioritize a broad batch near typical inward headings, then exhaust ALL
    # remaining configured yaw samples if no witness was found. Same candidate set.
    sign=-int(hinge_sign[0].item())
    preferred=([-150,-180,-120,-90,-165,-135,-105,-175,-155,-145,-125,-115] if sign>0 else [60,90,30,120,150,-180,45,75,105,135,165,0])
    axis=yaw_deg.detach().cpu().tolist();order=[]
    for value in [v % 360. for v in preferred]+axis:
        if value in axis:
            index=axis.index(value)
            if index not in order:order.append(index)
    rank=torch.empty(y,device=roots.device,dtype=torch.long)
    rank[torch.as_tensor(order,device=roots.device)]=torch.arange(y,device=roots.device)
    previous=torch.full((n,h),-1,device=roots.device,dtype=torch.long)
    for ai in range(a-1,-1,-1):
        if not active.any():break
        known[:,:,ai]=active
        pending=active.clone()
        scores=rank[None,None].expand(n,h,-1).clone()+4
        scores.scatter_(2,previous.clamp_min(0)[:,:,None],torch.where(previous>=0,0,scores[:,:,0])[:,:,None])
        ordered=scores.argsort(-1)
        begin=0
        while begin<y:
            if not pending.any():break
            chunk=max(yaw_chunk,min(36,512//max(1,int(pending.sum()))))
            indices=ordered[:,:,begin:begin+chunk]
            begin+=indices.shape[-1]
            k=indices.shape[-1]
            qq=q[:,None].expand(-1,h,-1,-1).gather(2,indices[:,:,:,None].expand(-1,-1,-1,4))
            delta=hinge_sign[:,None,None]*angles_deg[ai]*math.pi/180
            p=coupled_tip_pose(contact_zero[:,None,None],tip_local[:,None,None],hinge[:,None,None],delta,qq)
            p=p.clone();p[...,2]=heights[None,:,None]
            p,qq=published_tensor(p),published_tensor(qq)
            if pose_adjuster is not None:
                p=published_tensor(pose_adjuster(p,qq,delta))
            local=quat_rotate(_quat_conjugate(ref)[:,None,None],p-origin[:,None,None])-offset[:,None,None]
            mask=pending[:,:,None] & (local[...,:2].norm(dim=-1)<=comfort_radius[:,None,None])
            if not mask.any():continue
            if pose_filter is not None:
                clear=pose_filter(p.reshape(n,h*k,3),qq.reshape(n,h*k,4))
                if clear.shape!=(n,h*k) or clear.dtype!=torch.bool:raise ValueError('Bad pose filter')
                mask &= clear.reshape(n,h,k)
            if not mask.any():continue
            inverse=solve_pose_grid(p.reshape(n,h*k,3),qq.reshape(n,h*k,4),roots,joints,limits,
                query_mask=mask.reshape(n,h*k),solver=inverse_solver,deduplicate_requests=True)
            if inverse is None:continue
            seed=inverse.arm_joint_positions
            within=((seed>=limits[:,0]).all(-1)&(seed<=limits[:,1]).all(-1))
            pe=inverse.position_error.norm(dim=-1);qe=inverse.orientation_error.norm(dim=-1)
            fits=(within&torch.isfinite(pe)&torch.isfinite(qe)&(pe<=PLANNING_POSITION_TOLERANCE_M)&(qe<=1e-4)).reshape(n,h,k)&mask
            found=fits.any(-1);first=indices.gather(-1,fits.long().argmax(-1)[:,:,None])[:,:,0]
            witness[:,:,ai]=torch.where(found,first,witness[:,:,ai]);field[:,:,ai]|=found
            previous=torch.where(found,first,previous)
            pending &= ~found
        # A failure at this angle disproves every earlier-start suffix for this
        # same fixed height/depth. Later suffixes retain their positive witnesses.
        active &= field[:,:,ai]
    suffix,valid,selected=fixed_height_suffix(field)
    return dict(angle_has_yaw=field,angle_evaluated=known,witness_yaw_index=witness,
        fixed_height_suffix=suffix,valid_by_start_angle=valid,selected_height_by_start_angle=selected)


def evaluate(base,reference,points,angles,model,clouds,parts,limits,heights,widths,depths,frame_config):
    device=limits.device;n=len(points);W,H,D,A=len(widths),len(heights),len(depths),len(angles)
    body=torch.stack([base.body_stance_clear(reference,points,model,limits,width_m=float(w),frame_config=frame_config) for w in widths],1)
    field=torch.zeros((n,W,H,D,A),device=device,dtype=torch.bool)
    known=torch.zeros_like(field);witness=torch.full_like(field,-1,dtype=torch.long)
    # Only the strongest suffix being feasible allows skipping all other fixed
    # (height,depth) candidates; otherwise exhaust pairs, preserving all starts.
    global_active=body.all(1)
    yaw_axis=torch.as_tensor(gap_ee_yaw_deg(reference['tangent_sign']),device=device,dtype=torch.float64)
    original=base.evaluate_angle_field;base.evaluate_angle_field=evaluate_angle_field
    try:
        for wi,width in enumerate(widths):
            active=global_active.clone()
            for di,depth in enumerate(depths):
                hi=0
                while hi<len(heights):
                    rows=torch.where(active)[0]
                    if not len(rows):break
                    # Pack more fixed-height candidates when few owners remain,
                    # keeping useful GPU batch size without revisiting solved owners.
                    end=min(len(heights),hi+max(1,128//len(rows)))
                    r=base.evaluate(reference,np.asarray(points)[rows.cpu().numpy()],angles,model,clouds,parts,limits,heights[hi:end],width_m=float(width),insertion_depth_m=float(depth),frame_config=frame_config)
                    field[rows,wi,hi:end,di]=r['angle_has_yaw']
                    known[rows,wi,hi:end,di]=r['angle_evaluated']
                    witness[rows,wi,hi:end,di]=r['witness_yaw_index']
                    # Existence is now proven for every suffix in this width.
                    active[rows[r['valid_by_start_angle'][:,0]]]=False
                    hi=end
                if not active.any():break
            width_valid=fixed_height_depth_width_suffix(field[:,wi:wi+1])['valid_by_start_angle']
            # If even the shortest suffix fails, this width rejects every start;
            # further widths cannot rescue the stance.
            global_active &= width_valid[:,-1]
            if not global_active.any():break
    finally:base.evaluate_angle_field=original
    result=fixed_height_depth_width_suffix(field)
    result.update(body_clear_by_width=body,angle_has_yaw=field,angle_evaluated=known,witness_yaw_index=witness,gripper_yaw_deg=yaw_axis)
    return result


def validate_certificates(d):
    field=d['angle_has_yaw'];known=d['angle_evaluated']
    if known.dtype!=np.bool_ or known.shape!=field.shape or (field&~known).any():raise ValueError('Invalid known/unknown mask')
    positive=np.logical_and.accumulate((field&known)[...,::-1],axis=-1)[...,::-1]
    negative=np.logical_or.accumulate((known&~field)[...,::-1],axis=-1)[...,::-1]
    accepts=positive.any(axis=(2,3)).all(1)
    rejects=negative.all(axis=(2,3)).any(1)
    body_reject=~d['body_clear_by_width'].all(1)
    if not (accepts|rejects|body_reject[:,None]).all():raise ValueError('Unknown candidates cannot certify a rejection')
    if not np.array_equal(accepts,d['valid_by_start_angle']):raise ValueError('Missing positive certificate')
    if 'point_evaluated' in d:
        observed=d['point_evaluated']
        if observed.dtype!=np.bool_ or observed.shape!=(len(field),):raise ValueError('Bad observation mask')
        skipped=~observed
        if (field[skipped].any() or known[skipped].any() or d['body_clear_by_width'][skipped].any() or d['valid_by_start_angle'][skipped].any()):raise ValueError('Skipped rows must remain explicitly unknown')
