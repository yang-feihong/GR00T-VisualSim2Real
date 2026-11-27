"""Offline pointwise reachability: exists height, every angle, exists yaw.

This does not plan an insertion, connect yaw choices, or query scene collisions.
One absolute-angle field serves every requested starting angle.
"""
import math
import torch

from gr00t.rl.auto_open.pull_insert_planning import unflipped_horizontal_orientation
from gr00t.rl.auto_open.pull_pry_planning import coupled_tip_pose
from gr00t.rl.robot_control.precision import planning_precision, published_tensor
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M


def fixed_height_suffix(angle_has_yaw):
    """[stance,height,angle] -> suffix feasibility, then existential height.

    Height is reduced AFTER the angle interval. Switching height between angles
    must never manufacture a feasible stance.
    """
    if angle_has_yaw.ndim!=3 or angle_has_yaw.dtype!=torch.bool or not angle_has_yaw.shape[-1]:
        raise ValueError('Expected a nonempty boolean [stance,height,angle] field')
    suffix=angle_has_yaw.flip(-1).to(torch.int32).cumprod(-1).bool().flip(-1)
    valid=suffix.any(1)
    selected=torch.where(valid,suffix.long().argmax(1),-1)
    return suffix,valid,selected


@planning_precision
def evaluate_angle_field(roots,joints,limits,*,hinge,contact_zero,tip_local,depth_local,
                         roll_sign,hinge_sign,heights,angles_deg,yaw_deg,
                         reference,comfort_radius,inverse_solver=None,pose_filter=None,
                         retain_yaw_field=False,yaw_offset_rad=None,pose_adjuster=None,yaw_tangent_sign=None,angle_batch_size=1):
    """Evaluate bounded angle batches with height/yaw tensor queries.

    EE height and the canonical unflipped jaw orientation remain fixed;
    yaw can be chosen independently at every angle. Contact XY follows the
    panel. A supplied panel separation adjusts every candidate before workspace,
    frame collision, and IK checks; the initial fingertip is only a proposal seed.
    """
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    from gr00t.rl.robot_control.motion_math import _quat_conjugate
    from gr00t.rl.robot_control.insertion_math import quat_rotate

    if angles_deg.ndim not in (1,2) or not angles_deg.numel() or not torch.isfinite(angles_deg).all():
        raise ValueError('Door angles must be a finite ordered axis')
    if angles_deg.ndim == 1:
        ordered = (angles_deg[1:]>angles_deg[:-1]).all()
    else:
        ordered = (angles_deg[:,1:]>=angles_deg[:,:-1]).all()
    if not ordered or not torch.all((angles_deg[..., -1]-30.).abs()<=1e-9):
        raise ValueError('Door angles must increase through 30 degrees')
    if heights.ndim not in (1,2) or not heights.numel() or not torch.isfinite(heights).all():
        raise ValueError('At least one finite fixed height is required')
    n,h,a,y=len(roots),heights.shape[-1],angles_deg.shape[-1],len(yaw_deg)
    heights = heights[None].expand(n,-1) if heights.ndim==1 else heights
    angles_deg = angles_deg[None].expand(n,-1) if angles_deg.ndim==1 else angles_deg
    if heights.shape[0]!=n or angles_deg.shape[0]!=n:
        raise ValueError('Per-owner height/angle axes must match roots')
    if not y:raise ValueError('At least one gripper yaw is required')
    if yaw_tangent_sign is None:
        yaw=yaw_deg[None].expand(n,-1)*math.pi/180
    else:
        from gr00t.rl.auto_open.gap_yaw_config import gap_world_yaw_rad
        yaw=gap_world_yaw_rad(yaw_deg[None],yaw_tangent_sign[:,None],0.)
    if yaw_offset_rad is not None:
        yaw = yaw+yaw_offset_rad[:,None]
    if not torch.all(roll_sign == 1):
        raise ValueError('Only the canonical 0-degree jaw flip is supported')
    q=published_tensor(unflipped_horizontal_orientation(yaw,depth_local[:,None]))
    origin,ref,offset=reference
    if angle_batch_size<1:raise ValueError('Angle batch size must be positive')
    retained=[];retained_positions=[];has_yaw=[];witnesses=[]
    # Runtime requests use 31; large offline stance-table batches stream angles
    # to avoid materializing their complete position/IK Cartesian product.
    for begin in range(0,a,angle_batch_size):
        angle_axis=angles_deg[:,begin:begin+angle_batch_size]
        count=angle_axis.shape[1]
        delta=hinge_sign[:,None,None]*angle_axis[:,:,None]*math.pi/180
        p=coupled_tip_pose(contact_zero[:,None,None],tip_local[:,None,None],hinge[:,None,None],delta,q[:,None])
        p=p[:,None].expand(-1,h,-1,-1,-1).clone()
        p[...,2]=heights[:,:,None,None]
        qq=q[:,None,None].expand(-1,h,count,-1,-1)
        p,qq=published_tensor(p),published_tensor(qq)
        if pose_adjuster is not None:p=published_tensor(pose_adjuster(p,qq,delta[:,None]))
        local=quat_rotate(_quat_conjugate(ref)[:,None,None,None],p-origin[:,None,None,None])-offset[:,None,None,None]
        mask=local[...,:2].norm(dim=-1)<=comfort_radius[:,None,None,None]
        if pose_filter is not None:
            frame_clear=pose_filter(p.reshape(n,h*count*y,3),qq.reshape(n,h*count*y,4))
            if frame_clear.shape!=(n,h*count*y) or frame_clear.dtype!=torch.bool:
                raise ValueError('Pose filter must return boolean [stance,query]')
            mask &= frame_clear.reshape(n,h,count,y)
        inverse=solve_pose_grid(p.reshape(n,h*count*y,3),qq.reshape(n,h*count*y,4),roots,joints,limits,
            query_mask=mask.reshape(n,h*count*y),solver=inverse_solver,deduplicate_requests=True)
        fits=torch.zeros_like(mask)
        if inverse is not None:
            seed=inverse.arm_joint_positions
            within=((seed>=limits[:,0])&(seed<=limits[:,1])).all(-1)
            pe=inverse.position_error.norm(dim=-1);qe=inverse.orientation_error.norm(dim=-1)
            fits=(within&torch.isfinite(pe)&torch.isfinite(qe)&
                (pe<=PLANNING_POSITION_TOLERANCE_M)&(qe<=1e-4)).reshape(n,h,count,y)&mask
        has_yaw.append(fits.any(-1))
        witnesses.append(torch.where(fits.any(-1),fits.long().argmax(-1),-1))
        if retain_yaw_field:
            retained.append(fits);retained_positions.append(p)
    angle_has_yaw=torch.cat(has_yaw,2)
    witness=torch.cat(witnesses,2)
    suffix,valid,selected=fixed_height_suffix(angle_has_yaw)
    result=dict(angle_has_yaw=angle_has_yaw,witness_yaw_index=witness,
        fixed_height_suffix=suffix,valid_by_start_angle=valid,selected_height_by_start_angle=selected)
    if retain_yaw_field:result.update(yaw_feasible=torch.cat(retained,2),positions=torch.cat(retained_positions,2),orientations=q)
    return result



def fixed_height_depth_width_suffix(angle_has_yaw):
    """[stance,width,height,depth,angle]: all widths, exists fixed (h,d).

    Height/depth may adapt to door width, never to angle. Reduce each reference
    over ALL widths before applying any population success-rate threshold.
    """
    if angle_has_yaw.ndim!=5 or angle_has_yaw.dtype!=torch.bool or any(s==0 for s in angle_has_yaw.shape):
        raise ValueError('Expected nonempty boolean [stance,width,height,depth,angle] field')
    suffix=angle_has_yaw.flip(-1).to(torch.int32).cumprod(-1).bool().flip(-1)
    pairs=suffix.flatten(2,3)
    width_valid=pairs.any(2)
    pair=torch.where(width_valid,pairs.long().argmax(2),-1)
    depth_count=angle_has_yaw.shape[3]
    height=torch.where(width_valid,pair//depth_count,-1)
    depth=torch.where(width_valid,pair%depth_count,-1)
    return dict(fixed_height_depth_suffix=suffix,valid_by_width_start_angle=width_valid,
                valid_by_start_angle=width_valid.all(1),
                selected_height_by_width_start_angle=height,
                selected_depth_by_width_start_angle=depth)
