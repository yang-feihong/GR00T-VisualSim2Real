"""Reject numerical blowups in the 90-degree mechanism reference probe."""
import math

REFERENCE_PROTOCOL_VERSION = 7


def batch_numerical_prefix(joint_positions, hinge_index, handle_index, world_poses=None):
    """Valid prefixes of a shared physics scene, including completed neighbours.

    A numerical explosion can invalidate contacts elsewhere in the same scene.
    Errors after a door's completion do not invalidate its earlier valid prefix.
    """
    import numpy as np
    values=np.asarray(joint_positions,dtype=float)
    if values.ndim!=3:raise ValueError('expected_frames_assets_joints')
    valid=np.isfinite(values).all(axis=(1,2))
    valid&=(np.abs(values[:,:,hinge_index])<=math.pi).all(axis=1)
    valid&=(np.abs(values[:,:,handle_index])<=math.pi/2).all(axis=1)
    if world_poses is not None:
        poses=np.asarray(world_poses,dtype=float)
        if poses.shape[:2]!=values.shape[:2]:raise ValueError('pose_joint_frame_asset_mismatch')
        valid&=np.isfinite(poses).all(axis=tuple(range(1,poses.ndim)))
    return np.logical_and.accumulate(valid)


def mechanism_trace_is_numerically_valid(hinge_rad, handle_rad):
    """A generous guard, separate from real joint-limit/operational acceptance.

    The probe's hinge upper limit is 90 degrees and the lever's is 45.
    A finite multi-turn excursion must not be counted as physical opening.
    """
    if len(hinge_rad) == 0 or len(hinge_rad) != len(handle_rad):
        return False
    return all(math.isfinite(float(v)) and abs(float(v)) <= math.pi for v in hinge_rad) and all(
        math.isfinite(float(v)) and abs(float(v)) <= math.pi / 2 for v in handle_rad
    )


def reference_motion_checks(hinge_rad, handle_rad, root_pos, root_quat,
                            panel_pos, panel_quat, opening_sign, dt_s,
                            upper_deg=90., success_angle_deg=80.):
    """Validate the trace through its first reference-angle crossing.

    This is a reference-probe gate, not evidence of an original door limit,
    environmental impossibility, or robot workflow success. Quaternions use
    Isaac Lab's wxyz order. The common tolerances allow solver noise, not
    macroscopic anchor motion or brief limit crossings.
    """
    import numpy as np
    h=np.asarray(hinge_rad,dtype=float);a=np.asarray(handle_rad,dtype=float)
    rp=np.asarray(root_pos,dtype=float);rq=np.asarray(root_quat,dtype=float)
    pp=np.asarray(panel_pos,dtype=float);pq=np.asarray(panel_quat,dtype=float)
    count=len(h)
    # Once the reference angle has been reached, later motion is outside this
    # door's test. A rebound, oscillation or a later batch error cannot undo it.
    reached=None
    if pq.shape==(count,4):
        norms=np.linalg.norm(pq,axis=1)
        safe=np.isfinite(pq).all(axis=1)&(norms>1e-12)
        normalized=pq/np.where(safe,norms,1.)[:,None]
        w,x,y,z=normalized.T
        yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        hits=np.flatnonzero(safe&(np.rad2deg(yaw)*opening_sign>=success_angle_deg-1e-9))
        if len(hits):
            reached=int(hits[0]);end=reached+1
            h=h[:end];a=a[:end];rp=rp[:end];rq=rq[:end];pp=pp[:end];pq=pq[:end];count=end
    finite=(mechanism_trace_is_numerically_valid(h,a) and
            rp.shape==(count,3) and rq.shape==(count,4) and
            pp.shape==(count,3) and pq.shape==(count,4) and
            all(np.isfinite(v).all() for v in (rp,rq,pp,pq)))
    names=('world_pose_trace_valid','fixed_anchor_position','fixed_anchor_rotation',
           'panel_hinge_position','panel_stays_vertical','world_angle_matches_joint',
           'hinge_stays_within_limits','handle_stays_within_limits',
           'reference_angle_reached')
    if not finite:return {name:False for name in names},dict(invalid_world_pose_trace=True)
    norms=[np.linalg.norm(q,axis=1) for q in (rq,pq)]
    if any(np.any(np.abs(n-1.)>.01) for n in norms):
        return {name:False for name in names},dict(invalid_quaternion_norm=True)
    rq=rq/norms[0][:,None];pq=pq/norms[1][:,None]
    root_angle=np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(rq*rq[0],axis=1)),0.,1.)))
    # Rotation around world Z of the panel's local X axis. Reference assets
    # have identity body orientation; their mesh transforms carry CAD yaw.
    w,x,y,z=pq.T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(x*x+y*y),-1.,1.)))
    world_deg=np.rad2deg(yaw)*opening_sign
    joint_deg=np.rad2deg(h);handle_deg=np.rad2deg(a)
    anchor_position=float(np.linalg.norm(rp-rp[0],axis=1).max())
    anchor_rotation=float(root_angle.max())
    hinge_position=float(np.linalg.norm(pp-rp[0],axis=1).max())
    angle_error=float(np.abs(world_deg-joint_deg).max())
    checks=dict(world_pose_trace_valid=True,
        fixed_anchor_position=anchor_position<=.001,
        fixed_anchor_rotation=anchor_rotation<=.1,
        panel_hinge_position=hinge_position<=.001,
        panel_stays_vertical=bool(tilt.max()<=.5),
        world_angle_matches_joint=angle_error<=.5,
        hinge_stays_within_limits=bool(joint_deg.min()>=-.5 and joint_deg.max()<=upper_deg+.5),
        handle_stays_within_limits=bool(handle_deg.min()>=-.5 and handle_deg.max()<=45.5),
        reference_angle_reached=reached is not None)
    metrics=dict(anchor_position_drift_m=anchor_position,anchor_rotation_drift_deg=anchor_rotation,
        panel_hinge_position_error_m=hinge_position,max_world_joint_angle_error_deg=angle_error,
        max_panel_tilt_deg=float(tilt.max()),world_peak_opening_deg=float(world_deg.max()),
        world_final_opening_deg=float(world_deg[-1]),success_angle_deg=success_angle_deg,
        first_reference_reach_frame=reached,first_reference_reach_time_s=(reached+1)*dt_s if reached is not None else None,
        evaluated_frames=count,
        hinge_min_deg=float(joint_deg.min()),hinge_max_deg=float(joint_deg.max()),
        handle_min_deg=float(handle_deg.min()),handle_max_deg=float(handle_deg.max()))
    return checks,metrics
