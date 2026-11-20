"""Runtime specialization of the offline exists-(height,depth)/all-angle predicate.

No trajectory connectivity, neighboring-yaw restriction, or arm-scene collision
is part of this search. A sequence selector consumes the retained feasible yaw
sets separately. The published offline stance table is unaffected.
"""
from gr00t.rl.auto_open.gap_yaw_config import GAP_EE_YAW_DEG,gap_world_yaw_rad
import torch

from gr00t.rl.auto_open.gap_stance_reachability import evaluate_angle_field
from gr00t.rl.auto_open.gap_panel_separation import GapPanelSeparation
from gr00t.rl.auto_open.pull_insert_planning import closed_geometry, unflipped_horizontal_orientation
from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate, quat_conjugate
from gr00t.rl.robot_control.precision import planning_precision


def hardware_clear_heights(heights, geometry, depth_local, bounds, clearance):
    """Reject whole-hand vertical overlap before any reachability queries."""
    q=unflipped_horizontal_orientation(heights.new_zeros(len(heights)),depth_local)
    centers=quat_rotate(q[:,None],geometry.centers)
    axes=quat_rotate(q[:,None,None],geometry.axes)
    extent=(axes[...,2].abs()*geometry.halves).sum(-1)
    low=(centers[...,2]-extent).amin(-1)+heights
    high=(centers[...,2]+extent).amax(-1)+heights
    return ~((low<bounds[:,1]+clearance)&(high>bounds[:,0]-clearance))


def search_fixed_pairs(pairs, count, device, evaluate_pair):
    """Retire solved owners; a pair passes only if EVERY angle has a yaw.

    evaluate_pair receives the pending owner rows and one common (h,d) pair.
    It must retain all feasible yaws for its evaluated pair, not just the first
    witness, because subsequent sequence selection needs alternatives.
    """
    if pairs.ndim!=2 or pairs.shape[1]!=2 or not len(pairs) or not torch.isfinite(pairs).all():
        raise ValueError('A nonempty finite [pair,2] height/depth grid is required')
    selected=torch.full((count,),-1,device=device,dtype=torch.long)
    certificate={}
    for index,pair in enumerate(pairs):
        owners=torch.where(selected<0)[0]
        if not len(owners):break
        result=evaluate_pair(owners,pair)
        fits=result['yaw_feasible'].any(-1).all(-1)
        dest=owners[fits]
        selected[dest]=index
        for key,value in result.items():
            if key not in certificate:
                certificate[key]=value.new_zeros((count,*value.shape[1:]))
            certificate[key][dest]=value[fits]
    certificate.update(valid=selected>=0,selected_pair=selected)
    return certificate


@planning_precision
def precompute_gap(cache,state,rows,pairs,limits,joint_ids,*,start_angles,hinge_sign,
                   hardware_bounds,config,reference,scene=None,inverse_solver=None):
    """Current base/width/start only; 1deg door and 5deg EE yaw sampling.

    Angle zero in the field is the exact measured starting angle, including
    nonintegral starts. Repeated 30deg padding is ignored by sequence consumers.
    Heights are EE world heights, as in the offline table builder.
    """
    from gr00t.rl.auto_open.ee_frame_collision import canonical_frame_boxes,hand_mesh_frame_clear
    from gr00t.rl.robot_control.motion_math import _yaw_quat
    n=len(rows)
    geometry,tip=closed_geometry(cache,state,rows,scene)
    hinge=cache.hinge_world[rows].double()
    normal=cache.door_normal[rows].double()
    tangent=cache.tangent[rows].double()
    width=cache.panel_width[rows].double()
    heading=torch.atan2(normal[:,1],normal[:,0])
    frame_q=_yaw_quat(heading)
    tangent_sign=torch.sign(normal[:,0]*tangent[:,1]-normal[:,1]*tangent[:,0])
    frame_centers,frame_halves=canonical_frame_boxes(width,tangent_sign)
    start_deg=torch.rad2deg(start_angles).clamp(0.,30.)
    # Include the exact measured start, then reuse the offline absolute 1deg grid.
    tail=start_deg.floor()[:,None]+1+torch.arange(30,device=rows.device,dtype=hinge.dtype)[None]
    angles=torch.cat((start_deg[:,None],tail),-1).clamp_max(30.)
    # Avoid an extra sample caused by rad->deg roundoff at integer starts.
    angle_lengths=((30.-start_deg)-1e-10).ceil().long()+1
    yaw=torch.as_tensor(GAP_EE_YAW_DEG,device=rows.device,dtype=hinge.dtype)

    def evaluate(owners,pair):
        height,depth=pair
        g=geometry.select(owners)
        heights=height.expand(len(owners))
        allowed=hardware_clear_heights(heights,g,geometry.depth_local[owners],
            hardware_bounds[owners],config.hardware_clearance_m)
        # Ineligible heights never reach the shared reachability evaluator.
        eligible=torch.where(allowed)[0]
        result=dict(yaw_feasible=torch.zeros((len(owners),31,len(yaw)),device=rows.device,dtype=torch.bool),
                    positions=hinge.new_zeros((len(owners),31,len(yaw),3)),
                    orientations=hinge.new_zeros((len(owners),len(yaw),4)))
        if not len(eligible):return result
        ii=owners[eligible];gg=geometry.select(ii)
        contact=hinge[ii]+(width[ii]-depth)[:,None]*tangent[ii]-cache.panel_half_thickness[rows[ii],None].double()*normal[ii]
        def frame_filter(p,q):
            # Work in the same hinge-origin canonical frame as offline SAT.
            inv=quat_conjugate(frame_q[ii])
            local=quat_rotate(inv[:,None],p-hinge[ii,None])
            # Hinge Z is the door's floor reference.
            from gr00t.rl.robot_control.motion_math import _quat_multiply
            rotation=_quat_multiply(inv[:,None].expand_as(q),q)
            return hand_mesh_frame_clear(local,rotation,gg,frame_centers[ii],frame_halves[ii])
        separation=GapPanelSeparation(gg.centers,gg.axes,gg.halves,hinge[ii],normal[ii],
            cache.panel_half_thickness[rows[ii]].double(),width[ii],tangent[ii],
            panel_center_zero=cache.panel_center[rows[ii]].double(),vertices=gg.original_parts)
        field=evaluate_angle_field(state['root_states'][rows[ii]],state['dof_pos'][rows[ii]][:,joint_ids],limits,
            hinge=hinge[ii],contact_zero=contact,tip_local=tip[ii],depth_local=geometry.depth_local[ii],
            roll_sign=width[ii]*0+1,hinge_sign=hinge_sign[ii],heights=height.expand(len(ii),1),
            angles_deg=angles[ii],yaw_deg=yaw,reference=tuple(v[ii] for v in reference),
            comfort_radius=width[ii]*0+config.insertion_max_horizontal_radius_m,
            pose_filter=frame_filter,inverse_solver=inverse_solver,retain_yaw_field=True,yaw_offset_rad=heading[ii],yaw_tangent_sign=tangent_sign[ii],pose_adjuster=separation)
        result['yaw_feasible'][eligible]=field['yaw_feasible'][:,0]
        result['positions'][eligible]=field['positions'][:,0]
        result['orientations'][eligible]=field['orientations']
        return result

    result=search_fixed_pairs(pairs,n,rows.device,evaluate)
    selected=pairs[result['selected_pair'].clamp_min(0)]
    result.update(height_m=selected[:,0],insertion_m=selected[:,1],angles_deg=angles,
        angle_lengths=angle_lengths,yaw_deg=yaw,tip_local=tip,hinge=hinge,
        start_hinge_angle=start_angles.clone(),yaw_tangent_sign=tangent_sign.clone(),
        yaw_direction=-hinge_sign*tangent_sign)
    return result


def insertion_targets_from_field(field):
    """Only the chosen fixed pair's feasible starting EE targets enter routing."""
    p=field['positions'][:,0]
    q=field['orientations']
    tip=field['tip_local'][:,None].expand_as(p)
    return dict(endpoint=p,orientation=q,contact_point=p+quat_rotate(q,tip),
                face_offset_local=tip,feasible=field['yaw_feasible'][:,0]&field['valid'][:,None])


def select_yaw_sequence(field, selector=None, *, direction=None, generator=None):
    """Straight-line monotone selection, or an explicitly supplied legacy selector.

    selector receives (absolute door angles, canonical EE yaw axis, feasible
    yaw sets, unpadded angle lengths) and returns [owner,angle] yaw indices.
    Default selection uses the signed door direction, permits constant yaw,
    handles periodic wrapping and samples feasible endpoint pairs randomly.
    Output poses are proposals requiring geometric/IK trajectory certification.
    """
    linear=None
    if selector is None:
        from gr00t.rl.auto_open.linear_yaw_sequence import sample_linear_yaw_sequence
        direction=field['yaw_direction'] if direction is None else direction
        linear=sample_linear_yaw_sequence(field['angles_deg'],field['yaw_deg'],
            field['yaw_feasible'],field['angle_lengths'],direction=direction,generator=generator)
        indices=linear['indices']
    else:
        indices=selector(field['angles_deg'],field['yaw_deg'],field['yaw_feasible'],field['angle_lengths'])
    mask=field['yaw_feasible']
    if indices.dtype!=torch.long or indices.shape!=mask.shape[:2] or indices.device!=mask.device:
        raise ValueError('Sequence selector must return long [owner,angle] yaw indices on the field device')
    if ((indices<0)|(indices>=mask.shape[-1])).any():
        raise ValueError('Sequence selector returned an out-of-range yaw index')
    active=torch.arange(mask.shape[1],device=mask.device)[None]<field['angle_lengths'][:,None]
    valid=field['valid'] & (mask.gather(-1,indices[...,None])[...,0]|~active).all(-1)
    p=field['positions'].gather(2,indices[...,None,None].expand(-1,-1,1,3))[:,:,0]
    q=field['orientations'].gather(1,indices[...,None].expand(-1,-1,4))
    result=dict(positions=p,orientations=q,valid=valid,indices=indices,lengths=field['angle_lengths'])
    if linear is not None:
        # Exact straight-line yaw; nearest indices are diagnostic witnesses only.
        # Interpolated positions are proposals, not newly certified IK poses.
        low=field['positions'].gather(2,linear['lower_indices'][...,None,None].expand(-1,-1,1,3))[:,:,0]
        high=field['positions'].gather(2,linear['upper_indices'][...,None,None].expand(-1,-1,1,3))[:,:,0]
        from gr00t.rl.auto_open.pull_pry_planning import yaw_rotate_quaternion
        result['positions']=torch.lerp(low,high,linear['fractions'][...,None])
        result['orientations']=yaw_rotate_quaternion(field['orientations'][:,:1],
            torch.deg2rad(linear['yaw_deg']-field['yaw_deg'][0])*field.get('yaw_tangent_sign',torch.ones_like(field['yaw_direction']))[:,None])
        result.update(yaw_deg=linear['yaw_deg'],slope_deg_per_door_deg=linear['slope_deg_per_door_deg'],
            tested_lines=linear['tested_lines'],requires_pose_recheck=True)
        result['valid'] &= linear['valid']
    return result


@planning_precision
def reconstruct_linear_arc(cache, state, rows, field, sequence, scene=None, samples=721):
    """Rebuild exact separated poses, never interpolate stored field positions.

    Uniform door-angle samples allow the execution bank to retain 181 nodes;
    the three intermediate samples on each edge are certified as well.
    """
    from gr00t.rl.auto_open.pull_pry_planning import coupled_tip_pose
    from gr00t.rl.robot_control.precision import published_tensor
    geometry, tip = closed_geometry(cache, state, rows, scene)
    hinge = cache.hinge_world[rows].double()
    normal = cache.door_normal[rows].double()
    tangent = cache.tangent[rows].double()
    width = cache.panel_width[rows].double()
    half = cache.panel_half_thickness[rows].double()
    fraction = torch.linspace(0., 1., samples, device=rows.device, dtype=hinge.dtype)[None]
    start = field['angles_deg'][:, 0]
    angles = start[:, None] + (30.-start)[:, None]*fraction
    yaw = sequence['yaw_deg'][:, :1] + sequence['slope_deg_per_door_deg'][:, None]*(angles-start[:, None])
    heading = torch.atan2(normal[:, 1], normal[:, 0])
    tangent_sign=torch.sign(normal[:,0]*tangent[:,1]-normal[:,1]*tangent[:,0])
    q = published_tensor(unflipped_horizontal_orientation(
        gap_world_yaw_rad(yaw,tangent_sign[:,None],heading[:,None]),geometry.depth_local[:,None]))
    sign = -field['yaw_direction']*field.get('yaw_tangent_sign',torch.ones_like(field['yaw_direction']))
    delta = sign[:, None]*torch.deg2rad(angles)
    contact = hinge+(width-field['insertion_m'])[:, None]*tangent-half[:, None]*normal
    p = coupled_tip_pose(contact[:, None], tip[:, None], hinge[:, None], delta, q)
    p[..., 2] = field['height_m'][:, None]
    separation = GapPanelSeparation(geometry.centers, geometry.axes, geometry.halves,
        hinge, normal, half, width, tangent,
        panel_center_zero=cache.panel_center[rows].double(),vertices=geometry.original_parts)
    p = published_tensor(separation(published_tensor(p), q, delta))
    return dict(positions=p, orientations=q, angles=torch.deg2rad(angles),
        delta=sign[:, None]*(torch.deg2rad(angles)-field['start_hinge_angle'][:, None]),
        valid=sequence['valid'], tip_local=tip)
