"""Endpoint-only tip/panel and lever/backstop clearance constraints."""
import torch

from gr00t.rl.robot_control.precision import planning_precision, published_tensor, command_tensor, planning_tensor
import warp as wp
from gr00t.rl.auto_open.joint_grasp import rotate
from gr00t.rl.pick.root_clearance import root_surface_clearance

ENDPOINT_CLEARANCE_M = 0.006
from gr00t.rl.auto_open.grasp_adjustment import (
    LATERAL_HALF_WINDOW_M, ROOT_RESERVE_M, FREE_END_RESERVE_M, LATERAL_ENDPOINT_LEVELS,
)


def _tip_faces(triangles, pads, orientation, pivot):
    """Retain the distal caps used by the existing tip/panel check."""
    tcp = rotate(orientation, triangles) + pivot
    pad_tcp = rotate(orientation, pads) + pivot
    normals = torch.cross(tcp[:, 1]-tcp[:, 0], tcp[:, 2]-tcp[:, 0], dim=-1)
    normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    midpoint = (pad_tcp[..., 0].amin()+pad_tcp[..., 0].amax())/2
    tips = triangles[(normals[:, 0] > .65) & (tcp[..., 0].mean(-1) >= midpoint)]
    if not len(tips):
        raise ValueError('Authored jaw must contain distal tip faces')
    return tips


def _endpoint_tip_boxes(model):
    if not hasattr(model, '_endpoint_tip_boxes'):
        identity = model.pivot.new_tensor([1., 0., 0., 0.])
        fixed_tip = _tip_faces(
            model.fixed.vertices.double().reshape(-1, 3, 3),
            model.fixed_triangles, identity, torch.zeros_like(model.pivot))
        moving_tip = _tip_faces(
            model.moving.vertices.double().reshape(-1, 3, 3),
            model.moving_triangles, model.moving_q, model.pivot)
        signs = model.pivot.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        def corners(tri):
            low, high = tri.reshape(-1,3).amin(0), tri.reshape(-1,3).amax(0)
            return (low+high)/2 + signs*((high-low)/2).clamp_min(1e-9)
        model._endpoint_tip_boxes = corners(fixed_tip), corners(moving_tip)
    return model._endpoint_tip_boxes


def _world_tips(model,positions,orientations,angles):
    fixed_tip,moving_tip=_endpoint_tip_boxes(model)
    moving_q=model.moving_pose(angles)
    tips=torch.stack((fixed_tip.expand(len(positions),-1,-1),rotate(moving_q[:,None],moving_tip)+model.pivot),1)
    return positions[:,None,None]+rotate(orientations[:,None,None],tips)


@planning_precision
def endpoint_clearances(model, scene, rows, positions, orientations, angles,
                        lever, panel_body_index):
    """Reuse Pick's fixed inner-palm query; check distal caps against the panel."""
    panel_clear=tip_panel_clear(model,scene,rows,positions,orientations,angles,panel_body_index)
    target = lever.root_target_geometry(rows)
    # The shared query works in float32; subtract the door origin in float64
    # first, as Pick does for scenes with kilometre-scale environment offsets.
    relative_positions = positions - lever.pose[rows, :3]
    gap = root_surface_clearance(target, relative_positions, orientations,
                                 maximum_distance_m=.0061).to(positions.dtype)
    return panel_clear & (gap>=ENDPOINT_CLEARANCE_M), panel_clear, gap


def _panel_coordinate(scene,rows,normal,reference,panel_body_index):
    """Outward plane of the authored panel bounds in a relative world frame."""
    from gr00t.rl.auto_open.joint_grasp import _quat_conjugate
    support=reference.new_full((len(rows),),-torch.inf)
    pose=scene.body[rows,panel_body_index,:7]
    local_normal=rotate(_quat_conjugate(pose[:,3:7]),normal)
    translation=((pose[:,:3]-reference)*normal).sum(-1)
    for index,group in scene.mesh_groups:
        if index!=panel_body_index or not group.geometries:continue
        ids=group.scene_indices[rows]
        for mesh_index,mesh in enumerate(group.geometries):
            vertices=mesh.points.to(local_normal)
            value=(torch.einsum('ni,vi->nv',local_normal,vertices)).amax(-1)+translation
            support=torch.maximum(support,torch.where(ids==mesh_index,value,-torch.inf))
    for index,center,axes,half in scene.box_groups:
        if index!=panel_body_index:continue
        local=(local_normal[:,None,None,:]*axes[rows].transpose(-1,-2)).sum(-1)
        value=(local_normal[:,None]*center[rows]).sum(-1)+(local.abs()*half[rows]).sum(-1)
        support=torch.maximum(support,value.amax(-1)+translation)
    if not torch.isfinite(support).all():raise ValueError('Missing panel collision geometry')
    return support


def _tip_projection(model,orientation,angle,normal):
    fixed,moving=_endpoint_tip_vertices(model)
    mq=model.moving_pose(angle)
    tips=torch.cat((fixed.expand(len(angle),-1,-1),rotate(mq[:,None],moving)+model.pivot),1)
    return (rotate(orientation[:,None],tips)*normal[:,None]).sum(-1).amin(-1)


def _outward_command(p,normal):
    """Round commands toward the safe side along the dominant panel axis."""
    rounded=command_tensor(p)
    error=((planning_tensor(rounded)-p)*normal).sum(-1)
    axis=normal.abs().argmax(-1);index=torch.arange(len(p),device=p.device)
    value=rounded[index,axis]
    toward=torch.where(normal[index,axis]>0,torch.inf,-torch.inf)
    stepped=torch.nextafter(value,toward)
    rounded[index,axis]=torch.where(error<0,stepped,value)
    return planning_tensor(rounded)


@planning_precision
def lateral_endpoint_offsets(model,orientation,free,half,radius):
    """Seven positions in a <=20mm finite-handle interval; other axes are fixed."""
    from gr00t.rl.auto_open.joint_grasp import _quat_conjugate
    levels=half.new_tensor(LATERAL_ENDPOINT_LEVELS)
    jaw_y=torch.cat((model.fixed_triangles[...,1].reshape(-1),model.moving_triangles[...,1].reshape(-1)+model.pivot[1]))
    lf=rotate(_quat_conjugate(orientation),free.double());sign=torch.where(lf[:,1]>=0,1.,-1.)
    low=(ROOT_RESERVE_M-half-radius-torch.minimum(jaw_y.amin()*sign,jaw_y.amax()*sign))
    high=half+radius-torch.maximum(jaw_y.amin()*sign,jaw_y.amax()*sign)-FREE_END_RESERVE_M
    midpoint=(low+high)/2
    window_low=torch.maximum(low,midpoint-LATERAL_HALF_WINDOW_M)
    window_high=torch.minimum(high,midpoint+LATERAL_HALF_WINDOW_M)
    lateral=window_low[:,None]+(window_high-window_low)[:,None]*levels
    eligible=(low[:,None]<=lateral)&(lateral<=high[:,None])&(lf[:,1].abs()[:,None]>.995)
    return lateral,eligible,jaw_y


@planning_precision
def solve_grasp_endpoints(model,scene,lever,rows,center,orientation,free,half,radius,
                          q_open,q_closed,normal,panel_body_index):
    """Finite lateral positions; height, advance and closure follow geometry."""
    from gr00t.rl.auto_open.joint_grasp import _quat_conjugate,contact_pair_geometry,lever_end_reserves
    if lever is None:raise ValueError('Grasp endpoints require selected-handle surfaces')
    lateral,eligible,jaw_y=lateral_endpoint_offsets(model,orientation,free,half,radius)
    n,k=lateral.shape;device=rows.device
    # A 20mm lateral interval is clipped to the finite handle's existing
    # root/free reserves. No height, pitch or contact-face sampling is performed.
    owner=torch.arange(n,device=device)[:,None].expand(n,k).reshape(-1)
    env=rows[owner];q=published_tensor(orientation[:,None].expand(n,k,4).reshape(-1,4))
    norm=normal.double()[owner];f=free.double()[owner]
    lat=lateral.reshape(-1)
    # Nominal height comes from the known handle section and inward fixed pad.
    plane=model.fixed_inward_plane
    pose=lever.pose[env]
    points=pose[:,None,:3]-center[owner,None]+rotate(pose[:,None,3:7],lever.points[env])
    local=rotate(_quat_conjugate(q)[:,None],points)
    y=local[...,1]-rotate(_quat_conjugate(q),f*lat[:,None])[:,None,1]
    mask=lever.mask[env]&(y>=jaw_y.amin())&(y<=jaw_y.amax())
    lower=torch.where(mask,local[...,2],torch.inf).amin(-1)
    world_z=rotate(q,q.new_tensor([0.,0.,1.]).expand(len(q),3))
    height=(lower-plane-(world_z*f).sum(-1)*lat)/world_z[:,2]
    base=center[owner]+f*lat[:,None];base[:,2]+=height
    angle=q_closed.double()[owner].clone()
    # Relative-frame calculations keep the kilometre-scale scene offset out of
    # the constraint solve. Only the final target uses command precision.
    advance=_panel_at_tips(model,scene,env,base,q,angle,norm,center[owner],panel_body_index)
    p=base+norm*advance[:,None]
    candidate_ok=eligible.reshape(-1).clone()
    target=lever.root_target_geometry(env)
    for _ in range(3):
        p,angle,contact=lever.align_height_and_close(env,model,p,q,q_open.double()[owner],q_closed.double()[owner])
        # Advancing along the fixed pad keeps its contact height unchanged.
        fg,mg,fn,mn=lever.gaps(env,model,p,q,angle)
        fixed_normal=rotate(q,fn);direction=norm.clone()
        direction[:,2]-=(fixed_normal*norm).sum(-1)/torch.where(fixed_normal[:,2].abs()>.2,fixed_normal[:,2],torch.ones_like(fixed_normal[:,2]))
        projection=(direction*norm).sum(-1).clamp_min(.5)
        required=_panel_at_tips(model,scene,env,p,q,angle,norm,center[owner],panel_body_index)
        shift=(required-((p-center[owner])*norm).sum(-1))/projection
        p=p+direction*shift[:,None]
        # The palm is a finite triangle surface. Solve its 6mm boundary with
        # the existing Pick query, rather than substituting finger pad bounds.
        def environment_clear(position, selected=None):
            from gr00t.rl.auto_open.joint_grasp import world_boxes
            query_env,query_norm,query_q,query_angle = (
                (env,norm,q,angle) if selected is None else
                (env[selected],norm[selected],q[selected],angle[selected]))
            command=_outward_command(position,query_norm)
            clear=tip_panel_clear(model,scene,query_env,command,query_q,query_angle,panel_body_index)
            # A failed tip/panel predicate already rejects this candidate.
            # Query the full original hand only for candidates still eligible.
            active=torch.where(clear)[0]
            if len(active):
                boxes=world_boxes(model,command[active],query_q[active],query_angle[active])
                clear[active] &= original_scene(model,scene).clear(
                    query_env[active],boxes,command.new_tensor(.003)).all(-1)
            return clear
        blocked=~environment_clear(p)
        if blocked.any():
            # Only originally blocked candidates consume this bisection's
            # result. Previously already-clear candidates were queried at all
            # ten trial offsets and their displacement was then masked to zero.
            active=torch.where(blocked)[0]
            origin=p[active];outward=direction[active]
            lo=torch.zeros(len(active),device=device,dtype=p.dtype)
            hi=lo+2*ENDPOINT_CLEARANCE_M
            candidate_ok[active] &= environment_clear(origin+outward*hi[:,None],active)
            for _ in range(9):
                mid=(lo+hi)/2
                safe=environment_clear(origin+outward*mid[:,None],active)
                hi=torch.where(safe,mid,hi);lo=torch.where(safe,lo,mid)
            p=p.clone();p[active]=origin+outward*hi[:,None]
        def palm_gap(position):
            command=_outward_command(position,norm)
            return root_surface_clearance(target,command-lever.pose[env,:3],q,maximum_distance_m=.0061).double()
        blocked=palm_gap(p)<ENDPOINT_CLEARANCE_M
        if blocked.any():
            lo=torch.zeros(len(p),device=device,dtype=p.dtype)
            hi=lo+model.fixed.vertices[:,0].amax().double()+radius[owner]+ENDPOINT_CLEARANCE_M
            candidate_ok &= ~blocked|(palm_gap(p+direction*hi[:,None])>=ENDPOINT_CLEARANCE_M)
            for _ in range(12):
                mid=(lo+hi)/2
                safe=palm_gap(p+direction*mid[:,None])>=ENDPOINT_CLEARANCE_M
                hi=torch.where(safe,mid,hi);lo=torch.where(safe,lo,mid)
            p=p+direction*torch.where(blocked,hi,torch.zeros_like(hi))[:,None]
    p=_outward_command(p,norm)
    angle,closing=lever.close_at_pose(env,model,p,q,q_open.double()[owner],q_closed.double()[owner])
    # Goal updates can move to a different contact feature. The final pose's
    # closing result and the complete final contact tests below are decisive.
    contact = closing
    angle=published_tensor(angle)
    fg,mg,fn,mn,contacts=lever.gaps(env,model,p,q,angle,return_points=True)
    opposed,clamping=contact_pair_geometry(contacts,fn,mn)
    root,tip=lever_end_reserves(model,center[owner],p,q,f,half[owner],radius[owner])
    from gr00t.rl.auto_open.grasp_capture import closed_handle_capture
    enclosed=closed_handle_capture(model,lever,env,p,q,angle,q_closed.double()[owner],closed_tolerance_rad=1e-6)
    held=(contact&opposed&clamping&(fg.abs()<.0005)&(mg.abs()<.0002))|enclosed
    candidate_ok &= held&(root>=.020)&(tip>=.010)
    allowed,tip_clear,palm_gap=endpoint_clearances(model,scene,env,p,q,angle,lever,panel_body_index)
    from gr00t.rl.auto_open.joint_grasp import world_boxes
    environment=original_scene(model,scene).clear(env,world_boxes(model,p,q,angle),p.new_tensor(.003)).all(-1)
    candidate_ok &= allowed&environment
    return p.reshape(n,k,3),q.reshape(n,k,4),angle.reshape(n,k),candidate_ok.reshape(n,k),tip_clear.reshape(n,k),palm_gap.reshape(n,k)


@wp.kernel
def _panel_ray_hits(meshes:wp.array(dtype=wp.uint64),origins:wp.array(dtype=wp.vec3),
                    directions:wp.array(dtype=wp.vec3),lengths:wp.array(dtype=float),hits:wp.array(dtype=float)):
    i=wp.tid()
    query=wp.mesh_query_ray(meshes[i],origins[i],directions[i],lengths[i])
    hits[i]=-1.
    if query.result:hits[i]=query.t


def _panel_at_tips(model,scene,rows,p,q,angle,normal,reference,panel_body_index):
    """Panel faces along the actual fingertip rays, including local relief."""
    from gr00t.rl.auto_open.joint_grasp import _quat_conjugate
    fixed,moving=_endpoint_tip_vertices(model)
    moving=rotate(model.moving_pose(angle)[:,None],moving)+model.pivot
    tips=torch.cat((fixed.expand(len(rows),-1,-1),moving),1)
    tips=torch.cat((tips,tips[:,:len(fixed)].mean(1,keepdim=True),tips[:,len(fixed):].mean(1,keepdim=True)),1)
    offset=rotate(q[:,None],tips)
    world=p[:,None]+offset
    outward=_panel_coordinate(scene,rows,normal,reference,panel_body_index)+.01
    shift=outward[:,None]-((world-reference[:,None])*normal[:,None]).sum(-1)
    ray_world=world+normal[:,None]*shift[...,None]
    support=reference.new_full((len(rows),),-torch.inf)
    pose=scene.body[rows,panel_body_index,:7]
    inverse=_quat_conjugate(pose[:,3:7])
    origin=rotate(inverse[:,None],ray_world-pose[:,None,:3])
    direction=rotate(inverse,-normal)
    rays=origin.shape[1]
    for index,group in scene.mesh_groups:
        if index!=panel_body_index or not group.geometries:continue
        if not hasattr(group,'_panel_ray_ids'):
            group._panel_ray_ids=torch.tensor([m.mesh.id for m in group.geometries],device=p.device,dtype=torch.int64)
        ids=group.scene_indices[rows];meshes=group._panel_ray_ids[ids.clamp_min(0)]
        mesh_ids=meshes[:,None].expand(-1,rays).reshape(-1).contiguous()
        org=origin.float().reshape(-1,3).contiguous()
        dirs=direction[:,None].expand(-1,rays,-1).float().reshape(-1,3).contiguous()
        lengths=org.new_full((len(org),),4.)
        distances=org.new_empty(len(org))
        wp.launch(_panel_ray_hits,dim=len(org),inputs=[wp.from_torch(mesh_ids,dtype=wp.uint64),wp.from_torch(org,dtype=wp.vec3),wp.from_torch(dirs,dtype=wp.vec3),wp.from_torch(lengths),wp.from_torch(distances)],device=str(p.device))
        distances=distances.reshape(len(rows),rays).double()
        hit=(distances>=0)&(ids[:,None]>=0)
        # Convert each hit to the required EE normal coordinate, accounting
        # for that fingertip's own offset. A remote panel bulge cannot limit it.
        required=outward[:,None]-distances-(offset*normal[:,None]).sum(-1)
        support=torch.maximum(support,torch.where(hit,required,-torch.inf).amax(-1))
    if any(i==panel_body_index for i,*_ in scene.box_groups):
        support=torch.maximum(support,_panel_coordinate(scene,rows,normal,reference,panel_body_index)-_tip_projection(model,q,angle,normal))
    return support+ENDPOINT_CLEARANCE_M


def original_scene(model,scene):
    from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
    return OriginalMeshScene(scene,model.original_mesh_spec)


def _endpoint_tip_triangles(model):
    if not hasattr(model,'_original_tip_triangles'):
        identity=model.pivot.new_tensor([1.,0.,0.,0.])
        fixed=_tip_faces(model.fixed.vertices.double().reshape(-1,3,3),model.fixed_triangles,identity,torch.zeros_like(model.pivot))
        moving=_tip_faces(model.moving.vertices.double().reshape(-1,3,3),model.moving_triangles,model.moving_q,model.pivot)
        model._original_tip_triangles=(fixed,moving)
    return model._original_tip_triangles


def _endpoint_tip_vertices(model):
    fixed,moving=_endpoint_tip_triangles(model)
    return fixed.reshape(-1,3),moving.reshape(-1,3)


def tip_panel_clear(model,scene,rows,p,q,angles,panel_index):
    """Distal caps are their original triangles, never enclosing tip boxes."""
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
    fixed,moving=_endpoint_tip_triangles(model)
    if not hasattr(model,'_original_tip_spec'):
        model._original_tip_spec=ConvexParts(list(fixed)+list(moving))
        signs=p.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        def carriers(triangles):
            low=triangles.amin(1);high=triangles.amax(1)
            return low[:,None]+signs[None]*(high-low)[:,None]
        model._original_tip_carriers=(carriers(fixed),carriers(moving))
    f,m=model._original_tip_carriers
    turn=model.moving_pose(angles)
    local=torch.cat((f[None].expand(len(p),-1,-1,-1),rotate(turn[:,None,None],m[None])+model.pivot),1)
    world=p[:,None,None]+rotate(q[:,None,None],local)
    return OriginalMeshScene(scene,model._original_tip_spec).panel_clear(rows,world,p.new_tensor(ENDPOINT_CLEARANCE_M),panel_index).all(-1)
