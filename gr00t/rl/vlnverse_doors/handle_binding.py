"""Geometry-derived native handle binding proposals, independent of robot policy.

This recognizes opposed coaxial shaft candidates and their protruding hardware.
All source meshes remain present. Uncertain candidates require review, rather
than being declared unsupported. Physics validation is a separate gate.
"""
import numpy as np



def infer_handle_binding(clouds,normal_xy,hinge_world):
    normal=np.r_[np.asarray(normal_xy,dtype=float),0.]
    normal/=np.linalg.norm(normal)
    tangent=np.cross([0.,0.,1.],normal)
    basis=np.stack([normal,tangent,[0.,0.,1.]])
    projected=[np.asarray(p)@basis.T for p in clouds]
    if not projected:return dict(status='pending_handle_geometry_review',reason='no_moving_source_meshes')
    low=np.array([p.min(0) for p in projected]);high=np.array([p.max(0) for p in projected])
    size=high-low;center=(high+low)/2
    body=int(np.argmax(size[:,1]*size[:,2]))
    # Dense handle vertices can bias a whole-group PCA away from the actual
    # slab normal. Measure the broad leaf mesh itself before testing coaxiality.
    xy=np.asarray(clouds[body])[:,:2]
    eigenvalues,eigenvectors=np.linalg.eigh(np.cov((xy-xy.mean(0)).T))
    refined=eigenvectors[:,0]
    if refined@normal[:2]<0:refined=-refined
    # Ornamented panel outlines need not have a PCA axis exactly normal to the
    # slab. Thin, approximately circular hardware surfaces directly define the
    # shaft normal; combine their evidence instead of tilting the shaft with
    # the decorative panel's point distribution.
    hardware_normals=[]
    for cloud in clouds:
        points=np.asarray(cloud,dtype=float)
        if len(points)<4 or np.ptp(points,axis=0).max()>.3:continue
        values,vectors=np.linalg.eigh(np.cov((points-points.mean(0)).T))
        if values[1]<=1e-12 or values[0]>.2*values[1] or values[1]<.55*values[2]:continue
        candidate=vectors[:,0]
        if abs(candidate[2])>.05 or abs(candidate[:2]@normal[:2])<.95:continue
        candidate=candidate[:2]/np.linalg.norm(candidate[:2])
        if candidate@normal[:2]<0:candidate=-candidate
        hardware_normals.append(candidate)
    if hardware_normals:
        refined=np.median(hardware_normals,axis=0);refined/=np.linalg.norm(refined)
    normal=np.r_[refined,0.];tangent=np.cross([0.,0.,1.],normal)
    basis=np.stack([normal,tangent,[0.,0.,1.]])
    projected=[np.asarray(p)@basis.T for p in clouds]
    low=np.array([p.min(0) for p in projected]);high=np.array([p.max(0) for p in projected])
    size=high-low;center=(high+low)/2
    body=int(np.argmax(size[:,1]*size[:,2]))
    # A decorated/glazed leaf can be split into narrow meshes. The widest
    # single panel is not the complete door: use the whole exported leaf span
    # for the free edge and hardware size filters.
    width=float(high[:,1].max()-low[:,1].min())
    height=float(high[:,2].max()-low[:,2].min())
    if width<=0 or height<=0:return dict(status='pending_handle_geometry_review',reason='body_extent_measurement_pending')
    tall=size[:,2]>=.5*height
    if not tall.any():tall[body]=True
    slab_low=float(low[tall,0].min());slab_high=float(high[tall,0].max())
    mid=(slab_low+slab_high)/2;half=(slab_high-slab_low)/2
    hinge_t=float(np.asarray(hinge_world)@tangent)
    free=max((low[:,1].min(),high[:,1].max()),key=lambda value:abs(value-hinge_t))
    free_sign=np.sign(free-hinge_t)
    near_free=np.abs(center[:,1]-free)<.55*width
    hardware=near_free&(size[:,1]<.55*width)&(size[:,2]<.35*height)
    outer=np.max(np.maximum(np.abs(low[:,0]-mid),np.abs(high[:,0]-mid))[hardware],initial=half)
    if outer<=half+.001:return dict(status='pending_handle_geometry_review',reason='no_resolved_protruding_hardware')
    threshold=half+.30*(outer-half)
    protruding=hardware&(np.abs(center[:,0]-mid)>threshold)
    # A shaft parallel to the door normal has approximately circular radial
    # extents, unlike the long lever or flat escutcheon. These are candidate
    # tests, not claims of original authored rigid-body membership.
    radial_small=np.minimum(size[:,1],size[:,2]);radial_large=np.maximum(size[:,1],size[:,2])
    round_radial=hardware&(radial_small>1e-7)&(radial_large<=1.4*radial_small)
    # A shaft sits next to the leaf, behind the outer lever. Requiring it to
    # protrude as far as the lever discards an otherwise clear axis pair.
    outside_extent=np.maximum(np.abs(low[:,0]-mid),np.abs(high[:,0]-mid))
    shafts=hardware&round_radial&(outside_extent>half+.0001)&(np.abs(center[:,0]-mid)>.5*half)&(size[:,0]>=.5*radial_large)
    caps=hardware&round_radial&(np.abs(center[:,0]-mid)>.25*half)&(size[:,0]<=.15*radial_large)
    pairs=[]
    for tier,mask in enumerate((shafts,caps)):
        positive=np.flatnonzero(mask&(center[:,0]>mid));negative=np.flatnonzero(mask&(center[:,0]<mid))
        for a in positive:
            for b in negative:
                distance=float(np.linalg.norm(center[a,1:]-center[b,1:]))
                tolerance=max(.001,min(.005,.15*max(radial_large[a],radial_large[b])))
                if distance<=tolerance:
                    pairs.append((tier,distance,-float(size[a,0]+size[b,0]),int(a),int(b)))
    if not pairs:
        return dict(status='pending_handle_geometry_review',reason='opposed_coaxial_shafts_not_resolved',
            main_leaf_mesh_index=body,protruding_mesh_indices=np.flatnonzero(protruding).tolist(),shaft_candidate_indices=np.flatnonzero(shafts).tolist())
    pairs.sort();accepted=None
    for tier,_,_,a,b in pairs:
        radial=(center[a,1:]+center[b,1:])/2
        if abs(radial[0]-free)>=abs(radial[0]-hinge_t):continue
        # Keep separate hardware sets at other heights (extra locks, ornaments).
        diameter=max(size[a,1],size[a,2],size[b,1],size[b,2])
        band=protruding&(np.abs(center[:,2]-radial[1])<diameter*3)&(size[:,2]<=max(.08,diameter*3))
        levers=band&(size[:,1]>=1.5*size[:,2])&(size[:,1]>=max(.025,diameter*1.25))
        if not levers.any():continue
        # A horizontal ornament elsewhere on the slab does not attach to this
        # root. Both sides must have an actual lever reaching the axis region.
        reach=np.sqrt(np.sum(np.maximum(np.maximum(low[:,1:]-radial,radial-high[:,1:]),0.)**2,axis=1))
        connected_levers=levers&(reach<=max(.012,.5*diameter))
        if not (np.any(connected_levers&(center[:,0]>mid)) and np.any(connected_levers&(center[:,0]<mid))):continue
        levers=connected_levers
        attached=band&(reach<=max(.015,.75*diameter))
        chosen=np.flatnonzero(attached)
        if not len(chosen):continue
        chosen=np.unique(np.r_[chosen,a,b])
        # Dense shaft/escutcheon vertices must not cancel the actual lever's
        # direction. Use elongated lever geometry, excluding tall backplates.
        lever_delta=float(np.average(center[levers,1]-radial[0],weights=size[levers,1]))
        if abs(lever_delta)>=.005:
            accepted=(a,b,radial,chosen,lever_delta,tier);break
    if accepted is None:
        return dict(status='pending_handle_geometry_review',reason='coaxial_pairs_have_no_resolved_lever_press_direction')
    a,b,radial,chosen,lever_delta,tier=accepted
    pivot_local=np.array([mid,*radial]);pivot=pivot_local@basis
    axis=normal*(-1. if np.cross(normal,tangent*lever_delta)[2]>0 else 1.)
    return dict(status='geometry_binding_proposal',handle_mesh_indices=chosen.tolist(),shaft_pair=[a,b],
        handle_pivot_world_m=pivot.tolist(),handle_axis_world=axis.tolist(),
        shaft_radial_center_m=radial.tolist(),shaft_coaxial_error_m=float(np.linalg.norm(center[a,1:]-center[b,1:])),
        main_leaf_mesh_index=body,normal_xy=normal[:2].tolist(),free_edge_tangent_m=float(free),axis_evidence='opposed_shafts' if tier==0 else 'opposed_circular_endcaps',
        selection_evidence=dict(body_width_m=float(width),body_height_m=float(height),body_half_thickness_m=float(half),
            outer_hardware_extent_m=float(outer),protrusion_selection_threshold_m=float(threshold)),
        geometry_unchanged=True,body_ownership_is_proposed_not_authored=True,physical_validation_complete=False)
