"""Common normal-only correction for a complete two-sided handle assembly.

The original checkpoint stays immutable. This proposes a single translation;
never resize the panel, separate the two handles, or repair unmatched geometry.
"""
import numpy as np


def triangulate(points,faces):
    indices=np.array([(f[0],f[j],f[j+1]) for f in faces for j in range(1,len(f)-1)],dtype=int)
    return np.asarray(points)[indices] if len(indices) else np.empty((0,3,3))


def normal_hits(tris,t,z):
    a=tris[:,0];e1=tris[:,1]-a;e2=tris[:,2]-a
    det=e1[:,1]*e2[:,2]-e1[:,2]*e2[:,1];valid=abs(det)>1e-12
    inv=np.zeros(len(det));inv[valid]=1/det[valid];dt=t-a[:,1];dz=z-a[:,2]
    u=(dt*e2[:,2]-dz*e2[:,1])*inv;v=(dz*e1[:,1]-dt*e1[:,2])*inv
    valid&=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
    return (a[:,0]+u*e1[:,0]+v*e2[:,0])[valid]


def infer_bound_mount_correction(clouds, faces, basis_world, proposal):
    """Measure installation after semantic parts are known, not by Mesh count.

    Opposing face subsets of one source Mesh are separate measured parts.
    Structural panel tiles are aggregated only for ray queries. Neither
    operation changes source geometry or permits a partial hardware move.
    """
    basis = np.asarray(basis_world)
    local = [np.asarray(p) @ basis.T for p in clouds]
    sizes = np.array([np.ptp(p, axis=0) for p in local])
    extent = np.ptp(np.concatenate(local), axis=0)
    virtual, polygons, origins, required, panels, sides, backing = [], [], [], [], [], [], []
    pivot_local = np.asarray(proposal['handle_pivot_world_m']) @ basis.T
    for i, (points, fs) in enumerate(zip(clouds, faces)):
        parts = proposal.get('handle_face_partitions', {}).get(str(i))
        if parts:
            for body in ('door_panel', 'door_handle'):
                for side in (-1, 1):
                    chosen = [f for part in parts if part['body'] == body and part['side'] == side
                              for f in part['face_indices']]
                    if not chosen:
                        continue
                    indices = np.unique(np.concatenate([fs[j] for j in chosen]))
                    remap = {int(old): new for new, old in enumerate(indices)}
                    virtual.append(np.asarray(points)[indices])
                    polygons.append([np.array([remap[int(k)] for k in fs[j]]) for j in chosen])
                    origins.append([i])
                    sides.append(side)
                    if body == 'door_handle':
                        required.append(len(virtual)-1)
                    else:
                        backing.append(len(virtual)-1)
        elif sizes[i, 2] > .20*extent[2] or sizes[i, 1] > .35*extent[1]:
            panels.append(i)
        else:
            virtual.append(points); polygons.append(fs); origins.append([i])
            sides.append(1 if np.mean(local[i][:,0]) >= pivot_local[0] else -1)
            if i in proposal['handle_mesh_indices']:
                required.append(len(virtual)-1)
    offset, panel_faces = 0, []
    for i in panels:
        panel_faces.extend([np.asarray(f)+offset for f in faces[i]])
        offset += len(clouds[i])
    if panels:
        virtual.append(np.concatenate([clouds[i] for i in panels]))
        polygons.append(panel_faces); origins.append(panels)
        sides.append(0)
    fit = infer_mount_correction(virtual, polygons, basis, proposal['handle_pivot_world_m'], required, sides, backing)
    virtual_owned = fit.get('hardware_mesh_indices', [])
    fit['hardware_mesh_indices'] = sorted({i for j in virtual_owned for i in origins[j]})
    fit['measurement_stage'] = 'after_handle_face_ownership'
    fit['measurement_part_source_indices'] = origins
    fit['aggregated_panel_source_indices'] = panels
    fit['measurement_only_partitioning'] = True
    return fit


def infer_mount_correction(clouds,faces,basis_world,pivot_world,required_mesh_indices=(),part_sides=None,backing_part_indices=()):
    basis=np.asarray(basis_world);points=[np.asarray(p)@basis.T for p in clouds]
    sizes=np.array([np.ptp(p,axis=0) for p in points]);centers=np.array([(p.min(0)+p.max(0))/2 for p in points])
    allp=np.concatenate(points);height=np.ptp(allp[:,2]);width=np.ptp(allp[:,1]);pivot=np.asarray(pivot_world)@basis.T
    broad=(sizes[:,2]>.45*height)|(sizes[:,1]>.55*width)
    hardware=(~broad)&(sizes[:,0]<.30)&(sizes[:,2]<.45)&(np.abs(centers[:,1]-pivot[1])<.20)&(np.abs(centers[:,2]-pivot[2])<.22)
    owned=np.flatnonzero(hardware).tolist()
    def pending(reason,**extra):return dict(status='exception',reason=reason,hardware_mesh_indices=owned,**extra)
    if not set(required_mesh_indices).issubset(owned):return pending('selected_handle_extends_outside_measured_hardware_cluster')
    if not owned:return pending('no_isolated_handle_assembly')
    if not broad.any():return pending('panel_surface_not_isolated_from_tiled_geometry')
    triangles=[triangulate(p,f) for p,f in zip(points,faces)]
    panel=np.concatenate([triangles[i] for i in np.flatnonzero(broad)])
    layers=[]
    for i in owned:
        tri=triangles[i]
        if not len(tri):continue
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)*.5
        normality=np.zeros(len(area));ok=area>1e-9;normality[ok]=abs(cross[ok,0])/(2*area[ok])
        valid=(normality>.995)&(area>1e-8)&(np.ptp(tri[:,:,0],axis=1)<.001)
        tri=tri[valid];area=area[valid]
        if not len(tri):continue
        ns=tri[:,:,0].mean(1);order=np.argsort(ns);groups=np.split(order,np.flatnonzero(np.diff(ns[order])>.0005)+1)
        for group in groups:
            patches=tri[group];weight=area[group].sum();lo=patches.min((0,1));hi=patches.max((0,1));extent=hi-lo;c=(lo+hi)/2
            if weight<.0001 or min(extent[1:])<.018:continue
            if abs(c[1]-pivot[1])>.045 or abs(c[2]-pivot[2])>.09:continue
            layers.append(dict(mesh=i,n=float(np.average(ns[group],weights=area[group])),area=float(weight),low=lo,high=hi,tri=patches))
    # Long escutcheons may have curved/stepped rear contact rims: their
    # largest planar patch is often the decorative FRONT. Use the complete
    # source backplate envelope, not a front-facing plane-area proxy.
    plates=[]
    for i in owned:
        n,t,z=sizes[i]
        separate=.09<z<.40 and .015<t<.13 and n<.04
        merged=i in required_mesh_indices and .12<z<.40 and .075<t<.30 and n<.20
        if separate or merged:
            pts=points[i];ends=pts[(pts[:,2]<pts[:,2].min()+.2*z)|(pts[:,2]>pts[:,2].max()-.2*z)]
            if not len(ends):continue
            plo,phi=ends.min(0),ends.max(0)
            plates.append(dict(mesh=i,n=float(centers[i,0]),area=float((phi[1]-plo[1])*z),low=plo,high=phi,points=pts,tri=triangles[i]))
    envelope=False
    if plates:
        large=max(p['area'] for p in plates);plates=[p for p in plates if p['area']>=.6*large]
        if len(plates)>=2 and (part_sides is not None or max(p['n'] for p in plates)-min(p['n'] for p in plates)>.015):
            split=(min(p['n'] for p in plates)+max(p['n'] for p in plates))/2
            lower=[p for p in plates if (part_sides[p['mesh']]==-1 if part_sides is not None else p['n']<split)];upper=[p for p in plates if (part_sides[p['mesh']]==1 if part_sides is not None else p['n']>=split)]
            if lower and upper:
                left=max(lower,key=lambda p:p['points'][:,0].max());right=min(upper,key=lambda p:p['points'][:,0].min())
                left=dict(left,n=float(left['points'][:,0].max()));right=dict(right,n=float(right['points'][:,0].min()))
                envelope=True
    if not envelope:
        preferred=[l for l in layers if l['mesh'] in backing_part_indices]
        if part_sides is not None and all(any(part_sides[l['mesh']]==side for l in preferred) for side in (-1,1)):
            layers=preferred
        if len(layers)<2:return pending('opposed_mounting_back_faces_not_measured')
        maxarea=max(l['area'] for l in layers);layers=[l for l in layers if l['area']>=.30*maxarea]
        ns=np.array([l['n'] for l in layers]);areas=np.array([l['area'] for l in layers]);means=np.array([ns.min(),ns.max()])
        if np.ptp(means)<.015 and part_sides is None:return pending('only_one_side_has_supported_mounting_face')
        for _ in range(12):
            labels=np.argmin(abs(ns[:,None]-means[None,:]),axis=1)
            if not all((labels==j).any() for j in (0,1)):return pending('opposed_face_clustering_failed')
            updated=np.array([np.average(ns[labels==j],weights=areas[labels==j]) for j in (0,1)])
            if np.max(abs(updated-means))<1e-9:break
            means=updated
        lower=[l for l,label in zip(layers,labels) if label==0];upper=[l for l,label in zip(layers,labels) if label==1]
        if part_sides is not None:
            lower=[l for l in layers if part_sides[l['mesh']]==-1]
            upper=[l for l in layers if part_sides[l['mesh']]==1]
            if not lower or not upper:return pending('opposed_mounting_back_faces_not_measured')
        lower=[l for l in lower if l['area']>=.5*max(x['area'] for x in lower)]
        upper=[l for l in upper if l['area']>=.5*max(x['area'] for x in upper)]
        left=max(lower,key=lambda l:l['n']);right=min(upper,key=lambda l:l['n'])
        if right['n']-left['n']<.015 and part_sides is None:return pending('mounting_faces_do_not_bracket_panel')
    if right['n']-left['n']<.015 and part_sides is None:return pending('mounting_faces_do_not_bracket_panel')
    if left['mesh']==right['mesh']:return pending('opposed_mounting_faces_belong_to_same_mesh')
    plate_low=np.minimum(left['low'][1:],right['low'][1:])
    plate_high=np.maximum(left['high'][1:],right['high'][1:])
    owned=sorted(set(required_mesh_indices)|{left['mesh'],right['mesh']}|{i for i in owned if np.all(points[i][:,1:].min(0)>=plate_low-.015) and np.all(points[i][:,1:].max(0)<=plate_high+.015)})
    lo=np.maximum(left['low'][1:],right['low'][1:]);hi=np.minimum(left['high'][1:],right['high'][1:]);span=hi-lo
    if np.min(span)<.015:return pending('opposed_mounting_footprints_do_not_overlap')
    lc=(left['low'][1:]+left['high'][1:])/2;rc=(right['low'][1:]+right['high'][1:])/2
    if np.linalg.norm(lc-rc)>.012:return pending('opposed_mounting_faces_have_tangent_or_height_offset')
    samples=[]
    for t in np.linspace(lo[0]+.12*span[0],hi[0]-.12*span[0],5):
        for z in np.linspace(lo[1]+.12*span[1],hi[1]-.12*span[1],7):
            a=normal_hits(left['tri'],t,z);b=normal_hits(right['tri'],t,z);leaf=normal_hits(panel,t,z)
            if not len(a) or not len(b) or len(leaf)<2:continue
            low,high=float(leaf.min()),float(leaf.max())
            if high-low<.003:continue
            base_low,base_high=(left['n'],right['n']) if envelope else (float(np.median(a)),float(np.median(b)))
            samples.append(dict(t_m=float(t),z_m=float(z),panel_low_m=low,panel_high_m=high,base_low_m=base_low,base_high_m=base_high,required_low_shift_m=low-base_low,required_high_shift_m=high-base_high))
    face_evidence=dict(method='source_backplate_inner_envelope' if envelope else 'planar_mounting_back_faces',low_mesh_index=left['mesh'],high_mesh_index=right['mesh'],low_normal_m=left['n'],high_normal_m=right['n'],low_face_area_m2=left['area'],high_face_area_m2=right['area'])
    if len(samples)<8:return pending('insufficient_shared_panel_and_base_surface_samples',mounting_faces=face_evidence,samples=samples)
    shifts=np.array([[s['required_low_shift_m'],s['required_high_shift_m']] for s in samples]);delta=float(np.mean(shifts));residual=shifts-delta
    q95=float(np.quantile(abs(residual),.95));worst=float(abs(residual).max());before=float(np.quantile(abs(shifts),.95))
    evidence=dict(mounting_faces=face_evidence,samples=samples,proposed_normal_shift_m=delta,residual_p95_m=q95,residual_max_m=worst,before_p95_m=before,basis_world=basis.tolist())
    if abs(delta)>.08:return pending('required_translation_exceeds_8cm',**evidence)
    # Equal-weight least squares over both measured mounting faces. A common
    # translation removes positional bias without altering the source span.
    mismatch=q95>.001 or worst>.002
    if not mismatch and before<=.001:delta=0.
    if abs(delta)<1e-10:delta=0.
    gaps=np.column_stack((shifts[:,0]-delta,delta-shifts[:,1]))
    status=('normal_translation_best_fit' if delta else 'already_centered_with_residual') if mismatch else ('normal_translation_accepted' if delta else 'already_aligned')
    return dict(status=status,hardware_mesh_indices=owned,translation_world_m=(delta*basis[0]).tolist(),normal_shift_m=delta,fully_seated=not mismatch,residual_requires_review=mismatch,source_gap_max_m=float(max(0.,gaps.max())),source_inset_max_m=float(max(0.,(-gaps).max())),signed_mounting_gaps_m=gaps.tolist(),fit_objective='equal_weight_least_squares_both_mounting_faces',residual_rms_m=float(np.sqrt(np.mean((shifts-delta)**2))),source_spacing_unchanged=True,relative_handle_placement_preserved=True,panel_geometry_changed=False,**evidence)


def save_mount_corrected_checkpoint(record,original_checkpoint,fit,output_folder):
    """Translate source Xforms only, preserving every local geometry attribute."""
    import copy,json
    from pathlib import Path
    from pxr import Usd,UsdGeom,Gf
    from .source_geometry import audit_saved_geometry
    if fit['status'] not in ('normal_translation_accepted','normal_translation_best_fit'):raise ValueError('correction_requires_measured_mounting_faces')
    original_checkpoint=Path(original_checkpoint);output_folder=Path(output_folder);output_folder.mkdir(parents=True,exist_ok=True)
    original=Usd.Stage.Open(record['geometry_usd']);geometry=output_folder/(record['asset_id'].split(':')[-1]+'.usdc')
    original.Flatten().Export(str(geometry));stage=Usd.Stage.Open(str(geometry));cache=UsdGeom.XformCache();updated=copy.deepcopy(record)
    moving=[r for r in updated['meshes'] if r['role']=='moving_leaf_including_hardware']
    paths={moving[i]['source_prim'] for i in fit['hardware_mesh_indices']};translation=np.asarray(fit['translation_world_m'])
    for row in updated['meshes']:
        if row['source_prim'] not in paths:continue
        prim=stage.GetPrimAtPath(row['destination_prim']);world=np.asarray(cache.GetLocalToWorldTransform(prim)).copy();world[3,:3]+=translation
        parent=cache.GetLocalToWorldTransform(prim.GetParent());matrix=Gf.Matrix4d(*world.reshape(-1).tolist())
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(matrix*parent.GetInverse());row['world_transform']=world.tolist()
    stage.GetRootLayer().Save();updated['geometry_usd']=str(geometry)
    updated['mount_correction']=dict(original_checkpoint=str(original_checkpoint),moved_source_prims=sorted(paths),translation_world_m=translation.tolist(),fit=fit,source_mesh_geometry_changed=False,source_placement_changed=True)
    updated['saved_geometry_audit']=audit_saved_geometry(Usd.Stage.Open(str(geometry)),updated)
    updated['mount_translation_audit']=audit_mount_translation(Usd.Stage.Open(str(geometry)),updated)
    path=output_folder/(record['asset_id'].split(':')[-1]+'.json');path.write_text(json.dumps(updated,indent=2)+'\n')
    return updated,path


def audit_mount_translation(stage,record):
    import json
    from pathlib import Path
    from pxr import UsdGeom
    from .source_geometry import mesh_digest
    correction=record['mount_correction'];original=json.loads(Path(correction['original_checkpoint']).read_text());by={r['source_prim']:r for r in original['meshes']};moved=set(correction['moved_source_prims']);translation=np.asarray(correction['translation_world_m']);cache=UsdGeom.XformCache();maxerr=0.;stationary=0.
    for row in record['meshes']:
        source=by[row['source_prim']];prim=stage.GetPrimAtPath(row['destination_prim']);assert mesh_digest(prim)==source['geometry_sha256']
        actual=np.asarray(cache.GetLocalToWorldTransform(prim));expected=np.asarray(source['world_transform']).copy()
        if row['source_prim'] in moved:expected[3,:3]+=translation
        current_side=record.get('side_alignment_correction',{}).get('translations_by_source_prim',{}).get(row['source_prim'],[0.,0.,0.])
        previous_side=original.get('side_alignment_correction',{}).get('translations_by_source_prim',{}).get(row['source_prim'],[0.,0.,0.])
        side_delta=np.asarray(current_side)-np.asarray(previous_side)
        expected[3,:3]+=side_delta
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());error=float(np.max(abs((points@actual[:3,:3]+actual[3,:3])-(points@expected[:3,:3]+expected[3,:3]))))
        maxerr=max(maxerr,error)
        if row['source_prim'] not in moved and not np.any(side_delta):stationary=max(stationary,error)
    if maxerr>1e-7:raise ValueError('mount_correction_changed_geometry_or_nonhandle_placement')
    basis=np.asarray(correction['fit']['basis_world']);local=translation@basis.T
    if np.max(abs(local[1:]))>1e-9:raise ValueError('mount_correction_not_purely_normal')
    return dict(status='passed',moved_meshes=len(moved),local_geometry_hashes_unchanged=True,max_authorized_transform_error_m=maxerr,max_nonhandle_displacement_m=stationary,tangent_translation_m=float(local[1]),height_translation_m=float(local[2]),two_sided_relative_placement_unchanged=True)
