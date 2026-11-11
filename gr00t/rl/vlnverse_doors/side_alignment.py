"""Align opposing handle installations by translating each complete side assembly.

Unlike normal-only seating, this explicitly corrects tangential/height mismatch.
No rotations, scaling, door/frame changes, or source asset edits are allowed.
"""
import numpy as np


def infer_side_alignment(clouds,basis,proposal,tolerance_m=.001):
    basis=np.asarray(basis);points=[np.asarray(p)@basis.T for p in clouds];sizes=np.array([np.ptp(p,axis=0) for p in points]);centers=np.array([(p.min(0)+p.max(0))/2 for p in points]);allp=np.concatenate(points);height=np.ptp(allp[:,2]);width=np.ptp(allp[:,1])
    if 'internal_root_evidence' not in proposal:
        proposal=dict(proposal)
        mid=float(np.mean(centers[np.array(proposal['shaft_pair']),0]));evidence={}
        for i in proposal['shaft_pair']:
            side=1 if centers[i,0]>mid else -1;evidence[str(side)]=dict(radial_center_m=centers[i,1:].tolist())
        proposal['internal_root_evidence']=evidence
        proposal['handle_face_partitions']={str(i):[dict(side=1 if centers[i,0]>mid else -1)] for i in proposal['handle_mesh_indices']}
    evidence=proposal['internal_root_evidence'];roots={s:np.array(evidence[str(s)]['radial_center_m']) for s in (-1,1)};anchor_meshes={}
    # Prefer an independently measured shaft itself over an average of curved
    # lever sections when an explicit coaxial shaft component exists.
    for side in (-1,1):
        candidates=[]
        for key,parts in proposal['handle_face_partitions'].items():
            i=int(key);size=sizes[i]
            if not any(p['side']==side for p in parts):continue
            if .006<min(size[1:]) and max(size[1:])<.06 and .65<size[1]/size[2]<1.5 and size[0]>=.5*max(size[1:]) and np.linalg.norm(centers[i,1:]-roots[side])<.006:
                if len({p['side'] for p in parts})==1:candidates.append(i)
        if candidates:
            i=max(candidates,key=lambda j:sizes[j,0]);roots[side]=centers[i,1:];anchor_meshes[str(side)]=i
    error=float(np.linalg.norm(roots[1]-roots[-1]));target=(roots[1]+roots[-1])/2
    if error<=tolerance_m:return dict(status='already_aligned',before_axis_offset_m=error)
    if error>.02:return dict(status='exception',reason='side_installation_offset_exceeds_2cm',before_axis_offset_m=error)
    selected=[int(k) for k in proposal['handle_face_partitions']];hp=np.concatenate([points[i] for i in selected]);mid=(hp[:,0].min()+hp[:,0].max())/2
    broad=(sizes[:,2]>.45*height)|(sizes[:,1]>.55*width);owned={};sides={}
    for side in (-1,1):
        # A complete backing footprint establishes ownership of the associated
        # lock plates, backing layers, shaft and lever on this side.
        plates=[i for i,p in enumerate(points) if not broad[i] and side*(centers[i,0]-mid)>0 and .09<sizes[i,2]<.40 and .015<sizes[i,1]<.13 and sizes[i,0]<.04 and abs(centers[i,1]-roots[side][0])<.04 and abs(centers[i,2]-roots[side][1])<.18]
        if not plates:return dict(status='exception',reason='complete_side_backplate_footprint_not_measured',side=side)
        low=np.min([points[i][:,1:].min(0) for i in plates],axis=0);high=np.max([points[i][:,1:].max(0) for i in plates],axis=0)
        chosen={i for i,p in enumerate(points) if not broad[i] and sizes[i,0]<.20 and side*(centers[i,0]-mid)>0 and np.all(p[:,1:].min(0)>=low-.015) and np.all(p[:,1:].max(0)<=high+.015)}|set(plates)
        for key,parts in proposal['handle_face_partitions'].items():
            if any(p['side']==side for p in parts):
                if len({p['side'] for p in parts})!=1:return dict(status='exception',reason='side_alignment_requires_prepartitioned_shared_mesh')
                chosen.add(int(key))
        if any(i in owned for i in chosen):return dict(status='exception',reason='overlapping_side_assembly_ownership')
        delta_local=np.r_[0.,target-roots[side]];delta_world=delta_local@basis
        for i in chosen:owned[i]=delta_world.tolist()
        sides[str(side)]=dict(mesh_indices=sorted(chosen),root_before_t_z_m=roots[side].tolist(),root_after_t_z_m=target.tolist(),translation_local_n_t_z_m=delta_local.tolist(),translation_world_m=delta_world.tolist(),backplate_mesh_indices=plates)
    return dict(status='side_installations_aligned',basis_world=basis.tolist(),before_axis_offset_m=error,after_axis_offset_m=0.,anchor_mesh_indices=anchor_meshes,sides=sides,translations_by_mesh_index={str(i):d for i,d in owned.items()},normal_positions_unchanged=True,each_side_internal_placement_preserved=True,panel_frame_and_hinge_unchanged=True)


def save_side_aligned_checkpoint(record,original_checkpoint,fit,output_folder):
    import copy,json
    from pathlib import Path
    from pxr import Usd,UsdGeom,Gf
    from .source_geometry import audit_saved_geometry
    if fit['status']!='side_installations_aligned':raise ValueError('side_alignment_not_measured')
    folder=Path(output_folder);folder.mkdir(parents=True,exist_ok=True);name=record['asset_id'].split(':')[-1];usd=folder/(name+'.usdc');source=Usd.Stage.Open(record['geometry_usd']);source.Flatten().Export(str(usd));stage=Usd.Stage.Open(str(usd));updated=copy.deepcopy(record);cache=UsdGeom.XformCache();moving=[r for r in updated['meshes'] if r['role']=='moving_leaf_including_hardware'];deltas={moving[int(i)]['source_prim']:d for i,d in fit['translations_by_mesh_index'].items()}
    for row in updated['meshes']:
        if row['source_prim'] not in deltas:continue
        prim=stage.GetPrimAtPath(row['destination_prim']);world=np.asarray(cache.GetLocalToWorldTransform(prim)).copy();world[3,:3]+=deltas[row['source_prim']];parent=cache.GetLocalToWorldTransform(prim.GetParent());UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*world.reshape(-1).tolist())*parent.GetInverse());row['world_transform']=world.tolist()
    stage.GetRootLayer().Save();updated['geometry_usd']=str(usd);updated['side_alignment_correction']=dict(original_checkpoint=str(original_checkpoint),translations_by_source_prim=deltas,fit=fit);updated['saved_geometry_audit']=audit_saved_geometry(stage,updated);updated['side_alignment_audit']=audit_side_alignment(stage,updated);path=folder/(name+'.json');path.write_text(json.dumps(updated,indent=2)+'\n');return updated,path


def audit_side_alignment(stage,record):
    import json
    from pathlib import Path
    from pxr import UsdGeom
    from .source_geometry import mesh_digest
    correction=record['side_alignment_correction'];original=json.loads(Path(correction['original_checkpoint']).read_text());source={r['source_prim']:r for r in original['meshes']};deltas=correction['translations_by_source_prim'];basis=np.asarray(correction['fit']['basis_world']);cache=UsdGeom.XformCache();error=0.;stationary=0.;normal=0.
    for row in record['meshes']:
        old=source[row['source_prim']];prim=stage.GetPrimAtPath(row['destination_prim']);assert mesh_digest(prim)==old['geometry_sha256'];expected=np.asarray(old['world_transform']).copy();delta=np.array(deltas.get(row['source_prim'],[0.,0.,0.]));expected[3,:3]+=delta
        # Normal seating may be applied before or after side alignment.
        for saved,sign in ((record,1.),(original,-1.)):
            mount=saved.get('mount_correction',{})
            if row['source_prim'] in mount.get('moved_source_prims',[]):
                expected[3,:3]+=sign*np.asarray(mount['translation_world_m'])
        actual=np.asarray(cache.GetLocalToWorldTransform(prim));points=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get());err=float(abs((points@actual[:3,:3]+actual[3,:3])-(points@expected[:3,:3]+expected[3,:3])).max());error=max(error,err);normal=max(normal,abs(float(delta@basis[0])))
        if row['source_prim'] not in deltas:stationary=max(stationary,err)
        if row['source_prim'] in deltas and row['role']!='moving_leaf_including_hardware':raise ValueError('side_alignment_moved_frame')
    if error>1e-8 or normal>1e-9:raise ValueError('unauthorized_side_alignment_geometry_change')
    moving=[r for r in record['meshes'] if r['role']=='moving_leaf_including_hardware'];centers=[]
    for side,i in correction['fit']['anchor_mesh_indices'].items():
        prim=stage.GetPrimAtPath(moving[i]['destination_prim']);p=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get());xf=np.array(cache.GetLocalToWorldTransform(prim));projected=(p@xf[:3,:3]+xf[3,:3])@basis.T;centers.append(((projected.min(0)+projected.max(0))/2)[1:])
    axis_error=float(np.linalg.norm(centers[0]-centers[1])) if len(centers)==2 else None
    if axis_error is not None and axis_error>1e-8:raise ValueError('corrected_shaft_centers_still_misaligned')
    return dict(status='passed',max_authorized_transform_error_m=error,max_stationary_displacement_m=stationary,max_normal_translation_m=normal,measured_shaft_axis_offset_after_m=axis_error,source_local_geometry_hashes_unchanged=True)
