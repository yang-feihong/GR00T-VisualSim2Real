"""Generate candidates for the accepted atlas set; never run robot/physics jobs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed


def generate_one(item):
    import numpy as np
    from pxr import Usd,UsdGeom
    from gr00t.rl.vlnverse_doors.source_geometry import extract_source_geometry,audit_saved_geometry
    from gr00t.rl.vlnverse_doors.handle_binding import infer_handle_binding
    from gr00t.rl.vlnverse_doors.auxiliary_binding import assign_auxiliary
    from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation,audit_native_initial_geometry
    asset,structure,selection,root,output,latch,correct_mount=item
    root=Path(root);output=Path(output);key=asset['asset_id'];scene,name=key.split(':')
    folder=output/scene;folder.mkdir(parents=True,exist_ok=True)
    result=dict(asset_id=key,scene_id=scene,label=selection['D_label'],source_prim=asset['source_prim'],
                source_structure=structure,source_geometry_changed=False,physics_executed=False,
                robot_workflow_changed=False,runtime_registry_modified=False,asset_rejected=False,
                physical_validation_complete=False,complete_adaptation_verified=False)
    phase='source_geometry'
    try:
        checkpoint=root/'source_geometry_v1'/scene/(name+'.json')
        record=json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        if record is None or record['structure'].get('leaf_group')!=structure['leaf_group']:
            source=Usd.Stage.Open(asset['source_usd']);source.SetEditTarget(source.GetSessionLayer())
            destination=Usd.Stage.CreateInMemory()
            record=extract_source_geometry(source,asset,destination,structure=structure)
            bank=output/'source_geometry'/scene;bank.mkdir(parents=True,exist_ok=True)
            geometry=bank/(name+'.usdc');destination.GetRootLayer().Export(str(geometry))
            record['geometry_usd']=str(geometry)
            record['saved_geometry_audit']=audit_saved_geometry(Usd.Stage.Open(str(geometry)),record)
            checkpoint=bank/(name+'.json');checkpoint.write_text(json.dumps(record,indent=2)+'\n')
        result['source_checkpoint']=str(checkpoint)
        stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache()
        result['source_geometry_audit']=audit_saved_geometry(stage,record)
        primary=[m for m in asset['hinge_markers'] if m['path']==structure['hinge_marker']]
        if len(primary)!=1:raise ValueError('primary_passage_hinge_not_unique')
        working=dict(record,structure=structure,hinge_markers=primary)
        result['all_original_hinge_markers']=record['hinge_markers']
        group=next(g for g in asset['groups'] if g['path']==structure['leaf_group'])
        meshes=[r for r in record['meshes'] if r['role']=='moving_leaf_including_hardware']
        clouds=[];faces=[]
        for row in meshes:
            prim=stage.GetPrimAtPath(row['destination_prim'])
            points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
            xf=np.asarray(cache.GetLocalToWorldTransform(prim));clouds.append(points@xf[:3,:3]+xf[3,:3])
            mesh=UsdGeom.Mesh(prim);ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());offset=0;polygons=[]
            for count in mesh.GetFaceVertexCountsAttr().Get():polygons.append(ids[offset:offset+count]);offset+=count
            faces.append(polygons)
        phase='handle_geometry'
        proposal=infer_handle_binding(clouds,group['principal_normal_xy'],primary[0]['world_position_m'])
        if correct_mount:
            from gr00t.rl.vlnverse_doors.plot_geometry import measure_plot_frame
            from gr00t.rl.vlnverse_doors.handle_evidence import describe_unresolved_hardware
            from gr00t.rl.vlnverse_doors.handle_mounting import infer_mount_correction,save_mount_corrected_checkpoint
            frame=measure_plot_frame(clouds,faces,group['principal_normal_xy'])
            if frame['status']=='measured':
                if proposal['status']=='geometry_binding_proposal':
                    pivot=proposal['handle_pivot_world_m'];required=proposal['handle_mesh_indices']
                else:
                    review=describe_unresolved_hardware(clouds,[r['source_prim'] for r in meshes],group['principal_normal_xy'],primary[0]['world_position_m'])
                    required=[e['mesh_index'] for e in review['evidence']]
                    selected_points=np.concatenate([clouds[i] for i in required]) if required else np.concatenate(clouds)
                    pivot=(selected_points.min(0)+selected_points.max(0))/2
                fit=infer_mount_correction(clouds,faces,frame['basis_world'],pivot,required)
            else:fit=dict(status='exception',reason='drawing_frame_not_resolved')
            result['mount_installation']=fit
            if fit['status'] in ('normal_translation_accepted','normal_translation_best_fit'):
                record,checkpoint=save_mount_corrected_checkpoint(record,checkpoint,fit,output/'mount_corrected_source_geometry'/scene)
                result.update(source_checkpoint=str(checkpoint),source_geometry_changed=True,source_mesh_geometry_changed=False,source_placement_changed=True)
                result['source_geometry_audit']=record['saved_geometry_audit'];result['mount_translation_audit']=record['mount_translation_audit']
                delta=np.asarray(fit['translation_world_m'])
                for i in fit['hardware_mesh_indices']:clouds[i]=clouds[i]+delta
                stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();meshes=[r for r in record['meshes'] if r['role']=='moving_leaf_including_hardware'];working=dict(record,structure=structure,hinge_markers=primary)
                proposal=infer_handle_binding(clouds,group['principal_normal_xy'],primary[0]['world_position_m'])
        if proposal['status']!='geometry_binding_proposal':
            from gr00t.rl.vlnverse_doors.handle_evidence import describe_unresolved_hardware
            review=describe_unresolved_hardware(clouds,[r['source_prim'] for r in meshes],group['principal_normal_xy'],primary[0]['world_position_m'])
            if review['category'] in ('paired_handles_share_one_mesh','separate_lever_mesh_axis_not_resolved','lever_and_backplate_share_mesh','compact_multiple_hardware_features','hardware_long_axis_not_in_leaf_tangent','hardware_shape_requires_further_review'):
                from gr00t.rl.vlnverse_doors.plot_geometry import measure_plot_frame
                from gr00t.rl.vlnverse_doors.internal_handle import infer_internal_handle_binding
                frame=measure_plot_frame(clouds,faces,group['principal_normal_xy'])
                if frame['status']=='measured':
                    proposal=infer_internal_handle_binding(clouds,faces,frame['basis_world'],primary[0]['world_position_m'],[e['mesh_index'] for e in review['evidence']])
                    result['internal_handle_source_category']=review['category']
        if (proposal.get('internal_root_evidence') or proposal.get('shaft_pair')) and proposal.get('shaft_coaxial_error_m',0)>.001:
            from gr00t.rl.vlnverse_doors.side_alignment import infer_side_alignment,save_side_aligned_checkpoint
            from gr00t.rl.vlnverse_doors.plot_geometry import measure_plot_frame
            frame=measure_plot_frame(clouds,faces,proposal['normal_xy']);was_internal=bool(proposal.get('internal_root_evidence'))
            alignment=infer_side_alignment(clouds,frame['basis_world'],proposal)
            result['side_alignment']=alignment
            if alignment['status']=='side_installations_aligned':
                record,checkpoint=save_side_aligned_checkpoint(record,checkpoint,alignment,output/'side_aligned_source_geometry'/scene)
                result.update(source_checkpoint=str(checkpoint),source_geometry_changed=True,source_mesh_geometry_changed=False,source_placement_changed=True,side_alignment_audit=record['side_alignment_audit'])
                result['source_geometry_audit']=record['saved_geometry_audit']
                for index,delta in alignment['translations_by_mesh_index'].items():clouds[int(index)]=clouds[int(index)]+np.asarray(delta)
                stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();meshes=[r for r in record['meshes'] if r['role']=='moving_leaf_including_hardware'];working=dict(record,structure=structure,hinge_markers=primary)
                if was_internal:proposal=infer_internal_handle_binding(clouds,faces,frame['basis_world'],primary[0]['world_position_m'],[e['mesh_index'] for e in review['evidence']])
                else:proposal=infer_handle_binding(clouds,group['principal_normal_xy'],primary[0]['world_position_m'])
                if proposal['status']=='geometry_binding_proposal' and len(alignment['anchor_mesh_indices'])==2:
                    proposal['root_section_fit_residual_m']=proposal['shaft_coaxial_error_m']
                    proposal['shaft_coaxial_error_m']=record['side_alignment_audit']['measured_shaft_axis_offset_after_m']
                    basis=np.asarray(frame['basis_world']);pivot=np.asarray(proposal['handle_pivot_world_m'])@basis.T;pivot[1:]=alignment['sides']['1']['root_after_t_z_m'];proposal['handle_pivot_world_m']=(pivot@basis).tolist()
                    proposal['handle_axis_world']=(basis[0]*(1 if np.dot(proposal['handle_axis_world'],basis[0])>0 else -1)).tolist();proposal['normal_xy']=basis[0,:2].tolist()
                    proposal['axis_evidence']='side_aligned_explicit_shaft_centers'
        if correct_mount and proposal['status']=='geometry_binding_proposal' and result.get('mount_installation',{}).get('status')=='exception':
            from gr00t.rl.vlnverse_doors.handle_mounting import infer_bound_mount_correction
            frame=measure_plot_frame(clouds,faces,proposal['normal_xy'])
            if frame['status']=='measured':
                fit=infer_bound_mount_correction(clouds,faces,frame['basis_world'],proposal)
                result['mount_installation_before_part_resolution']=result['mount_installation']
                result['mount_installation']=fit
                if fit['status'] in ('normal_translation_accepted','normal_translation_best_fit'):
                    record,checkpoint=save_mount_corrected_checkpoint(record,checkpoint,fit,output/'bound_mount_corrected_source_geometry'/scene)
                    result.update(source_checkpoint=str(checkpoint),source_geometry_changed=True,source_mesh_geometry_changed=False,source_placement_changed=True)
                    result['source_geometry_audit']=record['saved_geometry_audit'];result['mount_translation_audit']=record['mount_translation_audit']
                    delta=np.asarray(fit['translation_world_m'])
                    for i in fit['hardware_mesh_indices']:clouds[i]=clouds[i]+delta
                    proposal['handle_pivot_world_m']=(np.asarray(proposal['handle_pivot_world_m'])+delta).tolist()
                    stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();working=dict(record,structure=structure,hinge_markers=primary)
        result['handle_geometry_proposal']=proposal
        if proposal['status']!='geometry_binding_proposal':
            result.update(status='handle_geometry_unresolved',difficulty=proposal['reason'])
        else:
            sign=1 if selection['opening'].startswith('推断逆时针') else -1
            binding=dict(asset_id=key,scene_id=scene,source_prim=asset['source_prim'],
                         opening_world_z_sign=sign,probe_joint_limit_deg=12.,
                         opening_direction_evidence=str(output/'selection.json'),
                         handle_mesh_source_prims=[meshes[i]['source_prim'] for i in proposal['handle_mesh_indices']],
                         handle_pivot_world_m=proposal['handle_pivot_world_m'],handle_axis_world=proposal['handle_axis_world'])
            if proposal.get('handle_face_partitions'):
                binding['mesh_face_partitions']={meshes[int(i)]['source_prim']:parts for i,parts in proposal['handle_face_partitions'].items()}
            result['binding']=binding
            result['latch_candidate']=dict(implementation='gr00t.rl.vlnverse_doors.native_latch.NativeLatch',
                                          config=latch,bindings=dict(hinge_joint='/World/NativeDoor/root/hinge_joint',handle_joint='/World/NativeDoor/door_panel/handle_joint'),
                                          kind='virtual_bolt_no_source_frame_cut',physics_validation='not_run')
            auxiliary=[r.get('source_prim',r.get('path')) for r in record['meshes']+record.get('nonmesh_geometry',[]) if r['role']=='unassigned_auxiliary']
            auxiliary_clouds={}
            for row in record['meshes']+record.get('nonmesh_geometry',[]):
                path=row.get('source_prim',row.get('path'))
                if path not in auxiliary:continue
                prim=stage.GetPrimAtPath(row['destination_prim'])
                if prim.IsA(UsdGeom.Mesh):
                    points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float);xf=np.asarray(cache.GetLocalToWorldTransform(prim));points=points@xf[:3,:3]+xf[3,:3]
                else:
                    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(prim).ComputeAlignedRange();lo=np.asarray(bounds.GetMin());hi=np.asarray(bounds.GetMax());points=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                auxiliary_clouds[path]=points
            ownership=assign_auxiliary(auxiliary_clouds,np.concatenate(clouds),proposal['normal_xy'],structure)
            binding['auxiliary_body_assignments']=ownership['assignments']
            result['auxiliary_ownership']=ownership
            result['unresolved_auxiliary_source_prims']=ownership['unresolved']
            if ownership['unresolved']:
                result.update(status='binding_candidate_auxiliary_ownership_pending',difficulty='original_auxiliary_rigid_body_ownership_unresolved')
            else:
                phase='articulation_generation'
                destination=Usd.Stage.CreateInMemory();assembly=build_native_articulation(destination,working,binding)
                destination.GetPrimAtPath(assembly['native_root']).SetCustomDataByKey('candidate_latch_spec_json',json.dumps(result['latch_candidate'],sort_keys=True))
                usd=folder/(name+'.usdc');destination.GetRootLayer().Export(str(usd))
                result.update(status='articulation_candidate_generated',generated_usd=str(usd),assembly=assembly,
                              saved_geometry_audit=audit_native_initial_geometry(Usd.Stage.Open(str(usd)),assembly['copied_geometry']),
                              original_opening_direction_verified=False,original_maximum_angle_verified=False)
    except Exception as error:
        result.update(status='candidate_generation_error',difficulty=str(error),error_phase=phase,error_type=type(error).__name__)
    path=folder/(name+'.json');path.write_text(json.dumps(result,indent=2)+'\n')
    return {k:result[k] for k in ('asset_id','scene_id','label','status')}|dict(result_path=str(path),difficulty=result.get('difficulty'))


def main():
    from dataclasses import asdict
    from gr00t.rl.vlnverse_doors.native_latch import NativeLatchCfg
    from gr00t.rl.vlnverse_doors.asset_bank import ASSET_ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recover-selection',type=Path,help='Rebuild the exact accepted roster from current source CAD; does not publish runtime assets.')
    p.add_argument('--configure-recovered-assets',action='store_true',help='Restore SDF256 and metre-scale mesh coordinates on recovered assets; does not publish.')
    p.add_argument('--clear-recovered-assets',action='store_true',help='Restore and verify the accepted initial collider exclusion envelope; does not publish.')
    p.add_argument('--restore-vertical-clearance',action='store_true',help='Reconstruct recorded floor/ceiling revisions from source surfaces; does not publish.')
    p.add_argument('--prepare-runtime-catalog',action='store_true',help='Audit reconstructed geometry against the accepted ledger and write an unpublished catalog.')
    p.add_argument('--restore-frame-widths',action='store_true',help='Restore the recorded affine frame enlargement from accepted frame bounds; does not publish.')
    p.add_argument('--publish-recovered-assets',action='store_true',help='Build every runtime collision grid and publish only the fully audited accepted bank.')
    p.add_argument('--source-scenes-root',type=Path,default=Path(os.environ.get('VLNVERSE_SCENES_ROOT','/datasets/vlnverse_scenes')))
    p.add_argument('--root',type=Path,default=ASSET_ROOT)
    p.add_argument('--atlas',type=Path,default=ASSET_ROOT/'atlas')
    p.add_argument('--output',type=Path,default=ASSET_ROOT/'mechanisms')
    p.add_argument('--correct-handle-mount',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int)
    p.add_argument('--task-manifest',type=Path,help='Offline accepted asset IDs after task exclusions; does not change runtime sampling.')
    a=p.parse_args()
    if sum((a.publish_recovered_assets,a.restore_frame_widths,a.prepare_runtime_catalog,a.restore_vertical_clearance,a.clear_recovered_assets,a.configure_recovered_assets))>1:
        p.error('Select only one recovery phase')
    if a.publish_recovered_assets:
        from gr00t.rl.vlnverse_doors.asset_publication import build_and_publish
        if not a.recover_selection:
            p.error('--publish-recovered-assets requires --recover-selection')
        build_and_publish(a.output.parent,workers=a.workers)
        return
    if a.restore_frame_widths:
        from gr00t.rl.vlnverse_doors.frame_recovery import restore_bank
        if not a.recover_selection:
            p.error('--restore-frame-widths requires --recover-selection')
        results=restore_bank(a.recover_selection,a.output.parent,workers=a.workers)
        if any(row['status']=='frame_error' for row in results):
            raise SystemExit('Some assets require frame review; see frame_restoration_audit.json')
        return
    if a.prepare_runtime_catalog:
        from gr00t.rl.vlnverse_doors.asset_publication import prepare_catalog
        if not a.recover_selection:
            p.error('--prepare-runtime-catalog requires --recover-selection')
        prepare_catalog(a.recover_selection,a.output.parent,workers=a.workers)
        return
    if a.restore_vertical_clearance:
        from gr00t.rl.vlnverse_doors.vertical_recovery import restore_bank
        if not a.recover_selection:
            p.error('--restore-vertical-clearance requires --recover-selection')
        results=restore_bank(a.recover_selection,a.output.parent/'configured',a.output.parent/'vertical',workers=a.workers)
        if any(row['status']!='vertical_restored' for row in results):
            raise SystemExit('Some assets require vertical review; see vertical_progress.json')
        return
    if a.clear_recovered_assets:
        from gr00t.rl.vlnverse_doors.initial_clearance import clear_bank
        if not a.recover_selection or a.configure_recovered_assets:
            p.error('--clear-recovered-assets requires --recover-selection and excludes --configure-recovered-assets')
        results=clear_bank(a.recover_selection,a.output.parent/'configured',a.output.parent/'cleared',workers=a.workers)
        if any(row['status']!='clearance_verified' for row in results):
            raise SystemExit('Some assets require clearance review; see clearance_progress.json')
        return
    if a.configure_recovered_assets:
        from gr00t.rl.vlnverse_doors.asset_recovery import configure_recovered
        if not a.recover_selection:
            p.error('--configure-recovered-assets requires --recover-selection')
        results=configure_recovered(a.recover_selection,a.output,a.output.parent/'configured',workers=a.workers)
        if any(row['status']!='configuration_restored' for row in results):
            raise SystemExit('Some assets require configuration review; see configuration_progress.json')
        return
    if a.recover_selection:
        from gr00t.rl.vlnverse_doors.asset_recovery import rebuild
        results=rebuild(a.recover_selection,a.output,a.source_scenes_root,workers=a.workers,limit=a.limit)
        if any(row['status']!='articulation_candidate_generated' for row in results):
            raise SystemExit('Some assets require recovery review; see recovery_progress.json')
        return
    a.output.mkdir(parents=True,exist_ok=True)
    csv_path=a.atlas/'doors.csv';all_rows=list(csv.DictReader(csv_path.open()))
    selected=[r for r in all_rows if r['single_leaf_scope']=='single_leaf' and r['indoor_connection'] in {'interior_enclosure','interior_metadata','interior_geometry_inferred'} and r['opening'].startswith('推断')]
    assert len(selected)==1232
    if a.task_manifest:
        manifest=json.loads(a.task_manifest.read_text());active=set(manifest['active_asset_ids'])
        assert active.issubset({r['asset_id'] for r in selected})
        selected=[r for r in selected if r['asset_id'] in active]
    target=len(selected)
    scopes={r['asset_id']:r for r in json.loads((a.atlas/'single_leaf_scope.json').read_text())['assets']}
    inventory={r['asset_id']:r for f in (a.root/'all_assets_v2/scenes').glob('*.json') for r in json.loads(f.read_text())['assets']}
    (a.output/'selection.json').write_text(json.dumps(dict(source_csv=str(csv_path),source_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),total_selected=len(selected),assets=selected),indent=2)+'\n')
    if a.limit:selected=selected[:a.limit]
    tasks=[(inventory[r['asset_id']],scopes[r['asset_id']],r,str(a.root),str(a.output),asdict(NativeLatchCfg()),a.correct_handle_mount) for r in selected]
    results=[]
    def summary():
        return dict(target=target,attempted=len(results),requested=len(tasks),generation_complete=len(results)==len(tasks),physics_executed=False,runtime_registry_modified=False,robot_workflow_changed=False,
                    counts=dict(Counter(r['status'] for r in results)),difficulties=dict(Counter(r['difficulty'] for r in results if r['difficulty'])),results=sorted(results,key=lambda r:r['asset_id']))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(generate_one,t) for t in tasks]):
            results.append(future.result())
            if len(results)%25==0:
                current=summary();(a.output/'progress.json').write_text(json.dumps(current,indent=2)+'\n')
                print(json.dumps({k:v for k,v in current.items() if k!='results'}),flush=True)
    final=summary();(a.output/'summary.json').write_text(json.dumps(final,indent=2)+'\n')
    with (a.output/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['asset_id','scene_id','label','status','difficulty','result_path']);writer.writeheader();writer.writerows(final['results'])
    print(json.dumps({k:v for k,v in final.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
