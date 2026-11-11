"""Verify identical CAD copies before generating limited-range native binding probes.

Candidate family keys only prioritize work. A mismatch is pending adaptation,
never an unsupported asset. No robot workflow or controller is modified.
"""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    from pxr import Usd,UsdGeom
    from gr00t.rl.vlnverse_doors.rigid_binding_transfer import rigid_match
    from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation,audit_native_initial_geometry
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_asset',default='kujiale_0005:4b401626b19f')
    parser.add_argument('--mode',choices=('complete_cad','handle_only'),default='complete_cad')
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    args=parser.parse_args();root=args.root
    bindings=json.loads(Path('gr00t/rl/config/vlnverse/native_bindings.json').read_text())['bindings']
    template=next(b for b in bindings if b['asset_id']==args.source_asset)
    def checkpoint(asset_id):
        scene,name=asset_id.split(':')
        return json.loads((root/'source_geometry_v1'/scene/(name+'.json')).read_text())
    source=checkpoint(args.source_asset)
    def signature(record):return [(m['role'],m['vertex_count']) for m in record['meshes']]
    def points(record):
        stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();clouds=[];topology=[]
        for mesh in record['meshes']:
            prim=stage.GetPrimAtPath(mesh['destination_prim']);shape=UsdGeom.Mesh(prim)
            raw=np.asarray(shape.GetPointsAttr().Get(),dtype=float);matrix=np.asarray(cache.GetLocalToWorldTransform(prim))
            clouds.append(raw@matrix[:3,:3]+matrix[3,:3])
            topology.append((list(shape.GetFaceVertexCountsAttr().Get()),list(shape.GetFaceVertexIndicesAttr().Get())))
        return np.concatenate(clouds),topology
    source_points,source_topology=points(source)
    handle_indices=[i for i,m in enumerate(source['meshes']) if m['source_prim'] in template['handle_mesh_source_prims']]
    offsets=np.cumsum([0]+[m['vertex_count'] for m in source['meshes']])
    selected_vertices=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in handle_indices])
    output=root/('native_handle_binding_transfer' if args.mode=='handle_only' else 'native_binding_transfer');output.mkdir(exist_ok=True)
    candidates=[];verified=0
    paths=sorted((root/'source_geometry_v1').glob('*/*.json'))
    for path in paths:
        if path.name=='manifest.json':continue
        record=json.loads(path.read_text())
        if record.get('structure',{}).get('scope_status')!='single_leaf' or signature(record)!=signature(source):continue
        if record['asset_id']==args.source_asset:continue
        cloud,topology=points(record)
        compare_indices=handle_indices if args.mode=='handle_only' else list(range(len(topology)))
        if any(topology[i]!=source_topology[i] for i in compare_indices):
            evidence=dict(status='not_a_verified_rigid_copy',reason='per_mesh_source_topology_differs')
        else:evidence=rigid_match(source_points[selected_vertices],cloud[selected_vertices]) if args.mode=='handle_only' else rigid_match(source_points,cloud)
        evidence.update(asset_id=record['asset_id'],template_asset_id=args.source_asset,
            transfer_mode=args.mode,
            asset_rejected=False,robot_workflow_changed=False,complete_adaptation_verified=False)
        if evidence['status']=='verified_rigid_copy':
            rotation=np.asarray(evidence['rotation']);translation=np.asarray(evidence['translation_m'])
            if args.mode=='complete_cad':
                mapped_hinge=np.asarray(source['hinge_markers'][0]['world_position_m'])@rotation.T+translation
                error=float(np.linalg.norm(mapped_hinge-record['hinge_markers'][0]['world_position_m']))
                evidence['hinge_marker_transfer_error_m']=error
                if error>1e-5:evidence.update(status='not_a_verified_rigid_copy',reason='source_hinge_marker_does_not_match_rigid_copy')
            else:
                motion_path=root/'frame_motion_evidence'/record['asset_id'].split(':')[0]/(record['asset_id'].split(':')[1]+'.json')
                frame=json.loads(motion_path.read_text())['frame_probe']
                evidence['target_frame_evidence']=str(motion_path)
                clear_signs=[int(sign) for sign,data in frame.get('signs',{}).items() if not data['sampled_angles_with_increased_solid_overlap']]
                if frame.get('status')!='one_direction_has_sampled_frame_interference' or len(clear_signs)!=1:
                    evidence.update(status='handle_copy_verified_direction_pending',reason='target_own_frame_does_not_resolve_one_sampled_direction')
                else:
                    evidence['probe_opening_world_z_sign']=clear_signs[0]
                    evidence['source_original_opening_direction_verified']=False
        identifier=record['asset_id'].replace(':','_');evidence_path=output/(identifier+'.json')
        if evidence['status']=='verified_rigid_copy':
            mapping={a['source_prim']:b['source_prim'] for a,b in zip(source['meshes'],record['meshes'])}
            binding=dict(template,asset_id=record['asset_id'],scene_id=record['asset_id'].split(':')[0],source_prim=record['source_prim'],
                handle_mesh_source_prims=[mapping[p] for p in template['handle_mesh_source_prims']],
                handle_pivot_world_m=(np.asarray(template['handle_pivot_world_m'])@rotation.T+translation).tolist(),
                handle_axis_world=(np.asarray(template['handle_axis_world'])@rotation.T).tolist(),
                opening_direction_evidence=str(evidence_path),
                binding_status='rigid_copy_limited_range_probe_not_complete_adaptation')
            if args.mode=='handle_only':
                binding['opening_world_z_sign']=evidence['probe_opening_world_z_sign']
                binding['opening_direction_evidence']=evidence['target_frame_evidence']
            evidence['binding']=binding
            # Target geometry is copied from the target's own CAD, never from
            # a resized prototype. The rigid match transfers labels/pivots only.
            stage=Usd.Stage.CreateInMemory();probe=build_native_articulation(stage,record,binding)
            usd=output/(identifier+'.usdc');stage.GetRootLayer().Export(str(usd))
            saved=Usd.Stage.Open(str(usd));probe['saved_initial_geometry_audit']=audit_native_initial_geometry(saved,probe['copied_geometry'])
            evidence['generated_probe_usd']=str(usd);evidence['generated_probe']=probe
            evidence['original_maximum_angle_verified']=False
            evidence['physics_probe_passed']=False
            verified+=1
        evidence_path.write_text(json.dumps(evidence,indent=2)+'\n');candidates.append(dict(asset_id=record['asset_id'],status=evidence['status'],evidence_path=str(evidence_path)))
        print(record['asset_id'],evidence['status'],flush=True)
    summary=dict(template_asset_id=args.source_asset,transfer_mode=args.mode,candidate_count=len(candidates),verified_rigid_copies=verified,
        generated_limited_range_articulations=verified,complete_adaptations_verified=0,
        candidate_mismatch_is_not_asset_rejection=True,robot_workflow_changed=False,candidates=candidates)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SUMMARY',len(candidates),verified,flush=True)


if __name__=='__main__':main()
