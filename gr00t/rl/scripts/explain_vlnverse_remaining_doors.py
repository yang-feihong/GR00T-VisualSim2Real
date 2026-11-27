"""Join actual geometry and isolated controls without claiming impossibility."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from gr00t.rl.vlnverse_doors.probe_validity import REFERENCE_PROTOCOL_VERSION


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--progress',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--review-revisions',type=Path,nargs='*',default=[])
    p.add_argument('--intrinsic-root',type=Path,required=True)
    p.add_argument('--intrinsic-revisions',type=Path,nargs='*',default=[])
    p.add_argument('--external-survey',type=Path,help='Optional current-version authored/kinematic source-triangle evidence; never simulation success')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();progress=json.loads(a.progress.read_text())
    review={}
    for folder in [a.review]+a.review_revisions:
        review.update({r['asset_id']:r for r in json.loads((folder/'summary.json').read_text())['results']})
    controls={}
    for folder in [a.intrinsic_root]+a.intrinsic_revisions:
        controls.update({e['asset_id']:dict(e,control_root=folder) for e in json.loads((folder/'summary.json').read_text())['results']})
    supplemental={}
    if a.external_survey:
        supplemental={r['asset_id']:r for r in json.loads((a.external_survey/'summary.json').read_text())['results']}
    rows=[]
    for row in progress['results']:
        if row['category']=='reference_motion_passed':continue
        asset=row['asset_id'];selected=row['selected_result'];actual=None;control=None;control_path=None
        if asset in review:actual=json.loads(Path(review[asset]['evidence']).read_text())
        if asset in controls:
            control_path=controls[asset]['control_root']/'physics_without_scene'/(asset.replace(':','_')+'.json')
            if control_path.is_file():control=json.loads(control_path.read_text())
        pairs=actual.get('contact_pairs',[]) if actual else []
        closed=[c for c in actual['samples'][0]['contacts'] if c['static_body']=='scene'] if actual else []
        same_candidate=bool(control and control.get('assembly_result')==selected['candidate_result'])
        candidate=json.loads(Path(selected['candidate_result']).read_text())
        sweep=None;sweep_path=None;sweep_matches=False
        if asset in supplemental:
            sweep_path=supplemental[asset]['result_path'];possible=json.loads(Path(sweep_path).read_text())
            context=possible.get('scene_context',{});context_path=Path(context.get('path','__missing__'))
            sweep_matches=bool(possible.get('candidate_result')==selected['candidate_result']
                and possible.get('candidate_usd_sha256')==hashlib.sha256(Path(candidate['generated_usd']).read_bytes()).hexdigest()
                and context_path.is_file() and context.get('sha256')==hashlib.sha256(context_path.read_bytes()).hexdigest())
            if sweep_matches:sweep=possible
        current_closed=(sweep or {}).get('closed_contacts',[])
        if current_closed:closed=current_closed
        protocol_matches=bool(control and control.get('reference_protocol_version')==REFERENCE_PROTOCOL_VERSION
            and control.get('probe_frames')==3000 and control.get('probe_joint_limit_deg')==90.
            and control.get('opening_torque_before_and_after_press_nm')==2.
            and not control.get('diagnostic_frame_contacts_disabled') and control.get('hard_latch_limit') is True
            and not control.get('sdf_collisions') and control.get('contact_offset_override_m') is None
            and control.get('generated_usd_sha256')==hashlib.sha256(Path(candidate['generated_usd']).read_bytes()).hexdigest())
        intrinsic_passed=bool(same_candidate and protocol_matches and not control.get('scene_obstacles_included')
                              and control.get('fixed_base_verified') and all(control.get('checks',{}).values()))
        if not control:
            category='intrinsic_control_pending'
        elif not same_candidate:
            category='intrinsic_candidate_version_mismatch'
        elif intrinsic_passed:
            if closed:category='closed_scene_overlap_with_passing_intrinsic_control'
            elif any(c['static_body']=='scene' for c in pairs):category='scene_intersection_with_passing_intrinsic_control'
            elif sweep and sweep.get('contact_pairs'):category='predicted_scene_intersection_with_passing_intrinsic_control'
            else:category='scene_effect_contact_object_not_yet_confirmed'
        elif not control['checks'].get('finite') or not control['checks'].get('joint_excursions_numerically_valid'):
            category='intrinsic_numerical_error_needs_repair'
        elif not control['checks'].get('complete_probe'):
            category='intrinsic_control_interrupted'
        elif any(c['static_body']=='source_frame' for c in pairs):
            category='intrinsic_failure_with_frame_intersection_evidence'
        else:
            category='intrinsic_failure_contact_or_dynamics_unresolved'
        metrics=selected.get('metrics',{});im=control.get('world_motion_metrics',{}) if control else {}
        text=(f"完整场景峰值开角 {metrics.get('world_peak_opening_deg')}°；"
              f"限位范围 [{metrics.get('hinge_min_deg')}, {metrics.get('hinge_max_deg')}]°；"
              f"把手最大下压 {metrics.get('handle_max_deg')}°。")
        if intrinsic_passed:text+='同版资产保留完整门框、移除周边场景后通过全部机构检查并达到85°。'
        elif control:text+=f"保留门框的无周边场景对照仍未通过：{','.join(k for k,v in control['checks'].items() if not v)}；峰值 {im.get('world_peak_opening_deg')}°。"
        if closed:text+='模拟前闭门姿态已与原场景相交。'
        if pairs:
            text+='三维相交对象：'+'；'.join(sorted(set(f"{c['dynamic_source']} -> {c['static_body']}:{c['static_source']}" for c in pairs)))
            if actual['candidate_result']!=selected['candidate_result']:text+='。相交证据来自先前修订，仅用于定位，最终例外结论仍需在同版资产核实。'
        else:text+='现有抽样未取得三角面相交证据，具体接触对象尚未确认。'
        if sweep:
            if current_closed:text+='同版原始闭门姿态的独立三角面检查再次确认外部相交。'
            elif sweep.get('contact_pairs'):
                text+='按原轴／开向的理想运动扫描检出潜在外部相交：'+'；'.join(sorted({c['static_source'] for c in sweep['contact_pairs']}))+'。这是几何扫描，不表示实际模拟到达该姿态或发生对应接触。'
            else:
                nearest=sorted((p for s in sweep['samples'] for p in s['nearest_pairs']),key=lambda p:p['distance_m'])
                if nearest:text+=f"同版理想扫描未检出外部三角面相交；最近源表面约 {nearest[0]['distance_m']*1000:.3f}mm，对象 {nearest[0]['static_source']}。表面接近不作为实际接触或失败根因证明。"
        rows.append(dict(asset_id=asset,scene_id=row['scene_id'],label=row['label'],category=category,
            formal_category=row['category'],formal_candidate=selected['candidate_result'],
            formal_probe=selected.get('physics_result'),formal_metrics=metrics,
            intrinsic_probe=str(control_path) if control_path else None,
            intrinsic_passed=intrinsic_passed,intrinsic_metrics=im,
            intrinsic_protocol_and_asset_hash_match=protocol_matches,
            actual_geometry_evidence=review.get(asset,{}).get('evidence'),
            evidence_candidate_matches_formal=bool(actual and actual['candidate_result']==selected['candidate_result']),
            supplemental_external_geometry=sweep_path,
            supplemental_candidate_and_scene_hash_match=sweep_matches,
            authored_closed_current_geometry_confirmed=bool(current_closed),
            contact_pairs=pairs,authored_closed_external_contacts=closed,
            explanation=text,physical_impossibility_proven=False,
            validation_boundary='Isolated controls are diagnostic, never full-scene passes. Sampled source triangles are not PhysX impulse measurements. Evidence from another revision must be revalidated before a final exception claim.',
            runtime_exception_created=False))
    data=dict(total_selected=progress['total_selected'],full_scene_passed=progress['counts'].get('reference_motion_passed',0),
              remaining=len(rows),counts=dict(Counter(r['category'] for r in rows)),results=rows,
              all_doors_passed=False,complete_objective=False,per_door_runtime_exceptions=False)
    a.output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    with a.output.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['asset_id','scene_id','label','category','explanation','formal_probe','intrinsic_probe','actual_geometry_evidence'])
        writer.writeheader()
        for row in rows:writer.writerow({k:row[k] for k in writer.fieldnames})
    print(json.dumps({k:v for k,v in data.items() if k!='results'},indent=2))


if __name__=='__main__':main()
