"""Join asset preservation, mechanical evidence and task outcomes without conflating gates."""
from collections import Counter


def asset_result(asset,scope,checkpoint=None,motion=None,binding=None,probes=(),task=None,trials=(),transfer=None):
    """Missing verification is pending; finite planning failures are never impossibility proofs."""
    structure=scope['scope_status']
    row={key:asset[key] for key in ('asset_id','scene_id','source_usd','source_prim','source_atlas_page','source_atlas_label')}
    row['scope_status']=structure
    row['source_geometry']=dict(status=asset['geometry_status'],inventory_evidence=asset.get('evidence',{}))
    if structure=='multi_leaf_out_of_scope':
        geometry_status='out_of_scope'
    elif structure=='missing_source_geometry':
        geometry_status='missing_source_geometry'
    elif checkpoint and checkpoint.get('saved_geometry_audit',{}).get('status')=='passed':
        geometry_status='saved_source_geometry_audit_passed'
    else:geometry_status='pending_geometry_verification'
    row['geometry_preservation']=dict(status=geometry_status,
        audit=checkpoint.get('saved_geometry_audit') if checkpoint else None,
        geometry_usd=checkpoint.get('geometry_usd') if checkpoint else None)
    frame=(motion or {}).get('frame_probe',{})
    row['opening_direction']=dict(
        status='pending_original_motion_verification',
        authored_motion_evidence=(motion or {}).get('authored_motion_evidence'),
        sampled_frame_status=frame.get('status'),
        sampled_frame_signs=frame.get('signs'),
        sampled_frame_interference_proves_full_motion=False,
        max_supported_angle_verified=False)
    row['mechanics']=dict(status='pending_body_binding' if binding is None else 'binding_configured_validation_incomplete',
        binding=binding,physical_probes=list(probes),complete_adaptation_verified=False)
    if transfer and transfer.get('generated_probe_usd'):
        row['mechanics']['proposed_binding_transfer']=transfer
        if binding is None:row['mechanics']['status']='limited_range_articulation_generated_validation_incomplete'
    if any(p.get('physics_probe_status')=='passed' for p in probes):
        row['mechanics']['status']='limited_range_physics_probe_passed_validation_incomplete'
    # A passed hinge or latch probe does not establish the complete original
    # opening direction, complete angular clearance, or robot success.
    if structure=='multi_leaf_out_of_scope':row['mechanics']['status']='out_of_scope'
    elif structure=='missing_source_geometry':row['mechanics']['status']='requires_missing_source_file'
    elif structure=='leaf_structure_needs_review':row['mechanics']['status']='pending_structure_review'
    classification=(task or {}).get('classification','unclassified')
    environment_status={'interior':'verified_interior_candidate','exterior':'excluded_entrance_door'}.get(classification,'pending_interior_connection_verification')
    row['task_environment']=dict(status=environment_status,evidence=task,
        task_eligible=classification=='interior' and structure=='single_leaf',
        robot_spawn_connectivity_validated=bool((task or {}).get('robot_spawn_connectivity_validated',False)),
        adaptation_failure=False)
    row['robot_workflow']=dict(status='recorded_trials' if trials else 'not_yet_tested',trials=list(trials),
        trial_count=len(trials),historical_withdrawn_trials=sum(t.get('withdrawn_experiment',False) for t in trials),
        strictly_accepted_trials=sum(t.get('strictly_accepted') is True and not t.get('withdrawn_experiment',False) for t in trials),
        all_pose_searches_complete=False,physical_impossibility_proven=False)
    pending=[]
    if structure=='single_leaf':
        if geometry_status!='saved_source_geometry_audit_passed':pending.append('source_geometry_preservation')
        if binding is None:pending.append('validate_and_integrate_source_body_and_handle_binding')
        pending.extend(['original_opening_direction_and_maximum_angle','complete_dynamic_adaptation'])
    elif structure=='leaf_structure_needs_review':pending.append('source_structure_and_intrinsic_joint_review')
    elif structure=='missing_source_geometry':pending.append('restore_missing_original_source_reference')
    if structure in ('single_leaf','leaf_structure_needs_review') and classification=='unclassified':pending.append('interior_connection_evidence_for_task_selection')
    if classification=='interior':pending.append('connected_full_robot_spawn_and_passage_validation')
    row['pending_requirements']=pending
    return row


def summarize(rows):
    if len({r['asset_id'] for r in rows})!=len(rows):raise ValueError('Duplicate asset identifiers in adaptation results')
    return dict(scenes=len({r['scene_id'] for r in rows}),assets=len(rows),
        scope_counts=dict(Counter(r['scope_status'] for r in rows)),
        geometry_counts=dict(Counter(r['geometry_preservation']['status'] for r in rows)),
        mechanics_counts=dict(Counter(r['mechanics']['status'] for r in rows)),
        task_environment_counts=dict(Counter(r['task_environment']['status'] for r in rows)),
        assets_with_robot_trials=sum(bool(r['robot_workflow']['trial_count']) for r in rows),
        complete_dynamic_adaptations_verified=sum(r['mechanics']['complete_adaptation_verified'] for r in rows),
        full_objective_complete=False)
