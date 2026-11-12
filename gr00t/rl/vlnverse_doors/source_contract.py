"""Original asset geometry and kinematics are independent of push/pull tasks."""
import re


def source_structure(asset):
    """Use independently exported mobile groups, keeping unknown cases in scope."""
    if asset['geometry_status']!='mesh_geometry_available':
        return dict(scope_status='missing_source_geometry',leaf_count=None,reason='source_component_has_no_composed_geometry',evidence=asset.get('evidence'))
    moving=[g for g in asset['groups'] if re.fullmatch(r'group_\d+',g['path'].rsplit('/',1)[-1]) and not g['path'].endswith('/group_0000')]
    markers=asset['hinge_markers']
    if len(moving)==1 and len(markers)==1:
        return dict(scope_status='single_leaf',leaf_count=1,leaf_group=moving[0]['path'],hinge_marker=markers[0]['path'],
            evidence='one_exported_mobile_geometry_group_and_one_constraint_marker')
    if len(moving)>=2 and len(markers)>=2:
        dimensions=[(max(g['principal_horizontal_dimensions_m']),g['world_dimensions_m'][2]) for g in moving]
        max_w=max(w for w,h in dimensions);max_h=max(h for w,h in dimensions)
        substantial=[g for g,(w,h) in zip(moving,dimensions) if w>=.5*max_w or h>=.5*max_h]
        if len(substantial)>=2:
            return dict(scope_status='multi_leaf_out_of_scope',leaf_count=len(moving),
                reason='user_scope_single_leaf_only',evidence=dict(mobile_groups=[g['path'] for g in moving],constraint_markers=[m['path'] for m in markers]))
    return dict(scope_status='leaf_structure_needs_review',leaf_count=None,
        reason='export_does_not_identify_a_unique_mobile_leaf_and_hinge',
        evidence=dict(mobile_groups=[g['path'] for g in moving],constraint_marker_count=len(markers)),excluded=False)
