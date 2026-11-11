"""Original asset geometry and kinematics are independent of push/pull tasks."""
from dataclasses import dataclass
import math
import re
import numpy as np


@dataclass(frozen=True)
class DoorIntrinsic:
    hinge_position_world_m: tuple
    hinge_axis_world: tuple
    opening_world_sign: int
    source_asset_id: str

    def __post_init__(self):
        if self.opening_world_sign not in (-1,1):raise ValueError('Source opening direction must be confirmed before task creation')
        if abs(sum(v*v for v in self.hinge_axis_world)-1)>1e-5:raise ValueError('Hinge axis must be a unit vector')


def task_spawn_side(record,motion):
    """Return robot side only; never mutate the door's intrinsic configuration."""
    if motion not in ('push','pull'):raise ValueError('Expected push or pull')
    positive_push=record['door_open_io']=='in'
    return 'positive_x' if (positive_push if motion=='push' else not positive_push) else 'negative_x'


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
