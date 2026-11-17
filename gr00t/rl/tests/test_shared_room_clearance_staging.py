"""A room's accepted cuts combine rather than overwrite the same wall mesh."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pxr')
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.scripts.stage_vlnverse_room_clearance import stage_clearance
from gr00t.rl.vlnverse_doors.initial_clearance import clear_colliders
from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest


def fixture(tmp_path):
    source = tmp_path / 'original.usda'
    scene = Usd.Stage.CreateNew(str(source))
    scene.SetDefaultPrim(UsdGeom.Xform.Define(scene, '/Root').GetPrim())
    wall = UsdGeom.Mesh.Define(scene, '/Root/wall')
    wall.CreatePointsAttr([(-3, -2, 0), (3, -2, 0), (3, 2, 0), (-3, 2, 0)])
    wall.CreateFaceVertexCountsAttr([3, 3])
    wall.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(wall.GetPrim()).CreateApproximationAttr('none')
    records = []
    for index, (low, high) in enumerate(((-2, -1), (1, 2))):
        source_prim = '/Root/Door%d' % index
        UsdGeom.Xform.Define(scene, source_prim)
        parent = tmp_path / ('parent%d.json' % index)
        parent.write_text(json.dumps(dict(source_structure=dict(collision_scene_usd=str(source)))))
        candidate = tmp_path / ('candidate%d.json' % index)
        candidate.write_text(json.dumps(dict(asset_id='toy:%d' % index,
            initial_clearance=dict(geometric_verification_passed=True,
                source_candidate=str(parent), basis=np.eye(3).tolist(),
                cut_low=[low, -.5, -.01], cut_high=[high, .5, .01]))))
        records.append(dict(id='toy:%d' % index, scene_id='toy', source_prim=source_prim,
            source_usd=str(source), native_candidate_result=str(candidate)))
    scene.GetRootLayer().Save()
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps(dict(doorways=records)))
    return source, catalog, records


def test_multiple_door_cuts_on_one_collider_are_preserved(tmp_path):
    source, catalog, records = fixture(tmp_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    original = Usd.Stage.Open(str(source))
    digest = mesh_digest(original.GetPrimAtPath('/Root/wall'))
    output = tmp_path / 'staged.usda'
    result = stage_clearance(catalog, 'toy', output)
    assert result['verified_doors'] == 2
    assert not result['published']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    merged = Usd.Stage.Open(str(output))
    assert mesh_digest(merged.GetPrimAtPath('/Root/wall')) == digest
    assert not UsdPhysics.CollisionAPI(merged.GetPrimAtPath('/Root/wall')).GetCollisionEnabledAttr().Get()
    for record in records:
        assert not merged.GetPrimAtPath(record['source_prim']).IsActive()
        receipt = json.loads(Path(record['native_candidate_result']).read_text())['initial_clearance']
        remaining, _ = clear_colliders(merged, np.eye(3),
            np.asarray(receipt['cut_low']) + 1e-6, np.asarray(receipt['cut_high']) - 1e-6,
            verify_only=True)
        assert not remaining


@pytest.mark.parametrize('kind', ['vertical', 'parent_scene', 'unverified'])
def test_unhandled_derivatives_are_rejected_not_silently_dropped(tmp_path, kind):
    _, catalog, records = fixture(tmp_path)
    path = Path(records[0]['native_candidate_result'])
    candidate = json.loads(path.read_text())
    if kind == 'vertical':
        candidate['vertical_restoration_verified'] = dict(verified=True)
    elif kind == 'unverified':
        candidate['initial_clearance']['geometric_verification_passed'] = False
    else:
        parent = Path(candidate['initial_clearance']['source_candidate'])
        parent.write_text(json.dumps(dict(source_structure=dict(collision_scene_usd='/different.usda'))))
    path.write_text(json.dumps(candidate))
    output = tmp_path / 'staged.usda'
    with pytest.raises(ValueError):
        stage_clearance(catalog, 'toy', output)
    assert not output.exists()


def test_frozen_benchmark_keeps_colliders_but_no_physics_owners():
    from gr00t.rl.scene.mechanism_assets import freeze_physics_subtree, applied_schema_names

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Door').GetPrim()
    body = UsdGeom.Xform.Define(stage, '/Door/body').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.ArticulationRootAPI.Apply(body)
    body.AddAppliedSchema('PhysxRigidBodyAPI')
    body.AddAppliedSchema('PhysxArticulationAPI')
    joint = UsdPhysics.FixedJoint.Define(stage, '/Door/body/FixedJoint')
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    mesh = UsdGeom.Cube.Define(stage, '/Door/body/collider').GetPrim()
    UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
    original_transform = UsdGeom.XformCache().GetLocalToWorldTransform(mesh)
    freeze_physics_subtree(stage, str(root.GetPath()))
    assert not joint.GetPrim().IsActive()
    assert UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()
    assert UsdGeom.XformCache().GetLocalToWorldTransform(mesh) == original_transform
    for prim in stage.Traverse():
        assert not any('Articulation' in name or 'RigidBody' in name for name in applied_schema_names(prim))


def test_fixture_joint_limits_checked_before_room_cooking(tmp_path):
    from gr00t.rl.scripts.benchmark_vlnverse_movable_rooms import validate_fixture_joint_positions

    source = tmp_path / 'robot.usda'
    stage = Usd.Stage.CreateNew(str(source))
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/Robot/FL_calf_joint')
    joint.CreateLowerLimitAttr(-160.)
    joint.CreateUpperLimitAttr(-25.)
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match='Invalid fixture joint target'):
        validate_fixture_joint_positions(source, {})
    validate_fixture_joint_positions(source, {'.*calf_joint': -1.5})
    with pytest.raises(ValueError, match='Ambiguous fixture joint target'):
        validate_fixture_joint_positions(source, {'.*calf_joint': -1.5, 'FL_calf_joint': -1.5})


def vertical_fixture(tmp_path):
    from gr00t.rl.vlnverse_doors.collision_clearance import derive_ceiling_scene
    source, catalog, records = fixture(tmp_path)
    scene = Usd.Stage.Open(str(source))
    ceiling = UsdGeom.Mesh.Define(scene, '/Root/ceiling')
    ceiling.CreatePointsAttr([(-3, -2, .25), (3, -2, .25), (3, 2, .25), (-3, 2, .25)])
    ceiling.CreateFaceVertexCountsAttr([3, 3])
    ceiling.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    UsdPhysics.CollisionAPI.Apply(ceiling.GetPrim()).CreateCollisionEnabledAttr(True)
    scene.GetRootLayer().Save()
    for index, record in enumerate(records):
        result = derive_ceiling_scene(source, tmp_path / ('ceiling%d.usda' % index),
                                      ['/Root/ceiling'], .5 + index * .2)
        path = Path(record['native_candidate_result'])
        candidate = json.loads(path.read_text())
        parent = Path(candidate['initial_clearance']['source_candidate'])
        restoration = dict(survey=dict(ceiling_owners=['/Root/ceiling']),
            floor_result=dict(status='no_floor_intrusion'), ceiling_result=result)
        parent.write_text(json.dumps(dict(source_structure=dict(collision_scene_usd=result['path']),
                                         vertical_restoration_verified=restoration)))
        candidate['vertical_restoration_verified'] = restoration
        candidate['initial_clearance']['source_candidate_sha256'] = hashlib.sha256(parent.read_bytes()).hexdigest()
        path.write_text(json.dumps(candidate))
    return source, catalog, records


def test_recorded_ceiling_edits_merge_at_strongest_authorized_height(tmp_path):
    source, catalog, records = vertical_fixture(tmp_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    result = stage_clearance(catalog, 'toy', tmp_path / 'merged.usda')
    assert result['vertical_restoration_doors'] == 2
    assert len(result['earlier_room_clearances']) == 2
    strongest = json.loads(Path(records[1]['native_candidate_result']).read_text())
    previous = Usd.Stage.Open(strongest['vertical_restoration_verified']['ceiling_result']['path'])
    merged = Usd.Stage.Open(str(tmp_path / 'merged.usda'))
    proxy = '/Root/ceiling_clearance_collision'
    assert mesh_digest(merged.GetPrimAtPath(proxy)) == mesh_digest(previous.GetPrimAtPath(proxy))
    assert not UsdPhysics.CollisionAPI(merged.GetPrimAtPath('/Root/ceiling')).GetCollisionEnabledAttr().Get()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_unrecorded_earlier_layer_changes_are_not_silently_merged(tmp_path):
    _, catalog, records = vertical_fixture(tmp_path)
    candidate = json.loads(Path(records[0]['native_candidate_result']).read_text())
    earlier = Usd.Stage.Open(candidate['vertical_restoration_verified']['ceiling_result']['path'])
    UsdGeom.Imageable(earlier.GetPrimAtPath('/Root/ceiling')).CreateVisibilityAttr('invisible')
    earlier.GetRootLayer().Save()
    with pytest.raises(ValueError, match='authorized ceiling receipt'):
        stage_clearance(catalog, 'toy', tmp_path / 'merged.usda')
