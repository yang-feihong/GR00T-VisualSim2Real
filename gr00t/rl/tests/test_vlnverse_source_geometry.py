"""The source checkpoint must preserve CAD that body-size heuristics omit."""
import math

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from gr00t.rl.tests.test_vlnverse_dimensions import box
from gr00t.rl.vlnverse_doors.source_geometry import extract_source_geometry, mesh_digest, audit_saved_geometry


@pytest.mark.parametrize('yaw,z,with_frame', [(0.,0.,True), (.37,1.7,False), (math.pi/2,-.4,True)])
def test_complete_checkpoint_preserves_hardware_auxiliary_and_optional_frame(tmp_path,yaw,z,with_frame):
    source = Usd.Stage.CreateInMemory()
    source.SetEditTarget(source.GetSessionLayer())
    root = UsdGeom.Xform.Define(source, '/Door')
    root.AddTranslateOp().Set((3.,-2.,z));root.AddRotateZOp().Set(math.degrees(yaw))
    box(source, '/Door/group_0001/body', [0,0,1], [.02,.4,1])
    box(source, '/Door/group_0001/hardware', [.08,.3,1], [.04,.05,.02])
    box(source, '/Door/auxiliary_glass', [.01,0,1], [.005,.2,.3])
    shape=UsdGeom.Cube.Define(source,'/Door/auxiliary_shape')
    shape.CreateSizeAttr(.37);shape.AddTranslateOp().Set((.1,.2,.3))
    if with_frame:
        box(source, '/Door/group_0000/frame', [0,.45,1], [.1,.04,1.1])
    groups = [dict(path='/Door/group_0001')]
    if with_frame:groups.append(dict(path='/Door/group_0000'))
    paths = [str(p.GetPath()) for p in source.Traverse() if p.IsA(UsdGeom.Mesh)]
    before = {path:mesh_digest(source.GetPrimAtPath(path)) for path in paths}
    source.GetPrimAtPath('/Door/group_0001').SetActive(False)
    asset = dict(asset_id='fixture:test', source_usd='fixture.usda', source_prim='/Door',
                 geometry_status='mesh_geometry_available',groups=groups,
                 meshes=[dict(path=p) for p in paths],hinge_markers=[dict(path='/Door/marker',
                    world_position_m=[3.,-2.,z],world_transform=np.eye(4).tolist())])
    destination = Usd.Stage.CreateInMemory()
    result = extract_source_geometry(source,asset,destination)
    assert result['geometry_checkpoint_status']=='all_source_geometry_preserved'
    assert result['geometry_mesh_count']==len(paths)
    assert result['role_counts']['moving_leaf_including_hardware']==2
    assert result['role_counts']['unassigned_auxiliary']==1
    assert result['role_counts'].get('stationary_frame',0)==int(with_frame)
    assert len(result['nonmesh_geometry'])==1
    assert not source.GetPrimAtPath('/Door/group_0001').IsActive()
    assert result['dynamic_adaptation_status']=='not_yet_verified'
    assert result['opening_direction_status']=='requires_intrinsic_source_evidence'
    for row in result['meshes']:
        assert row['geometry_sha256']==before[row['source_prim']]
        assert row['max_world_vertex_error_m']<1e-8
    # File serialization must retain the geometry, not just the in-memory copy.
    saved=tmp_path/'complete_geometry.usdc'
    destination.GetRootLayer().Export(str(saved))
    reopened=Usd.Stage.Open(str(saved))
    assert audit_saved_geometry(reopened,result)['status']=='passed'
    for row in result['meshes']:
        assert mesh_digest(reopened.GetPrimAtPath(row['destination_prim']))==row['geometry_sha256']
    # A real vertex change must invalidate the audit, even if mesh counts agree.
    prim=reopened.GetPrimAtPath(result['meshes'][0]['destination_prim'])
    points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
    points[0]=points[0]+(1.,0.,0.)
    UsdGeom.Mesh(prim).GetPointsAttr().Set(points)
    with pytest.raises(ValueError,match='saved_geometry_digest_mismatch'):
        audit_saved_geometry(reopened,result)


def test_source_root_layer_is_never_modified():
    source=Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError,match='session_edit_target'):
        UsdGeom.Xform.Define(source,'/Door')
        extract_source_geometry(source,dict(source_prim='/Door',geometry_status='mesh_geometry_available',
            groups=[],hinge_markers=[]),Usd.Stage.CreateInMemory())


def test_unknown_structure_without_room_metadata_or_hinge_is_still_preserved():
    source=Usd.Stage.CreateInMemory();source.SetEditTarget(source.GetSessionLayer())
    box(source,'/Door/unpartitioned_cad',[0,0,3],[.2,.8,.5])
    asset=dict(asset_id='unknown:fixture',source_usd='fixture.usda',source_prim='/Door',
        geometry_status='mesh_geometry_available',groups=[],hinge_markers=[],
        meshes=[dict(path='/Door/unpartitioned_cad')])
    destination=Usd.Stage.CreateInMemory()
    result=extract_source_geometry(source,asset,destination)
    assert result['structure']['scope_status']=='leaf_structure_needs_review'
    assert result['geometry_checkpoint_status']=='all_source_geometry_preserved'
    assert result['role_counts']=={'unassigned_auxiliary':1}
    assert audit_saved_geometry(destination,result)['mesh_count']==1


def test_latest_passage_structure_preserves_upper_panel_and_both_markers():
    source=Usd.Stage.CreateInMemory();source.SetEditTarget(source.GetSessionLayer())
    box(source,'/Door/group_0001/leaf',[0,0,1],[.02,.4,1])
    box(source,'/Door/group_0002/upper',[0,0,2.25],[.02,.4,.2])
    markers=[dict(path='/Door/hinge_low',world_position_m=[0,0,.3],world_transform=np.eye(4).tolist()),
             dict(path='/Door/hinge_upper',world_position_m=[0,0,2.25],world_transform=np.eye(4).tolist())]
    asset=dict(asset_id='upper:fixture',source_usd='fixture.usda',source_prim='/Door',geometry_status='mesh_geometry_available',
               groups=[dict(path='/Door/group_0001'),dict(path='/Door/group_0002')],
               meshes=[dict(path='/Door/group_0001/leaf'),dict(path='/Door/group_0002/upper')],hinge_markers=markers)
    structure=dict(scope_status='single_leaf',leaf_group='/Door/group_0001',hinge_marker='/Door/hinge_low',upper_panel_groups=['/Door/group_0002'])
    destination=Usd.Stage.CreateInMemory();result=extract_source_geometry(source,asset,destination,structure=structure)
    assert result['structure']==structure and result['hinge_markers']==markers
    assert result['role_counts']=={'moving_leaf_including_hardware':1,'unassigned_auxiliary':1}
    assert audit_saved_geometry(destination,result)['mesh_count']==2
