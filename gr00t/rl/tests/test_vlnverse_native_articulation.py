"""Native body bindings preserve source CAD and fix task-independent kinematics."""
import math
import numpy as np
import pytest
from pxr import Usd,UsdGeom,UsdPhysics

from gr00t.rl.tests.test_vlnverse_dimensions import box
from gr00t.rl.vlnverse_doors.source_geometry import extract_source_geometry
from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation


def native_fixture(tmp_path,yaw):
    source=Usd.Stage.CreateInMemory();source.SetEditTarget(source.GetSessionLayer())
    root=UsdGeom.Xform.Define(source,'/Door')
    root.AddTranslateOp().Set((2.,-3.,.4));root.AddRotateZOp().Set(math.degrees(yaw))
    box(source,'/Door/group_0000/frame',[0,0,1],[.02,.05,1])
    box(source,'/Door/group_0001/panel',[.5,0,1],[.5,.02,1])
    box(source,'/Door/group_0001/lever',[.8,-.08,1],[.1,.02,.01])
    box(source,'/Door/group_0001/ornament',[.5,0,1.5],[.2,.03,.1])
    transform=UsdGeom.XformCache().GetLocalToWorldTransform(root.GetPrim())
    points=lambda p:list(transform.Transform(p))
    from pxr import Gf
    hinge=points(Gf.Vec3d(0,0,0));pivot=points(Gf.Vec3d(.9,0,1))
    asset=dict(asset_id='fixture:native',source_usd='fixture.usda',source_prim='/Door',
               geometry_status='mesh_geometry_available',groups=[dict(path='/Door/group_0000'),dict(path='/Door/group_0001')],
               meshes=[dict(path=str(p.GetPath())) for p in source.Traverse() if p.IsA(UsdGeom.Mesh)],
               hinge_markers=[dict(path='/Door/marker',world_position_m=hinge,world_transform=np.eye(4).tolist())])
    checkpoint=Usd.Stage.CreateInMemory();record=extract_source_geometry(source,asset,checkpoint)
    path=tmp_path/'checkpoint.usdc';checkpoint.GetRootLayer().Export(str(path));record['geometry_usd']=str(path)
    binding=dict(asset_id=asset['asset_id'],handle_mesh_source_prims=['/Door/group_0001/lever'],
                 handle_pivot_world_m=pivot,handle_axis_world=[math.sin(yaw),-math.cos(yaw),0.],
                 opening_world_z_sign=1,opening_direction_evidence='fixture_frame_stop',probe_joint_limit_deg=15.)
    return record,binding


@pytest.mark.parametrize('yaw',[0.,.37,math.pi/2])
def test_native_articulation_preserves_ornaments_and_original_lever(tmp_path,yaw):
    record,binding=native_fixture(tmp_path,yaw)
    target=Usd.Stage.CreateInMemory();result=build_native_articulation(target,record,binding)
    assert result['initial_geometry_audit']['geometry_count']==4
    assert result['initial_geometry_audit']['max_world_vertex_error_m']<1e-7
    assert sum(row['body']=='door_handle' for row in result['copied_geometry'])==1
    assert any(row['source_prim'].endswith('/ornament') for row in result['copied_geometry'])
    joint=UsdPhysics.RevoluteJoint(target.GetPrimAtPath(result['hinge_joint']))
    assert joint.GetLowerLimitAttr().Get()==0.
    assert joint.GetUpperLimitAttr().Get()==15.
    assert result['latch_coupling_status']=='not_yet_connected'
    assert target.GetPrimAtPath(result['articulation_root']).HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not target.GetPrimAtPath(result['native_root']+'/root').HasAPI(UsdPhysics.ArticulationRootAPI)
    fixed=UsdPhysics.FixedJoint(target.GetPrimAtPath(result['articulation_root']))
    assert not fixed.GetBody0Rel().GetTargets()
    assert str(fixed.GetBody1Rel().GetTargets()[0])==result['native_root']+'/root'
    assert np.allclose(fixed.GetLocalPos0Attr().Get(),record['hinge_markers'][0]['world_position_m'])


def test_handle_binding_cannot_move_to_hinge_side(tmp_path):
    record,binding=native_fixture(tmp_path,0.)
    hinge=record['hinge_markers'][0]['world_position_m']
    binding['handle_pivot_world_m']=[hinge[0]+.01,hinge[1],hinge[2]+1.]
    with pytest.raises(ValueError,match='opposite_hinge'):
        build_native_articulation(Usd.Stage.CreateInMemory(),record,binding)


def test_surface_conforming_collision_cooking_preserves_geometry_and_frame_collisions(tmp_path):
    record,binding=native_fixture(tmp_path,0.)
    target=Usd.Stage.CreateInMemory();result=build_native_articulation(target,record,binding)
    for row in result['copied_geometry']:
        prim=target.GetPrimAtPath(row['destination_prim'])
        if not prim.IsA(UsdGeom.Mesh):continue
        if row['body']=='source_frame':
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()=='none'
            assert not prim.GetAttribute('physxConvexDecompositionCollision:shrinkWrap').IsValid()
        else:
            assert prim.GetAttribute('physxConvexDecompositionCollision:shrinkWrap').Get() is True
            assert prim.GetAttribute('physxConvexDecompositionCollision:errorPercentage').Get()==pytest.approx(.1)
            assert prim.GetAttribute('physxConvexDecompositionCollision:voxelResolution').Get()==1000000
        assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    assert result['initial_geometry_audit']['max_world_vertex_error_m']<1e-12


def test_sdf_backend_keeps_original_triangles_and_enabled_static_frame(tmp_path):
    record,binding=native_fixture(tmp_path,0.)
    binding['dynamic_collision_backend']='sdf'
    stage=Usd.Stage.CreateInMemory();result=build_native_articulation(stage,record,binding)
    for row in result['copied_geometry']:
        prim=stage.GetPrimAtPath(row['destination_prim'])
        assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        if row['body']=='source_frame':
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()=='none'
        else:
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()=='sdf'
            assert prim.GetAttribute('physxSDFMeshCollision:sdfResolution').Get()==256
            assert prim.GetAttribute('physxSDFMeshCollision:sdfTriangleCountReductionFactor').Get()==1.
    assert result['initial_geometry_audit']['max_world_vertex_error_m']<1e-12
