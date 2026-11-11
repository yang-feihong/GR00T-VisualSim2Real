"""Source CAD mounted on Doorman must retain world coordinates and real guides."""
import math
import json
from types import SimpleNamespace
import numpy as np
import pytest
from pxr import Gf,Usd,UsdGeom,UsdPhysics

from gr00t.rl.tests.test_vlnverse_native_articulation import native_fixture
from gr00t.rl.tests.test_vlnverse_dimensions import box
from gr00t.rl.vlnverse_doors.native_install import configure_native_asset,install_native_cad,load_native_binding
from gr00t.rl.vlnverse_doors.native_articulation import audit_native_initial_geometry
from gr00t.rl.vlnverse_doors.native_measurements import native_handle_measurements,native_mesh_points


@pytest.mark.parametrize('yaw',[0.,.37,math.pi/2])
def test_doorman_contract_keeps_complete_source_geometry_and_native_handle(tmp_path,yaw):
    checkpoint,binding=native_fixture(tmp_path,yaw)
    normal=np.array([-math.sin(yaw),math.cos(yaw)])
    # Source fixture's width is along local X; Doorman width is local Y.
    door_yaw=yaw+math.pi/2
    center=[2.+.5*math.cos(yaw),-3.+.5*math.sin(yaw),.4]
    record=dict(normal_xy=normal.tolist(),center=center,hinge_side='right',door_width_m=1.004,
                opening_world_z_sign=1,yaw_rad=door_yaw,source_leaf_body_prims=['/Door/group_0001/panel'])
    asset=SimpleNamespace();configure_native_asset(asset,record,binding,checkpoint)
    target=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(target,'/Installed')
    UsdGeom.Xform.Define(target,'/Installed/door_panel')
    UsdGeom.Xform.Define(target,'/Installed/door_handle').AddTranslateOp().Set(Gf.Vec3d(*asset.fitted_handle_local_m))
    joint=UsdPhysics.RevoluteJoint.Define(target,'/Installed/door_panel/handle_joint')
    joint.CreateBody0Rel().SetTargets(['/Installed/door_panel'])
    joint.CreateBody1Rel().SetTargets(['/Installed/door_handle'])
    # Deliberately oppose the measured native axis, as a handed template can.
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(0.,Gf.Vec3f(0,0,1)))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(0.,Gf.Vec3f(0,0,1)))
    box(target,'/Installed/door_panel/generated_guide',[0,0,1],[.02,.5,1],True)
    rows=install_native_cad(target,'/Installed',asset.native_geometry_binding)
    matrix=Gf.Matrix4d(1.);matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(door_yaw)));matrix.SetTranslateOnly(Gf.Vec3d(*center))
    root.AddTransformOp().Set(matrix)
    for body,rotation in (('/Installed/door_panel',joint.GetLocalRot0Attr().Get()),
                          ('/Installed/door_handle',joint.GetLocalRot1Attr().Get())):
        local=Gf.Rotation(Gf.Quatd(rotation)).TransformDir(Gf.Vec3d(1,0,0))
        world=UsdGeom.XformCache().GetLocalToWorldTransform(target.GetPrimAtPath(body)).TransformDir(local)
        np.testing.assert_allclose(world,binding['handle_axis_world'],atol=1e-6)
    audit=audit_native_initial_geometry(target,rows)
    assert audit['geometry_count']==4
    assert audit['max_world_vertex_error_m']<1e-7
    guide=target.GetPrimAtPath('/Installed/door_panel/generated_guide')
    assert not UsdPhysics.CollisionAPI(guide).GetCollisionEnabledAttr().Get()
    assert UsdGeom.Imageable(guide).ComputeVisibility()=='invisible'
    measured=native_handle_measurements(target,'/Installed','negative_x')
    assert measured is not None
    assert measured['radius']==pytest.approx(.01,abs=1e-6)
    assert len(native_mesh_points(target,'/Installed','panel_body')[0])==1


def test_native_binding_cannot_reverse_source_opening_direction(tmp_path):
    checkpoint,binding=native_fixture(tmp_path,0.)
    record=dict(normal_xy=[0.,1.],center=[2.5,-3.,.4],hinge_side='right',door_width_m=1.004,
                opening_world_z_sign=-1,yaw_rad=math.pi/2,source_leaf_body_prims=[])
    with pytest.raises(ValueError,match='fixed_asset_direction'):
        configure_native_asset(SimpleNamespace(),record,binding,checkpoint)


def test_runtime_rejects_legacy_pilot_binding_without_candidate():
    with pytest.raises(ValueError,match='adapted native_candidate_result'):
        load_native_binding(dict(id='legacy',scene_id='fixture',source_prim='/Door'))


def test_runtime_rejects_diagnostic_candidate(tmp_path):
    path=tmp_path/'diagnostic.json';path.write_text(json.dumps(dict(diagnostic_only=True)))
    with pytest.raises(ValueError,match='diagnostic_candidate_cannot_be_installed'):
        load_native_binding(dict(native_candidate_result=str(path)))


@pytest.mark.parametrize('environment_yaw',[0.,.73])
def test_installation_does_not_cancel_translated_environment_origin(tmp_path,environment_yaw):
    checkpoint,binding=native_fixture(tmp_path,0.)
    record=dict(normal_xy=[0.,1.],center=[2.5,-3.,.4],hinge_side='right',door_width_m=1.004,
                opening_world_z_sign=1,yaw_rad=math.pi/2,source_leaf_body_prims=['/Door/group_0001/panel'])
    asset=SimpleNamespace();configure_native_asset(asset,record,binding,checkpoint)
    target=Usd.Stage.CreateInMemory();env=UsdGeom.Xform.Define(target,'/Environment')
    env_xf=Gf.Matrix4d(1.);env_xf.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(environment_yaw)))
    env_xf.SetTranslateOnly(Gf.Vec3d(-1160.,-240.,.1));env.AddTransformOp().Set(env_xf)
    path='/Environment/Door';root=UsdGeom.Xform.Define(target,path)
    UsdGeom.Xform.Define(target,path+'/door_panel')
    UsdGeom.Xform.Define(target,path+'/door_handle').AddTranslateOp().Set(Gf.Vec3d(*asset.fitted_handle_local_m))
    rows=install_native_cad(target,path,asset.native_geometry_binding)
    door_xf=Gf.Matrix4d(1.);door_xf.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),90.))
    door_xf.SetTranslateOnly(Gf.Vec3d(*record['center']));root.AddTransformOp().Set(door_xf)
    source=Usd.Stage.Open(checkpoint['geometry_usd']);cache=UsdGeom.XformCache()
    for row,original in zip(rows,checkpoint['meshes']):
        src=source.GetPrimAtPath(original['destination_prim']);dst=target.GetPrimAtPath(row['destination_prim'])
        points=np.asarray(UsdGeom.Mesh(src).GetPointsAttr().Get())
        src_xf=np.asarray(cache.GetLocalToWorldTransform(src)*env_xf)
        dst_xf=np.asarray(cache.GetLocalToWorldTransform(dst))
        np.testing.assert_allclose(points@dst_xf[:3,:3]+dst_xf[3,:3],
                                   points@src_xf[:3,:3]+src_xf[3,:3],atol=1e-7)
    # This fixture authors only the negative-X lever. Its body-local position
    # must remain accessible even with a distant and rotated environment.
    assert native_handle_measurements(target,path,'negative_x')


def test_candidate_install_uses_accepted_partitions_and_derived_placements(tmp_path):
    from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation
    checkpoint,binding=native_fixture(tmp_path,0.)
    lever=binding['handle_mesh_source_prims'][0]
    binding['mesh_face_partitions']={lever:[dict(body='door_handle',face_indices=[0,1,2],side=-1),
                                          dict(body='door_handle',face_indices=[3,4,5],side=1)]}
    stage=Usd.Stage.CreateInMemory();assembly=build_native_articulation(stage,checkpoint,binding)
    # Model an already accepted placement derivative. The runtime installer
    # must copy this placement instead of the earlier checkpoint's placement.
    ornament=next(r for r in assembly['copied_geometry'] if r['source_prim'].endswith('/ornament'))
    UsdGeom.Xformable(stage.GetPrimAtPath(ornament['destination_prim'])).AddTranslateOp().Set((0.,.003,0.))
    from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest
    ornament['source_world_transform']=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(ornament['destination_prim']))).tolist()
    usd=tmp_path/'candidate.usdc';stage.GetRootLayer().Export(str(usd))
    checkpoint_path=tmp_path/'checkpoint.json';checkpoint_path.write_text(json.dumps(checkpoint))
    candidate_path=tmp_path/'candidate.json';candidate_path.write_text(json.dumps(dict(
        scene_id='fixture',source_prim='/Door',status='articulation_candidate_generated',
        source_checkpoint=str(checkpoint_path),generated_usd=str(usd),binding=binding,assembly=assembly,
        source_structure=dict(hinge_marker='/Door/marker'))))
    record=dict(scene_id='fixture',source_prim='/Door',native_candidate_result=str(candidate_path),
        normal_xy=[0.,1.],center=[2.5,-3.,.4],hinge_side='right',door_width_m=1.004,
        opening_world_z_sign=1,yaw_rad=math.pi/2,source_leaf_body_prims=['/Door/group_0001/panel'])
    loaded,source=load_native_binding(record);asset=SimpleNamespace();configure_native_asset(asset,record,loaded,source)
    target=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(target,'/Installed')
    UsdGeom.Xform.Define(target,'/Installed/door_panel')
    UsdGeom.Xform.Define(target,'/Installed/door_handle').AddTranslateOp().Set(Gf.Vec3d(*asset.fitted_handle_local_m))
    rows=install_native_cad(target,'/Installed',asset.native_geometry_binding)
    matrix=Gf.Matrix4d(1.);matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),90.));matrix.SetTranslateOnly(Gf.Vec3d(*record['center']));root.AddTransformOp().Set(matrix)
    assert len(rows)==5
    assert audit_native_initial_geometry(target,rows)['max_world_vertex_error_m']<1e-7
    handles=[r for r in rows if r['source_prim']==lever]
    assert len(handles)==2
    assert sum(len(UsdGeom.Mesh(target.GetPrimAtPath(r['destination_prim'])).GetFaceVertexCountsAttr().Get()) for r in handles)==6
    for row,original in zip(rows,assembly['copied_geometry']):
        assert mesh_digest(target.GetPrimAtPath(row['destination_prim']))==mesh_digest(stage.GetPrimAtPath(original['destination_prim']))
