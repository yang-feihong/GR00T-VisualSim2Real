"""Source jamb rebates and leaf hardware must not change replacement dimensions."""
import math
import numpy as np
import pytest
from pxr import Gf,Usd,UsdGeom,UsdPhysics
from gr00t.rl.vlnverse_doors.dimensions import read_source_dimensions,install_source_frame
from gr00t.rl.vlnverse_doors.catalog import _points


def box(stage,path,center,half,collision=False):
    sign=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr((sign*np.array(half)+center).tolist())
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr([0,1,3,2,4,6,7,5,0,4,5,1,2,3,7,6,0,2,6,4,1,5,7,3])
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')


def fixture(tmp_path,yaw):
    p=tmp_path/'source.usda';stage=Usd.Stage.CreateNew(str(p));root=UsdGeom.Xform.Define(stage,'/Door')
    root.AddTranslateOp().Set((1.,-2.,0.));root.AddRotateZOp().Set(math.degrees(yaw))
    UsdGeom.Xform.Define(stage,'/Door/group_0000');UsdGeom.Xform.Define(stage,'/Door/group_0001')
    box(stage,'/Door/group_0000/left',[0,-.46,1.06],[.10,.05,1.06],True)
    box(stage,'/Door/group_0000/right',[0,.46,1.06],[.10,.05,1.06],True)
    box(stage,'/Door/group_0000/top',[0,0,2.08],[.10,.41,.04],True)
    box(stage,'/Door/group_0001/body',[.04,0,1.01],[.02,.40,1.])
    # A wide, short handle must not enlarge leaf width or thickness.
    box(stage,'/Door/group_0001/hardware',[.20,0,1.],[.1,.70,.04])
    stage.GetPrimAtPath('/Door/group_0001').SetActive(False)
    xf=UsdGeom.XformCache().GetLocalToWorldTransform(root.GetPrim())
    hinge=xf.Transform(Gf.Vec3d(.06,-.4,.25))
    record=dict(source_usd=str(p),source_prim='/Door',normal_xy=[math.cos(yaw),math.sin(yaw)],yaw_rad=yaw,hinge_position=list(hinge),hinge_side='left')
    stage.GetRootLayer().Save();return stage,record


@pytest.mark.parametrize('yaw',[0.,.37,math.pi/2])
def test_frame_and_leaf_sizes_are_independent_of_hardware(tmp_path,yaw):
    stage,record=fixture(tmp_path,yaw);actual=read_source_dimensions(stage,record)
    np.testing.assert_allclose(actual['source_leaf_dimensions_m'],[.04,.8,2.],atol=1e-7)
    np.testing.assert_allclose(actual['source_frame_dimensions_m'],[.2,1.02,2.12],atol=1e-7)
    assert actual['door_width_m']-.004==pytest.approx(.8)
    assert actual['door_height_m']-.004==pytest.approx(2.)
    assert not stage.GetPrimAtPath('/Door/group_0001').IsActive()


@pytest.mark.parametrize('yaw',[0.,.37,math.pi/2])
def test_copied_frame_keeps_source_world_geometry_and_collision(tmp_path,yaw):
    stage,record=fixture(tmp_path,yaw);record.update(read_source_dimensions(stage,record))
    destination=Usd.Stage.CreateInMemory();door=UsdGeom.Xform.Define(destination,'/Installed')
    pose=Gf.Matrix4d(1.);pose.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(yaw)));pose.SetTranslateOnly(Gf.Vec3d(*record['center']))
    door.AddTransformOp().Set(pose)
    install_source_frame(destination,'/Installed',record)
    expected=_points(stage.GetPrimAtPath('/Door/group_0000'),UsdGeom.XformCache())
    actual=_points(destination.GetPrimAtPath('/Installed/source_frame'),UsdGeom.XformCache())
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    for p in Usd.PrimRange(destination.GetPrimAtPath('/Installed/source_frame')):
        if p.IsA(UsdGeom.Mesh):
            assert UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            assert UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()=='none'


def test_segmented_leaf_is_measured_without_requiring_a_full_height_mesh(tmp_path):
    stage,record=fixture(tmp_path,0.)
    stage.GetPrimAtPath('/Door/group_0001').SetActive(True)
    stage.RemovePrim('/Door/group_0001/body')
    for i in range(4):box(stage,f'/Door/group_0001/section{i}',[.04,0,.26+i*.5],[.02,.40,.25])
    actual=read_source_dimensions(stage,record)
    np.testing.assert_allclose(actual['source_leaf_dimensions_m'],[.04,.8,2.],atol=1e-7)


def test_leaf_copy_excludes_old_hardware_and_preserves_body_dimensions(tmp_path):
    stage,record=fixture(tmp_path,.37);record.update(read_source_dimensions(stage,record))
    destination=Usd.Stage.CreateInMemory();pose=Gf.Matrix4d(1.)
    pose.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(.37)));pose.SetTranslateOnly(Gf.Vec3d(*record['center']))
    UsdGeom.Xform.Define(destination,'/Installed').AddTransformOp().Set(pose)
    install_source_frame(destination,'/Installed',record,leaf=True)
    actual=_points(destination.GetPrimAtPath('/Installed/source_leaf'),UsdGeom.XformCache())
    stage.GetPrimAtPath('/Door/group_0001').SetActive(True)
    expected=_points(stage.GetPrimAtPath('/Door/group_0001/body'),UsdGeom.XformCache())
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    for p in Usd.PrimRange(destination.GetPrimAtPath('/Installed/source_leaf')):
        if p.IsA(UsdGeom.Mesh):assert UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()=='convexHull'
