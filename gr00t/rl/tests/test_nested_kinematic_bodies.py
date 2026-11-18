"""Background body repair must preserve geometry and legitimate dynamic owners."""
import pytest
pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt
from gr00t.rl.simulator.isaacsim.scene_physics import normalize_nested_kinematic_bodies


def test_referenced_frame_rejoins_kinematic_owner_without_moving_geometry():
    source = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(source, '/Asset')
    frame = UsdGeom.Cube.Define(source, '/Asset/frame').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(frame)
    UsdPhysics.CollisionAPI.Apply(frame)
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Room').GetPrim()
    root.SetCustomDataByKey('compiled_scene_mechanisms', 'v1')
    root.SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/Mechanism']))
    parent = UsdGeom.Xform.Define(stage, '/Room/Background').GetPrim()
    parent.GetReferences().AddReference(source.GetRootLayer().identifier, '/Asset')
    UsdGeom.Xformable(parent).AddTranslateOp().Set(Gf.Vec3d(3, 4, 5))
    UsdPhysics.RigidBodyAPI.Apply(parent).CreateKinematicEnabledAttr(True)
    child = stage.GetPrimAtPath('/Room/Background/frame')
    before = UsdGeom.XformCache().GetLocalToWorldTransform(child)
    assert normalize_nested_kinematic_bodies(stage, [('/Room', 'asset')]) == [str(child.GetPath())]
    assert not child.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.RigidBodyAPI(parent).GetRigidBodyEnabledAttr().Get() is True
    assert child.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.XformCache().GetLocalToWorldTransform(child) == before
    assert UsdPhysics.RigidBodyAPI(frame).GetRigidBodyEnabledAttr().Get() is True


@pytest.mark.parametrize('protected', ['registered', 'jointed', 'reset', 'dynamic_parent', 'uncompiled'])
def test_legitimate_dynamic_bodies_remain_unchanged(protected):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Room').GetPrim()
    if protected != 'uncompiled':root.SetCustomDataByKey('compiled_scene_mechanisms', 'v1')
    if protected == 'registered':root.SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/Parent']))
    parent = UsdGeom.Xform.Define(stage, '/Room/Parent').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(parent).CreateKinematicEnabledAttr(protected != 'dynamic_parent')
    child = UsdGeom.Cube.Define(stage, '/Room/Parent/Child').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(child)
    UsdPhysics.CollisionAPI.Apply(child)
    if protected == 'reset':UsdGeom.Xformable(child).SetResetXformStack(True)
    if protected == 'jointed':
        joint=UsdPhysics.FixedJoint.Define(stage, '/Room/Joint')
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
    assert normalize_nested_kinematic_bodies(stage, [('/Room', 'asset')]) == []
    assert UsdPhysics.RigidBodyAPI(child).GetRigidBodyEnabledAttr().Get() is True
