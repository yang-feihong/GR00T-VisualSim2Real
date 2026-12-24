"""Scale target and distractor contacts without changing shared asset materials."""
import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from gr00t.rl.pick.contact_materials import scale_object_contact_materials
from gr00t.rl.robot_control.contact_materials import GRIP_STATIC_FRICTION, GRIP_DYNAMIC_FRICTION


def test_pick_objects_scale_inherited_materials_and_preserve_other_contacts():
    stage = Usd.Stage.CreateInMemory()
    original = UsdShade.Material.Define(stage, '/OriginalMaterial')
    physics = UsdPhysics.MaterialAPI.Apply(original.GetPrim())
    physics.CreateStaticFrictionAttr(.8)
    physics.CreateDynamicFrictionAttr(.6)
    physics.CreateRestitutionAttr(.2)
    for name in ('PickObject', 'PickDistractor_0', 'Door'):
        root = UsdGeom.Xform.Define(stage, '/' + name).GetPrim()
        UsdShade.MaterialBindingAPI.Apply(root).Bind(original, materialPurpose='physics')
        collider = UsdGeom.Cube.Define(stage, '/' + name + '/Collider').GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider)
    for name in ('PickObject', 'PickDistractor_0'):
        scale_object_contact_materials(stage, '/' + name)
    for name in ('PickObject', 'PickDistractor_0', 'Door'):
        material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/' + name + '/Collider')).ComputeBoundMaterial('physics')
        actual = UsdPhysics.MaterialAPI(material.GetPrim())
        factor = 1 if name == 'Door' else 10
        assert actual.GetStaticFrictionAttr().Get() == pytest.approx(.8 * factor)
        assert actual.GetDynamicFrictionAttr().Get() == pytest.approx(.6 * factor)
        assert actual.GetRestitutionAttr().Get() == pytest.approx(.2)
    assert physics.GetStaticFrictionAttr().Get() == pytest.approx(.8)
    assert GRIP_STATIC_FRICTION == 1.1
    assert GRIP_DYNAMIC_FRICTION == 1.0


def test_instanced_object_and_unbound_collider_receive_scaled_materials():
    stage = Usd.Stage.CreateInMemory()
    source = UsdGeom.Xform.Define(stage, '/Source').GetPrim()
    collider = UsdGeom.Cube.Define(stage, '/Source/Collider').GetPrim()
    UsdPhysics.CollisionAPI.Apply(collider)
    obj = UsdGeom.Xform.Define(stage, '/PickObject').GetPrim()
    obj.GetReferences().AddInternalReference(source.GetPath())
    obj.SetInstanceable(True)
    scale_object_contact_materials(stage, '/PickObject')
    material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/PickObject/Collider')).ComputeBoundMaterial('physics')
    physics = UsdPhysics.MaterialAPI(material.GetPrim())
    assert physics.GetStaticFrictionAttr().Get() == 5.
    assert physics.GetDynamicFrictionAttr().Get() == 5.
    source_material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial('physics')
    assert not source_material
