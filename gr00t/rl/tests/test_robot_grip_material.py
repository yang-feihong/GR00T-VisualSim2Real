"""Resolve common jaw physics on actual robot colliders after cloning."""

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from gr00t.rl.robot_control.contact_materials import install_gripper_contact_material
from gr00t.rl.utils.b2z1_asset import ROBOT_USD
from gr00t.rl.robot_control.geometry import is_gripper_collider


@pytest.mark.parametrize("clone_mode", ["inherit", "copy"])
def test_shared_material_reaches_cloned_jaw_colliders_without_changing_objects(clone_mode):
    stage = Usd.Stage.CreateInMemory()
    source = stage.DefinePrim("/World/envs/env_0", "Xform")
    robot = stage.DefinePrim(str(source.GetPath()) + "/Robot", "Xform")
    assert robot.GetReferences().AddReference(str(ROBOT_USD))

    native = UsdShade.Material.Define(stage, "/World/NativeMaterial")
    native_physics = UsdPhysics.MaterialAPI.Apply(native.GetPrim())
    native_physics.CreateStaticFrictionAttr(0.75)
    native_physics.CreateDynamicFrictionAttr(0.5)
    target = UsdGeom.Cube.Define(stage, str(source.GetPath()) + "/PickObject").GetPrim()
    UsdPhysics.CollisionAPI.Apply(target)
    UsdShade.MaterialBindingAPI.Apply(target).Bind(native, materialPurpose="physics")
    # Existing descendant bindings must not defeat the common jaw material.
    for name in ("link06", "gripperMover"):
        child = stage.GetPrimAtPath(f"{robot.GetPath()}/{name}/collisions")
        assert child.IsValid()
        UsdShade.MaterialBindingAPI.Apply(child).Bind(
            native, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    if clone_mode == "inherit":
        stage.DefinePrim("/World/envs/env_1", "Xform").GetInherits().AddInherit(source.GetPath())
    else:
        assert Sdf.CopySpec(stage.GetRootLayer(), source.GetPath(),
                            stage.GetRootLayer(), Sdf.Path("/World/envs/env_1"))

    roots = [f"/World/envs/env_{i}/Robot" for i in range(2)]
    material = install_gripper_contact_material(stage, roots)
    for root in roots:
        for name in ("link06", "gripperMover"):
            body = stage.GetPrimAtPath(f"{root}/{name}")
            colliders = [p for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                         if p.HasAPI(UsdPhysics.CollisionAPI)]
            assert colliders
            for collider in colliders:
                bound, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                if not is_gripper_collider(collider.GetPath()):
                    assert bound.GetPath() == native.GetPath()
                    continue
                assert bound.GetPath() == material.GetPath()
                physics = UsdPhysics.MaterialAPI(bound.GetPrim())
                assert physics.GetStaticFrictionAttr().Get() == pytest.approx(11.0)
                assert physics.GetDynamicFrictionAttr().Get() == pytest.approx(10.0)
        foot = stage.GetPrimAtPath(root + "/FL_foot")
        bound, _ = UsdShade.MaterialBindingAPI(foot).ComputeBoundMaterial("physics")
        assert not bound

    for i in range(2):
        target = stage.GetPrimAtPath(f"/World/envs/env_{i}/PickObject")
        bound, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial("physics")
        assert bound.GetPath() == native.GetPath()
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == pytest.approx(0.5)
