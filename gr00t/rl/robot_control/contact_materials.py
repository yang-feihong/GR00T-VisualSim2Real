"""Shared robot contact materials for all manipulation tasks."""

GRIP_STATIC_FRICTION = 11.0
GRIP_DYNAMIC_FRICTION = 10.0


def install_gripper_contact_material(stage, robot_paths):
    """Bind the high-friction material to both jaws after environment cloning."""
    from pxr import UsdPhysics, UsdShade
    from gr00t.rl.robot_control.geometry import is_gripper_collider

    material = UsdShade.Material.Define(stage, "/World/GripperContactMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(GRIP_STATIC_FRICTION)
    physics.CreateDynamicFrictionAttr(GRIP_DYNAMIC_FRICTION)
    physics.CreateRestitutionAttr(0.0)
    for root in robot_paths:
        for body in ('link06', 'gripperMover'):
            collisions = stage.GetPrimAtPath(f"{root}/{body}/collisions")
            if not collisions.IsValid():
                raise ValueError(f"Missing collision container: {root}/{body}")
            # Individual jaw roots need independent bindings. Their referenced
            # mesh instances stay shared; the mixed arm/jaw container cannot.
            collisions.SetInstanceable(False)
            for jaw in collisions.GetChildren():
                if is_gripper_collider(jaw.GetPath()):
                    UsdShade.MaterialBindingAPI.Apply(jaw).Bind(
                        material, UsdShade.Tokens.strongerThanDescendants, "physics"
                    )
    return material
