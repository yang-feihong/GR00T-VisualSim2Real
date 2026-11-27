"""Shared robot contact materials for all manipulation tasks."""

GRIP_STATIC_FRICTION = 11.0
GRIP_DYNAMIC_FRICTION = 10.0


def install_gripper_contact_material(stage, robot_paths):
    """Bind the high-friction material to both jaws after environment cloning."""
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, "/World/GripperContactMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(GRIP_STATIC_FRICTION)
    physics.CreateDynamicFrictionAttr(GRIP_DYNAMIC_FRICTION)
    physics.CreateRestitutionAttr(0.0)
    for root in robot_paths:
        for name in ("link06", "gripperMover"):
            body = stage.GetPrimAtPath(f"{root}/{name}")
            if not body.IsValid():
                raise ValueError(f"Missing gripper body: {root}/{name}")
            UsdShade.MaterialBindingAPI.Apply(body).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
    return material
