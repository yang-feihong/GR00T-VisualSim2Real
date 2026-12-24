"""Runtime-only friction scaling for every object placed by the pick task."""

OBJECT_FRICTION_SCALE = 10.0


def scale_object_contact_materials(stage, root_path):
    from pxr import Usd, UsdPhysics, UsdShade

    root = stage.GetPrimAtPath(root_path)
    # Author per-collider bindings without modifying shared source assets.
    while True:
        instances = [p for p in Usd.PrimRange(root) if p.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    materials = {}
    for collider in Usd.PrimRange(root):
        if not collider.HasAPI(UsdPhysics.CollisionAPI):
            continue
        source, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial('physics')
        key = str(source.GetPath()) if source else None
        if key not in materials:
            material = UsdShade.Material.Define(stage, f'{root_path}/PickContactMaterials/material_{len(materials)}')
            physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            if source and source.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                # Preserve combine modes, restitution and other material settings.
                for schema in source.GetPrim().GetAppliedSchemas():
                    if schema == 'PhysxMaterialAPI':
                        material.GetPrim().ApplyAPI(schema)
                for attr in source.GetPrim().GetAttributes():
                    if attr.GetName().startswith(('physics:', 'physxMaterial:')) and attr.HasValue():
                        material.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
                original = UsdPhysics.MaterialAPI(source.GetPrim())
                static = original.GetStaticFrictionAttr().Get()
                dynamic = original.GetDynamicFrictionAttr().Get()
            else:
                # PhysX's material for shapes with no physics material binding.
                static = dynamic = .5
                physics.CreateRestitutionAttr(0.)
            physics.CreateStaticFrictionAttr(float(static) * OBJECT_FRICTION_SCALE)
            physics.CreateDynamicFrictionAttr(float(dynamic) * OBJECT_FRICTION_SCALE)
            materials[key] = material
        UsdShade.MaterialBindingAPI.Apply(collider).Bind(
            materials[key], UsdShade.Tokens.strongerThanDescendants, 'physics')
