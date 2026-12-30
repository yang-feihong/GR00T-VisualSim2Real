"""Normalize loaded Door232 physics without editing its USD asset files."""

ARTICULATION_ROOT = '/source_frame/fixed_joint'


def configure_fixed_base(stage, target):
    """Move the live articulation schemas after snapshot restore, before parsing."""
    from pxr import PhysxSchema, UsdPhysics

    body = stage.GetPrimAtPath(target + '/source_frame')
    fixed = UsdPhysics.FixedJoint(stage.GetPrimAtPath(target + ARTICULATION_ROOT))
    if (not body or not fixed or fixed.GetBody0Rel().GetTargets()
            or list(fixed.GetBody1Rel().GetTargets()) != [body.GetPath()]
            or fixed.GetJointEnabledAttr().Get() is False):
        raise ValueError('Manual Door232 requires an enabled world-to-frame fixed joint')

    anchor = fixed.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(anchor)
    destination = PhysxSchema.PhysxArticulationAPI.Apply(anchor)
    if body.HasAPI(PhysxSchema.PhysxArticulationAPI):
        for name in PhysxSchema.PhysxArticulationAPI.GetSchemaAttributeNames():
            attribute = body.GetAttribute(name)
            if attribute and attribute.HasAuthoredValueOpinion():
                destination.GetPrim().CreateAttribute(name, attribute.GetTypeName()).Set(attribute.Get())
    body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    body.RemoveAPI(PhysxSchema.PhysxArticulationAPI)


def normalized_snapshot_root(snapshot):
    """Return a comparison copy with only the known live schema migration."""
    import copy

    result = copy.deepcopy(snapshot)
    target = result['stage_prim_path']
    prims = {item['path']: item for item in result['prims']}
    body = prims.get(target + '/source_frame')
    if body is None or 'PhysicsArticulationRootAPI' not in body.get('applied_schemas', ()):
        return result
    anchor = prims.get(target + ARTICULATION_ROOT)
    relationships = anchor.get('relationships', {}) if anchor else {}
    if (not anchor or anchor.get('type') != 'PhysicsFixedJoint'
            or relationships.get('physics:body0')
            or relationships.get('physics:body1') != [body['path']]
            or anchor.get('attributes', {}).get('physics:jointEnabled') is False):
        raise ValueError('Manual snapshot requires an enabled world-to-frame fixed joint')
    schemas = body['applied_schemas']
    if 'PhysxArticulationAPI' in schemas:
        for name, value in body.get('attributes', {}).items():
            if name.startswith('physxArticulation:'):
                anchor.setdefault('attributes', {})[name] = copy.deepcopy(value)
    body['applied_schemas'] = [name for name in schemas if name not in
                               ('PhysicsArticulationRootAPI', 'PhysxArticulationAPI')]
    destination = anchor.setdefault('applied_schemas', [])
    for name in ('PhysicsArticulationRootAPI', 'PhysxArticulationAPI'):
        if name not in destination:
            destination.append(name)
    return result
