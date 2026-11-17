"""Partition static scene variants at authored changes, retaining every collider."""
from pathlib import Path


def _layer_changes(path, canonical, root_path, seen=None):
    """Only overlay opinions are changes; do not inspect large source arrays."""
    from pxr import Sdf
    seen = set() if seen is None else seen
    path = Path(path).resolve()
    if path == canonical or path in seen:
        return set()
    seen.add(path)
    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise ValueError('Missing scene overlay: ' + str(path))
    changed = set()
    def visit(prim):
        # Empty over ancestors only contain child opinions. A property, schema,
        # activity or reference opinion changes the complete subtree below it.
        fields = set(prim.ListInfoKeys()) - {'specifier', 'typeName', 'primChildren', 'propertyChildren'}
        meaningful = bool(prim.properties) or bool(fields) or bool(prim.typeName)
        nonlocal_physics = any(
            isinstance(prop, Sdf.RelationshipSpec)
            or prop.name in ('physics:dynamicFriction', 'physics:staticFriction', 'physics:restitution')
            or prop.name.startswith('physxMaterial:')
            for prop in prim.properties.values())
        if nonlocal_physics or 'PhysicsMaterialAPI' in str(prim.GetInfo('apiSchemas') or ''):
            changed.add('')
        if meaningful:
            if prim.path.HasPrefix(root_path):
                relative = str(prim.path.MakeRelativePath(root_path))
                changed.add('' if relative == '.' else '/' + relative)
            else:
                # External physics material/relationship edits may affect the
                # whole room. Keep that variant separate rather than guessing.
                changed.add('')
        for child in prim.nameChildren.values():
            visit(child)
    for prim in layer.rootPrims:
        visit(prim)
    for sublayer in layer.subLayerPaths:
        resolved = Sdf.ComputeAssetPathRelativeToLayer(layer, sublayer)
        changed.update(_layer_changes(resolved, canonical, root_path, seen))
    return changed


def partition_static_scene_roots(stage, scene_roots):
    """Common subtrees share parsing; changed subtrees retain exact variant keys.

    Input identities are (resolved USD, replacement paths), as supplied by
    SceneAssembly. Plain asset identities keep the existing whole-room policy.
    Returned roots never overlap within a room, so no shape is dropped or parsed
    twice. Dynamic rooms keep their existing eligibility checks and are unsplit.
    """
    from pxr import Sdf, Usd, UsdPhysics
    from .scene_sources import _canonical_scene_source

    families, unchanged = {}, []
    for root, identity in scene_roots:
        if not (isinstance(identity, tuple) and len(identity) == 2 and Path(identity[0]).is_file()):
            unchanged.append((root, identity))
            continue
        canonical = _canonical_scene_source(identity[0])
        if canonical is None:
            unchanged.append((root, identity))
            continue
        families.setdefault(str(canonical), []).append((root, identity))
    units = list(unchanged)
    for family, rooms in families.items():
        representatives = {}
        for root, identity in rooms:
            representatives.setdefault(identity, root)
        if len(representatives) == 1:
            units.extend(rooms)
            continue
        base = Path(family).resolve()
        default = Sdf.Layer.FindOrOpen(str(base)).defaultPrim
        if not default:
            units.extend(rooms)
            continue
        source_root = Sdf.Path('/' + default)
        affected, overlay_changes = set(), set()
        for (asset, replacements), _ in representatives.items():
            changes = _layer_changes(asset, base, source_root)
            overlay_changes.update(changes)
            affected.update(changes)
            for change in replacements or ():
                if isinstance(change, tuple) and len(change) == 2 and change[0] == 'dynamic_mechanisms':
                    affected.update(change[1])
                else:
                    affected.add(change)
        # Do not split a compound/merged collider or inherit a dynamic body from
        # outside a replication unit. Cache enabled collider ancestor paths for
        # each existing variant while checking its eligibility exactly once.
        ancestors = {}
        dynamic = False
        for identity, root in representatives.items():
            enabled = set()
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
                if (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
                        or prim.IsA(UsdPhysics.Joint)):
                    dynamic = True
                    break
                if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False:
                    relative = str(prim.GetPath())[len(root):]
                    enabled.add(relative)
                    while relative:
                        relative = relative.rsplit('/', 1)[0]
                        enabled.add(relative)
            ancestors[identity] = enabled
            if dynamic:
                break
        if dynamic:
            units.extend(rooms)
            continue
        expanded = set()
        for relative in affected:
            outer = relative
            prefixes = ['', *['/' + '/'.join(relative.strip('/').split('/')[:i])
                               for i in range(1, len(relative.strip('/').split('/')) + 1)]]
            for prefix in prefixes:
                for root in representatives.values():
                    prim = stage.GetPrimAtPath(root + prefix)
                    if prim and (prim.HasAPI(UsdPhysics.CollisionAPI)
                                 or 'PhysxMeshMergeCollisionAPI' in prim.GetAppliedSchemas()):
                        outer = prefix
                        break
                if outer != relative or prefix == relative:
                    break
            # A replaced visual-only door changes no physics. Omitting it
            # must not split an otherwise identical furniture/room subtree.
            if relative in overlay_changes or any(outer in paths for paths in ancestors.values()):
                expanded.add(outer)
        affected = expanded
        def inside(path, parent):
            return not parent or path == parent or path.startswith(parent + '/')
        def walk(relative):
            if any(inside(relative, dirty) for dirty in affected):
                for root, identity in rooms:
                    if relative in ancestors[identity]:
                        units.append((root + relative, ('variant-subtree', identity, relative)))
                return
            below = [dirty for dirty in affected if inside(dirty, relative)]
            if not below:
                for root, identity in rooms:
                    if relative in ancestors[identity]:
                        units.append((root + relative, ('common-subtree', family, relative)))
                return
            names = set()
            for dirty in below:
                rest = dirty[len(relative):].strip('/')
                if rest:
                    names.add(rest.split('/')[0])
            for root in representatives.values():
                prim = stage.GetPrimAtPath(root + relative)
                if prim:
                    names.update(child.GetName() for child in prim.GetChildren())
            for name in sorted(names):
                walk(relative + '/' + name)
        walk('')
    return units
