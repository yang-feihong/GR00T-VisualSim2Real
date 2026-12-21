"""Compiled scene mechanisms with pre-physics static/dynamic selection.

These utilities author/read USD assets, not task stages. Geometry and mounting
transforms are identical in both states; only dynamic physics ownership changes.
"""
from pathlib import Path

PHYSICS_VARIANT = 'mechanismPhysics'
PHYSICS_MODES = ('static', 'dynamic')
MECHANISM_SCHEMA = 'compiled_scene_mechanism_v1'


def applied_schema_names(prim):
    """Include authored SDK schemas even when its plugin is not loaded offline."""
    names = set(prim.GetAppliedSchemas())
    authored = prim.GetMetadata('apiSchemas')
    if authored is not None:
        names.update(authored.ApplyOperations([]) or ())
    return tuple(sorted(names))


def freeze_physics_subtree(stage, path):
    """Remove dynamic owners, keeping collision and visual data unchanged."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(path)
    if not root:
        raise ValueError('Missing mechanism root: ' + str(path))
    for prim in list(Usd.PrimRange(root)):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        for schema in applied_schema_names(prim):
            if 'Articulation' in schema or 'RigidBody' in schema:
                prim.RemoveAppliedSchema(schema)


def export_mechanism_definition(stage, path, output):
    """Compile authored data, preserving references and retargeting USD paths."""
    from pxr import Sdf, Usd, UsdUtils

    if not stage.GetPrimAtPath(path):
        raise ValueError('Missing mechanism root: ' + str(path))
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('Refuse to replace an existing compiled mechanism: ' + str(output))
    flattened = UsdUtils.FlattenLayerStack(stage)
    layer = Sdf.Layer.CreateNew(str(output))
    if not Sdf.CopySpec(flattened, path, layer, '/Mechanism'):
        raise RuntimeError('Could not compile mechanism: ' + str(path))
    layer.defaultPrim = 'Mechanism'
    # Definitions are metre/Z-up assets, matching the shared scene contract.
    compiled = Usd.Stage.Open(layer)
    from pxr import UsdGeom
    UsdGeom.SetStageMetersPerUnit(compiled, 1.)
    UsdGeom.SetStageUpAxis(compiled, UsdGeom.Tokens.z)
    layer.Save()
    return output


def author_mechanism_reference(stage, path, definition, *, asset_id, source_prim,
                               mode='static'):
    """Keep physics choices weaker than per-episode local overrides."""
    from pxr import UsdGeom

    if mode not in PHYSICS_MODES:
        raise ValueError('Unsupported mechanism physics mode: ' + str(mode))
    if stage.GetPrimAtPath(path):
        raise ValueError('Mechanism already exists: ' + str(path))
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    root.GetReferences().AddReference(str(Path(definition).resolve()), '/Mechanism')
    root.SetCustomDataByKey('scene_mechanism_schema', MECHANISM_SCHEMA)
    root.SetCustomDataByKey('scene_mechanism_asset_id', asset_id)
    root.SetCustomDataByKey('scene_mechanism_source_prim', source_prim)
    variants = root.GetVariantSets().AddVariantSet(PHYSICS_VARIANT)
    for name in PHYSICS_MODES:
        variants.AddVariant(name)
    variants.SetVariantSelection('static')
    with variants.GetVariantEditContext():
        freeze_physics_subtree(stage, path)
    variants.SetVariantSelection(mode)
    return root


def set_mechanism_physics(prim, mode):
    """Select before PhysX parsing; never create geometry in a task callback."""
    if mode not in PHYSICS_MODES:
        raise ValueError('Unsupported mechanism physics mode: ' + str(mode))
    if not prim or prim.GetCustomDataByKey('scene_mechanism_schema') != MECHANISM_SCHEMA:
        raise ValueError('Not a compiled scene mechanism')
    if mode == 'dynamic':
        require_selectable_mechanism(prim)
    variants = prim.GetVariantSets().GetVariantSet(PHYSICS_VARIANT)
    if set(variants.GetVariantNames()) != set(PHYSICS_MODES):
        raise ValueError('Compiled mechanism has incomplete physics states')
    variants.SetVariantSelection(mode)


def require_selectable_mechanism(prim):
    """Permanent target bans also apply to callers bypassing task catalogs."""
    from gr00t.rl.vlnverse_doors.exclusions import require_allowed_target
    require_allowed_target({'asset_id': prim.GetCustomDataByKey('scene_mechanism_asset_id')})
    eligibility = prim.GetCustomDataByKey('target_eligibility') or {}
    if eligibility.get('allowed') is False:
        raise ValueError('Scene mechanism is permanently unavailable as a target: ' + str(prim.GetPath()))


def activate_scene_mechanisms(stage, scene_root, selected_paths, *, episode_seed=None):
    """Select existing entities before PhysX initialization; never build CAD.

    The asset owns the registry, defaults, limits and supported motions. Paths
    are relative to its scene root; an empty selection leaves every door static.
    """
    selected_paths = (selected_paths,) if isinstance(selected_paths, str) else tuple(selected_paths)
    root = stage.GetPrimAtPath(scene_root)
    if not root or root.GetCustomDataByKey('compiled_scene_mechanisms') != 'v1':
        raise ValueError('Scene does not declare compiled mechanisms')
    paths = tuple(root.GetCustomDataByKey('scene_mechanism_paths') or ())
    if len(set(paths)) != len(paths):
        raise ValueError('Scene mechanism registry contains duplicate entries')
    if len(set(selected_paths)) != len(selected_paths) or not set(selected_paths).issubset(paths):
        raise ValueError('Selection must name unique mechanisms from this scene asset')
    if any(not path.startswith('/') or '..' in path.split('/') for path in paths):
        raise ValueError('Scene mechanism path escapes its scene root')
    prims = [stage.GetPrimAtPath(scene_root + path) for path in paths]
    if any(not prim or prim.GetCustomDataByKey('scene_mechanism_schema') != MECHANISM_SCHEMA
           for prim in prims):
        raise ValueError('Scene mechanism registry points to a missing or invalid entity')
    if any(set(prim.GetVariantSets().GetVariantSet(PHYSICS_VARIANT).GetVariantNames()) != set(PHYSICS_MODES)
           for prim in prims):
        raise ValueError('Scene mechanism registry contains incomplete physics states')
    selected = set(selected_paths)
    for path, prim in zip(paths, prims, strict=True):
        if path in selected:
            require_selectable_mechanism(prim)
    if episode_seed is not None and any(not prim.GetCustomDataByKey('scene_mechanism_randomization')
                                       for path, prim in zip(paths, prims, strict=True) if path in selected):
        raise ValueError('Selected mechanism has no asset-owned physics recipe')
    for path, prim in zip(paths, prims, strict=True):
        set_mechanism_physics(prim, 'dynamic' if path in selected else 'static')
        if path in selected and prim.GetCustomDataByKey('native_cad_geometry_mapping'):
            import json
            from pxr import Sdf
            mapping = json.loads(prim.GetCustomDataByKey('native_cad_geometry_mapping'))
            for row in mapping:
                destination = Sdf.Path(row['destination_prim'])
                if destination.HasPrefix(Sdf.Path('/Mechanism')):
                    row['destination_prim'] = str(destination.ReplacePrefix(Sdf.Path('/Mechanism'), prim.GetPath()))
                elif not destination.HasPrefix(prim.GetPath()):
                    raise ValueError('Compiled geometry audit path escapes its mechanism')
            prim.SetCustomDataByKey('native_cad_geometry_mapping', json.dumps(mapping))
        if episode_seed is not None and path in selected:
            from .door_parameters import apply_asset_physics_randomization
            apply_asset_physics_randomization(prim, episode_seed)
    return tuple(stage.GetPrimAtPath(scene_root + path) for path in selected_paths)
