"""Offline compilation of measured CAD into common scene-mechanism assets."""
# Current corrected assets only; see docs/vlnverse_current_asset_policy_zh.md.
# Source prims kept for provenance/material transfer must not be reactivated
# as alternative collision geometry in analysis or deployment.

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace


def production_scene_configs(records):
    """Use the existing recipe once offline, including the multi-spawner props."""
    from .runtime import configure_scene

    cfg = SimpleNamespace(scene=SimpleNamespace(env_spacing=64.), doorman_randomize_robot_init=False)
    args = SimpleNamespace(episode_seeds=list(range(1700, 1700 + len(records))),
        seed=1700, num_envs=len(records), vlnverse_source_doorways=records,
        doorman_source_asset_snapshots=None, door_motion='push',
        doorman_door_open_io='in', disable_rgb_cameras=True)
    configure_scene(cfg, args)
    ordered = []
    for group, rows in cfg.doorman_door_groups:
        for row, asset in zip(rows, group.spawn.assets_cfg, strict=True):
            for name in ('mass_props', 'rigid_props', 'collision_props', 'activate_contact_sensors'):
                value = getattr(group.spawn, name, None)
                if value is not None and hasattr(asset, name):
                    setattr(asset, name, value)
            ordered.append((row, asset))
    return [asset for _, asset in sorted(ordered)]


def preserve_source_materials(stage, path, record, *, source_stage=None):
    """Localize original shader graphs and retain per-face material binding."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade
    from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path

    source = source_stage or Usd.Stage.Open(str(resolved_vlnverse_scene_path(record['source_usd'])))
    # Some upstream CAD descendants are inactive. Inspect them in a private
    # session layer without dirtying or saving the shared source asset.
    source.SetEditTarget(source.GetSessionLayer())
    from .dimensions import activate_descendants
    source_root = source.GetPrimAtPath(record['source_prim'])
    if not source_root:
        raise ValueError('Missing source CAD root for material transfer')
    source_root.SetActive(True)
    activate_descendants(source, source_root)
    root = stage.GetPrimAtPath(path)
    mapping = json.loads(root.GetCustomDataByKey('native_cad_geometry_mapping'))
    candidate = json.loads(Path(record['native_candidate_result']).read_text())
    rows = candidate['assembly']['copied_geometry']
    if len(mapping) != len(rows):
        raise ValueError('Compiled CAD mapping does not match candidate')
    materials = {}
    stats = dict(materials=0, bound_meshes=0, bound_subsets=0)

    def material_copy(material):
        source_path = str(material.GetPath())
        if source_path not in materials:
            local_path = path + '/SceneMaterials/Material_%04d' % len(materials)
            # Flatten only a shader subtree, never the room's mesh geometry.
            temporary = Usd.Stage.CreateInMemory()
            prim = temporary.DefinePrim('/Material', 'Material')
            prim.GetReferences().AddReference(str(source.GetRootLayer().realPath), source_path)
            prim.SetActive(True)
            for attribute in material.GetPrim().GetAttributes():
                if attribute.GetName().startswith('outputs:') and attribute.GetConnections():
                    copied = prim.GetAttribute(attribute.GetName())
                    if not copied or not copied.GetConnections():
                        raise ValueError('Source material shader graph could not be transferred: ' + source_path)
            flat = temporary.Flatten()
            Sdf.CreatePrimInLayer(stage.GetEditTarget().GetLayer(), Sdf.Path(local_path).GetParentPath())
            if not Sdf.CopySpec(flat, '/Material', stage.GetEditTarget().GetLayer(), local_path):
                raise RuntimeError('Could not copy scene material: ' + source_path)
            materials[source_path] = UsdShade.Material(stage.GetPrimAtPath(local_path))
        return materials[source_path]

    for transferred, geometry in zip(mapping, rows, strict=True):
        if geometry.get('collision_only'):
            continue
        original = source.GetPrimAtPath(transferred['source_prim'])
        if not original:
            raise ValueError('Missing original CAD prim for material transfer: ' + transferred['source_prim'])
        target = stage.GetPrimAtPath(transferred['destination_prim'])
        material, _ = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial()
        if material:
            UsdShade.MaterialBindingAPI.Apply(target).Bind(material_copy(material))
            stats['bound_meshes'] += 1
        subsets = [prim for prim in original.GetChildren() if prim.IsA(UsdGeom.Subset)]
        selection = geometry.get('source_face_indices')
        for subset in subsets:
            material, _ = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()
            if not material:
                continue
            indices = list(UsdGeom.Subset(subset).GetIndicesAttr().Get())
            if selection is not None:
                members = set(indices)
                indices = [i for i, original_face in enumerate(selection) if original_face in members]
            if not indices:
                continue
            child = UsdGeom.Subset.Define(stage, str(target.GetPath()) + '/' + subset.GetName())
            child.CreateElementTypeAttr(UsdGeom.Tokens.face)
            child.CreateFamilyNameAttr('materialBind')
            child.CreateIndicesAttr(indices)
            UsdShade.MaterialBindingAPI.Apply(child.GetPrim()).Bind(material_copy(material))
            stats['bound_subsets'] += 1
    stats['materials'] = len(materials)
    return stats


def reference_measured_geometry(stage, path, record):
    """Reuse persistent CAD arrays; compiled definitions own only placement/physics."""
    from .source_geometry import GEOMETRY_ATTRIBUTES, mesh_digest

    root = stage.GetPrimAtPath(path)
    mapping = json.loads(root.GetCustomDataByKey('native_cad_geometry_mapping'))
    candidate = json.loads(Path(record['native_candidate_result']).read_text())
    rows = candidate['assembly']['copied_geometry']
    if len(rows) != len(mapping):
        raise ValueError('Compiled geometry reference mapping mismatch')
    for transfer, source in zip(mapping, rows, strict=True):
        target = stage.GetPrimAtPath(transfer['destination_prim'])
        digest = mesh_digest(target)
        for attribute in list(target.GetAttributes()):
            name = attribute.GetName()
            if name in GEOMETRY_ATTRIBUTES or name.startswith('primvars:'):
                target.RemoveProperty(name)
        target.GetReferences().AddReference(candidate['generated_usd'], source['destination_prim'])
        if mesh_digest(target) != digest:
            raise ValueError('Referenced CAD changed geometry or UVs: ' + transfer['source_prim'])


def _compile_definition(stage, record, config, index, output, source_stage):
    from pxr import Gf, Usd, UsdGeom
    from gr00t.rl.scene.mechanism_assets import export_mechanism_definition
    from .native_articulation import audit_native_initial_geometry

    path = '/World/CompileDoor'
    if stage.GetPrimAtPath(path):
        raise RuntimeError('Previous compilation subtree was not released')
    name = record['asset_id'].split(':')[1]
    destination = output / (name + '.usdc')
    identity = dict(schema='compiled_native_source_materials_v1', asset_id=record['asset_id'],
        source_sha256=record['source_root_sha256'], candidate_sha256=record['native_candidate_sha256'],
        geometry_sha256=record['runtime_geometry_sha256'], binding_sha256=record['runtime_binding_sha256'],
        default_physics_seed=1700 + index)
    if not destination.exists():
        config.func(path, config)
        root = stage.GetPrimAtPath(path)
        # Preserve the double reference used by CAD transfer, not float Euler.
        reference = Gf.Matrix4d(1.)
        reference.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(record['yaw_rad'])))
        reference.SetTranslateOnly(Gf.Vec3d(*record['center']))
        transform = UsdGeom.Xformable(root)
        transform.ClearXformOpOrder()
        transform.AddTransformOp().Set(reference)
        mapping = json.loads(root.GetCustomDataByKey('native_cad_geometry_mapping'))
        audit_native_initial_geometry(stage, mapping)
        material_audit = preserve_source_materials(stage, path, record, source_stage=source_stage)
        reference_measured_geometry(stage, path, record)
        root.SetCustomDataByKey('compilation_input', identity)
        root.SetCustomDataByKey('compilation_materials', material_audit)
        export_mechanism_definition(stage, path, destination)
        compiled = Usd.Stage.Open(str(destination))
        compiled_root = compiled.GetDefaultPrim()
        # USD paths in JSON audit metadata need explicit relocation too.
        for row in mapping:
            row['destination_prim'] = '/Mechanism' + row['destination_prim'][len(path):]
        compiled_root.SetCustomDataByKey('native_cad_geometry_mapping', json.dumps(mapping))
        compiled.GetRootLayer().Save()
    else:
        compiled = Usd.Stage.Open(str(destination))
        compiled_root = compiled.GetDefaultPrim()
        if compiled_root.GetCustomDataByKey('compilation_input') != identity:
            raise ValueError('Existing staged definition has different inputs: ' + str(destination))
        mapping = json.loads(compiled_root.GetCustomDataByKey('native_cad_geometry_mapping'))
        material_audit = compiled_root.GetCustomDataByKey('compilation_materials')
    geometry_audit = audit_native_initial_geometry(compiled, mapping)
    return dict(asset_id=record['asset_id'], source_prim=record['source_prim'],
        definition=str(destination), definition_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        default_physics_seed=1700 + index, geometry_audit=geometry_audit,
        materials=material_audit, hinge_side=record['hinge_side'])


def compile_scene_definitions(stage, records, output):
    """Emit reusable definitions, resuming only exact, independently reaudited inputs."""
    from pxr import Usd
    from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs = production_scene_configs(records)
    source = Usd.Stage.Open(str(resolved_vlnverse_scene_path(records[0]['source_usd'])))
    source.SetEditTarget(source.GetSessionLayer())
    results = []
    for index, (record, config) in enumerate(zip(records, configs, strict=True)):
        try:
            result = _compile_definition(stage, record, config, index, output, source)
            result['motion'] = store_motion_metadata(result['definition'], record)
            store_runtime_metadata(result['definition'], config)
            result['definition_sha256'] = hashlib.sha256(Path(result['definition']).read_bytes()).hexdigest()
            results.append(result)
        finally:
            if stage.GetPrimAtPath('/World/CompileDoor'):
                stage.RemovePrim('/World/CompileDoor')
    receipt = dict(scene_id=records[0]['scene_id'], diagnostic_only=True, published=False,
        source_sha256=records[0]['source_root_sha256'], doors=results)
    (output / 'definitions.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def store_motion_metadata(definition, record):
    """Embed the asset catalog's motion capabilities; never infer task support."""
    from pxr import Usd, UsdPhysics, Vt

    motion = dict(supported_motions=list(record['enabled_motions']),
        hinge_side=record['hinge_side'], door_open_io=record['door_open_io'],
        opening_world_z_sign=int(record['opening_world_z_sign']),
        hinge_upper_limit_deg=float(record['max_open_angle_deg']))
    stage = Usd.Stage.Open(str(definition))
    root = stage.GetDefaultPrim()
    identity = root.GetCustomDataByKey('compilation_input') or {}
    if identity.get('asset_id') != record['asset_id']:
        raise ValueError('Motion metadata does not belong to this compiled door')
    hinges = [prim for prim in stage.Traverse()
              if prim.GetName() == 'hinge_joint' and prim.IsA(UsdPhysics.RevoluteJoint)]
    if (len(hinges) != 1 or not math.isclose(
            UsdPhysics.RevoluteJoint(hinges[0]).GetUpperLimitAttr().Get(),
            motion['hinge_upper_limit_deg'], rel_tol=0., abs_tol=1e-5)):
        raise ValueError('Motion declaration disagrees with the compiled hinge limit')
    stored = dict(motion, supported_motions=Vt.StringArray(motion['supported_motions']))
    if root.GetCustomDataByKey('scene_mechanism_motion') != stored:
        root.SetCustomDataByKey('scene_mechanism_motion', stored)
        stage.GetRootLayer().Save()
    return motion


def store_runtime_metadata(definition, config):
    """Bake runtime recipes and reset bounds once, beside the geometry."""
    from dataclasses import asdict
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.scene.door_parameters import physics_recipe
    from gr00t.rl.scene.door_physics import NativeLatchCfg
    from gr00t.rl.robot_control.robot_collision_model import collider_boxes

    stage = Usd.Stage.Open(str(definition))
    root = stage.GetDefaultPrim()
    articulation = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(articulation) != 1:
        raise ValueError('Compiled mechanism must declare exactly one articulation root')
    suffix = str(articulation[0].GetPath())[len(str(root.GetPath())):]
    joint_paths = {}
    for name in ('hinge_joint', 'handle_joint'):
        matches = [prim for prim in stage.Traverse() if prim.GetName() == name and prim.IsA(UsdPhysics.Joint)]
        if len(matches) != 1:
            raise ValueError('Compiled mechanism must declare one ' + name)
        joint_paths[name] = str(matches[0].GetPath())[len(str(root.GetPath())):]
    inspection = Usd.Stage.CreateInMemory()
    reference = UsdGeom.Xform.Define(inspection, '/Root').GetPrim()
    door = UsdGeom.Xform.Define(inspection, '/Root/Door').GetPrim()
    door.GetReferences().AddReference(str(Path(definition).resolve()), '/Mechanism')
    bounds = collider_boxes(inspection, door, relative_to=reference, omit_floors=True)
    boxes = [(name, center.tolist(), axes.tolist(), half.tolist()) for name, center, axes, half in bounds]
    metadata = dict(scene_articulation_root=suffix,
        scene_hinge_joint_path=joint_paths['hinge_joint'],
        scene_handle_joint_path=joint_paths['handle_joint'],
        scene_reset_obstacles=json.dumps(boxes, separators=(',', ':')),
        scene_mechanism_randomization=json.dumps(physics_recipe(config), sort_keys=True),
        scene_passive_physics=json.dumps(asdict(NativeLatchCfg(unlocked_damping_nm_s_per_rad=0.)), sort_keys=True))
    changed = False
    for key, value in metadata.items():
        if root.GetCustomDataByKey(key) != value:
            root.SetCustomDataByKey(key, value)
            changed = True
    if changed:
        stage.GetRootLayer().Save()
    return metadata


def assemble_compiled_room(clearance, definitions, output, *, records, mode='static'):
    """Stage one self-describing room; publication is a separate validation gate."""
    from pxr import Usd, Vt
    from gr00t.rl.scene.mechanism_assets import author_mechanism_reference
    from .collision_clearance import _overlay

    clearance, definitions, output = map(Path, (clearance, definitions, output))
    cuts = json.loads(clearance.with_suffix('.json').read_text())
    manifest = json.loads(definitions.read_text())
    if (manifest['scene_id'] != cuts['scene_id'] or len(manifest['doors']) != cuts['verified_doors']
            or manifest['source_sha256'] != cuts['source_sha256']):
        raise ValueError('Compiled definitions and room clearance do not match')
    if output.exists():
        raise FileExistsError('Refuse to replace a staged room: ' + str(output))
    layer, scene = _overlay(clearance)
    paths = []
    for door in manifest['doors']:
        definition = Path(door['definition'])
        if hashlib.sha256(definition.read_bytes()).hexdigest() != door['definition_sha256']:
            raise ValueError('Compiled door changed before room assembly: ' + door['asset_id'])
        source = scene.GetPrimAtPath(door['source_prim'])
        if not source or source.IsActive():
            raise ValueError('Replaced source door was not disabled: ' + door['source_prim'])
        local = '/InteractiveDoors/Door_' + door['asset_id'].split(':')[1]
        author_mechanism_reference(scene, '/Root' + local, definition,
            asset_id=door['asset_id'], source_prim=door['source_prim'], mode=mode)
        paths.append(local)
    root = scene.GetPrimAtPath('/Root')
    root.SetCustomDataByKey('compiled_scene_mechanisms', 'v1')
    root.SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(paths))
    from .initial_clearance import clear_compiled_frames
    frame_clearance = clear_compiled_frames(scene, records)
    from gr00t.rl.simulator.isaacsim.scene_physics import normalize_nested_kinematic_bodies
    normalize_nested_kinematic_bodies(scene, [('/Root', str(clearance))])
    output.parent.mkdir(parents=True, exist_ok=True)
    layer.Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    if len(reopened.GetPrimAtPath('/Root').GetCustomDataByKey('scene_mechanism_paths')) != len(paths):
        raise ValueError('Compiled room lost its mechanism registry')
    result = dict(scene_id=manifest['scene_id'], diagnostic_only=True, published=False,
        compiled_room=True, source_sha256=cuts['source_sha256'], source=cuts['source'],
        verified_doors=len(paths), staged=str(output),
        staged_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        definition_manifest=str(definitions.resolve()), default_physics=mode,
        scene_mechanism_paths=paths, neighbouring_frame_clearance=frame_clearance)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
