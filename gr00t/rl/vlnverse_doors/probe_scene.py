"""Load the same corrected source scene used by the VLNVerse runtime.

Cached source triangles support CAD inspection, but cannot replace the scene's
original collider approximations or materials in a physical acceptance probe.
"""
import hashlib
from pathlib import Path

_LAYER_HASHES = {}


def _hash_file(path):
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _LAYER_HASHES:
        _LAYER_HASHES[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _LAYER_HASHES[key]


def install_source_scene(stage, door_path, record, hinge_world, environment_origin):
    """Reference original geometry; freeze source bodies exactly as runtime does.

    The probe door root is at ``environment_origin + hinge_world``. Its scene
    child cancels the hinge translation, placing the original scene at the
    environment origin without rewriting a source mesh or collision property.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path

    source = str(resolved_vlnverse_scene_path(record['source_structure'].get('collision_scene_usd',record['source_structure']['source_usd'])))
    original = Usd.Stage.Open(source)
    default = str(original.GetDefaultPrim().GetPath())
    if default != '/Root' or not record['source_prim'].startswith(default + '/'):
        raise ValueError('unsupported_source_scene_root')
    if not original.GetPrimAtPath(record['source_prim']):
        raise ValueError('original_door_missing_from_source_scene')

    context = UsdGeom.Xform.Define(stage, door_path + '/scene_context')
    context.AddTranslateOp().Set(Gf.Vec3d(*[-float(v) for v in hinge_world]))
    scene_path = door_path + '/scene_context/source'
    scene = stage.DefinePrim(scene_path, 'Xform')
    scene.GetReferences().AddReference(source, default)
    stage.GetPrimAtPath(scene_path + record['source_prim'].removeprefix(default)).SetActive(False)

    approximations = {}
    collider_count = disabled_scenes = disabled_bodies = 0
    for prim in Usd.PrimRange(scene):
        if prim.IsA(UsdPhysics.Scene):
            prim.SetActive(False)
            disabled_scenes += 1
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            disabled_bodies += 1
        if (prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False):
            collider_count += 1
            approximation = (str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
                             if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else 'none')
            approximations[approximation] = approximations.get(approximation, 0) + 1

    dependencies = [dict(path=layer.realPath, sha256=_hash_file(layer.realPath))
                    for layer in original.GetUsedLayers() if Path(layer.realPath).is_file()]
    return dict(path=source, sha256=_hash_file(source), source_scene_dependencies=dependencies,
                representation='direct_corrected_original_scene_reference',
                collision_approximations=approximations, collider_count=collider_count,
                disabled_source_physics_scenes=disabled_scenes,
                disabled_source_rigid_bodies=disabled_bodies,
                excluded_original_door=record['source_prim'], mandatory_scene_corrections=True,
                source_properties_preserved=not bool(record.get('collision_only_clearance') or record.get('ceiling_collision_clearance') or record.get('door_top_wall_clearance') or record.get('door_intrusion_clearance')),
                collision_only_clearance=record.get('collision_only_clearance'),
                door_top_wall_clearance=record.get('door_top_wall_clearance'),
                door_intrusion_clearance=record.get('door_intrusion_clearance'),
                ceiling_collision_clearance=record.get('ceiling_collision_clearance'), scene_world_origin_m=list(environment_origin),
                door_world_origin_m=[float(a)+float(b) for a,b in zip(environment_origin, hinge_world)])
