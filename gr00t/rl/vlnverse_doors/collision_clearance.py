"""Offline collision-only floor/ceiling clearance; never change visible CAD."""
import json
from pathlib import Path

import numpy as np

FLOOR_MAX_INTRUSION_M = .01
CLEARANCE_M = .002


def _collision_clone(stage, source, destination, minimum_z):
    from pxr import Gf, UsdGeom, UsdPhysics, Vt
    from .source_geometry import mesh_digest

    before = mesh_digest(source)
    transforms = UsdGeom.XformCache()
    original_transform = transforms.GetLocalToWorldTransform(source)
    points = np.asarray(UsdGeom.Mesh(source).GetPointsAttr().Get(), dtype=float)
    matrix = np.asarray(original_transform)
    world = points @ matrix[:3, :3] + matrix[3, :3]
    changed = world[:, 2] < minimum_z
    if not changed.any():
        return None
    world[changed, 2] = minimum_z
    # A sibling preserves the exact parent transform and joint ownership.
    clone = UsdGeom.Mesh.Define(stage, destination).GetPrim()
    for attribute in source.GetAttributes():
        if attribute.GetNumTimeSamples():
            raise ValueError('animated_collision_mesh_requires_adapter')
        value = attribute.Get()
        if value is None:
            continue
        target = clone.GetAttribute(attribute.GetName()) or clone.CreateAttribute(
            attribute.GetName(), attribute.GetTypeName(), attribute.IsCustom())
        target.Set(value)
        for key in ('interpolation', 'elementSize'):
            if attribute.HasAuthoredMetadata(key):
                target.SetMetadata(key, attribute.GetMetadata(key))
    schemas = source.GetMetadata('apiSchemas')
    if schemas is not None:
        clone.SetMetadata('apiSchemas', schemas)
    owner = source
    while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):
        owner = owner.GetParent()
    if owner and owner.HasAPI(UsdPhysics.MeshCollisionAPI):
        UsdPhysics.MeshCollisionAPI.Apply(clone).CreateApproximationAttr(
            UsdPhysics.MeshCollisionAPI(owner).GetApproximationAttr().Get())
    for relationship in source.GetRelationships():
        clone.CreateRelationship(relationship.GetName()).SetTargets(relationship.GetTargets())
    inv = np.asarray(original_transform.GetInverse())
    local = world @ inv[:3, :3] + inv[3, :3]
    UsdGeom.Mesh(clone).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
    clone.GetAttribute('extent').Set([Gf.Vec3f(*local.min(0)), Gf.Vec3f(*local.max(0))])
    UsdPhysics.CollisionAPI.Apply(clone).CreateCollisionEnabledAttr(True)
    UsdGeom.Imageable(clone).CreateVisibilityAttr('invisible')
    UsdPhysics.CollisionAPI.Apply(source).CreateCollisionEnabledAttr(False)
    assert mesh_digest(source) == before, 'visible_source_geometry_changed'
    return dict(original=str(source.GetPath()), collision=str(clone.GetPath()),
                before_z_min_m=float((points @ matrix[:3, :3] + matrix[3, :3])[:, 2].min()),
                after_z_min_m=float(world[:, 2].min()), moved_vertices=int(changed.sum()),
                visible_geometry_sha256=before)


def _overlay(source):
    from pxr import Sdf, Usd
    layer = Sdf.Layer.CreateAnonymous('collision_clearance.usda')
    layer.subLayerPaths = [str(Path(source).resolve())]
    original = Sdf.Layer.FindOrOpen(str(Path(source).resolve()))
    layer.defaultPrim = original.defaultPrim
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    return layer, stage


def derive_candidate(candidate, destination, floor_top_m, *, max_intrusion_m=FLOOR_MAX_INTRUSION_M):
    """Raise the lower collision boundary within the caller's authorized limit."""
    from pxr import UsdGeom, UsdPhysics
    source = Path(candidate['generated_usd'])
    destination = Path(destination)
    layer, stage = _overlay(source)
    cache = UsdGeom.XformCache()
    active = []
    for row in candidate['assembly']['copied_geometry']:
        if row['body'] != 'door_panel':
            continue
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        xf = np.asarray(cache.GetLocalToWorldTransform(prim))
        active.append((row, prim, points @ xf[:3, :3] + xf[3, :3]))
    low = min(float(points[:, 2].min()) for _, _, points in active)
    intrusion = floor_top_m - low
    if intrusion > max_intrusion_m + 1e-8:
        return dict(status='floor_over_10mm_report_only', intrusion_m=intrusion)
    if intrusion < -CLEARANCE_M:
        return dict(status='already_above_floor', intrusion_m=intrusion)
    edits = []
    added_rows = []
    for row, prim, _ in active:
        target = str(prim.GetPath()) + '_clearance_collision'
        edit = _collision_clone(stage, prim, target, floor_top_m + CLEARANCE_M)
        if edit:
            edits.append(edit)
            added_rows.append(dict(row, destination_prim=target, collision_only=True))
    destination.parent.mkdir(parents=True, exist_ok=True)
    layer.Export(str(destination))
    derived = json.loads(json.dumps(candidate))
    derived['generated_usd'] = str(destination)
    derived['assembly']['copied_geometry'].extend(added_rows)
    derived['collision_only_clearance'] = dict(floor_top_m=floor_top_m, clearance_m=CLEARANCE_M,
        floor_intrusion_before_m=intrusion, edits=edits, source_candidate_usd=str(source),
        rendered_geometry_unchanged=True, hinge_unchanged=True, diagnostic_only=True)
    derived['diagnostic_only'] = True
    derived['physical_validation_complete'] = False
    derived['complete_adaptation_verified'] = False
    result = destination.with_suffix('.json')
    result.write_text(json.dumps(derived, ensure_ascii=False, indent=2)+'\n')
    return dict(status='derived_collision_candidate', result_path=str(result), edits=edits)


def author_ceiling_clearance(stage, ceiling_paths, minimum_z):
    """Author the already selected ceiling owners into an offline edit layer."""
    from pxr import Usd, UsdGeom, UsdPhysics
    edits = []
    for path in sorted(set(ceiling_paths)):
        root = stage.GetPrimAtPath(path)
        if not root:
            raise ValueError('ceiling_contact_source_missing:'+path)
        meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
        if not meshes:
            raise ValueError('ceiling_collider_has_no_mesh:'+path)
        for prim in meshes:
            edit = _collision_clone(stage, prim, str(prim.GetPath())+'_clearance_collision', minimum_z)
            if edit:
                edits.append(edit)
        # Source CAD can put the collider and merge collection on an Xform.
        # Disable that owner too; disabling only its render mesh leaves the
        # original merged collision active alongside the derived collision.
        if root.HasAPI(UsdPhysics.CollisionAPI) and not root.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI(root).CreateCollisionEnabledAttr(False)
    return edits


def derive_ceiling_scene(source, destination, ceiling_paths, door_top_m):
    """Lift lower ceiling collision vertices; retain original visible meshes."""
    layer, stage = _overlay(source)
    edits = author_ceiling_clearance(stage, ceiling_paths, door_top_m + CLEARANCE_M)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    layer.Export(str(destination))
    return dict(path=str(destination), source=str(source), door_top_m=door_top_m,
                clearance_m=CLEARANCE_M, edits=edits, rendered_geometry_unchanged=True,
                diagnostic_only=True)
