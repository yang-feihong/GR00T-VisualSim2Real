"""Publish offline collision simplification while retaining visible source CAD.

The optimizer's geometry is in centered world metres.  Collision children keep
the original prim prefix (contact roles and rigid-body ownership), while their
double-precision transforms avoid converting large coordinates back to float32
source coordinates.  This module performs no task-time geometry generation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


COLLISION_CHILD = "__CollisionSimplified1mm"
PUBLICATION_RECIPE_VERSION = 3
ROUNDTRIP_BUDGET_M = 0.00005


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json_atomic(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _portable_asset(value, source_layer, scene_source):
    from pxr import Sdf

    if not value:
        return value
    resolved = Sdf.ComputeAssetPathRelativeToLayer(source_layer, value)
    if Path(resolved).is_file():
        return resolved
    normalized = value.replace("\\", "/")
    marker = "/" + scene_source.parent.name + "/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        local = scene_source.parent / suffix
        if ".." not in Path(suffix).parts and local.is_file():
            return str(local)
    return resolved


def editable_scene(source):
    """Copy root opinions, resolving paths in their original layer context."""
    from pxr import Sdf, Usd, UsdUtils

    source = Path(source).resolve()
    original = Sdf.Layer.FindOrOpen(str(source))
    if original is None:
        raise ValueError("Cannot open source scene: " + str(source))
    layer = Sdf.Layer.CreateAnonymous("collision_simplification.usda")
    layer.TransferContent(original)
    UsdUtils.ModifyAssetPaths(layer, lambda value: _portable_asset(value, original, source))
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    return stage


def _make_editable(stage, path):
    """Author instance-local collision opinions without touching shared files."""
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError("Missing source Mesh: " + path)
    while prim.IsInstanceProxy():
        parent = prim
        while parent and not parent.IsInstance():
            parent = parent.GetParent()
        if not parent:
            raise ValueError("Cannot locate instance owner: " + path)
        parent.SetInstanceable(False)
        prim = stage.GetPrimAtPath(path)
    return prim


def _collision_owner(prim):
    from pxr import UsdPhysics

    while prim and not prim.HasAPI(UsdPhysics.CollisionAPI):
        prim = prim.GetParent()
    if not prim:
        raise ValueError("Mesh has no collision owner")
    return prim


def _copy_collision_properties(source, owner, clone, *, preserve_collision_enabled=False):
    """Copy collider settings only; never create a second rigid body or mass.

    Newly authored collider children must be enabled. Materializing an existing
    Mesh must instead keep its authored opinion, including an explicit
    ``collisionEnabled = False`` inside a merge collection.
    """
    from pxr import Sdf, UsdPhysics

    names = {"PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"}
    existing = clone.GetMetadata("apiSchemas")
    if existing is not None:
        names.update(existing.GetAppliedItems())
    for prim in (owner, source):
        raw = prim.GetMetadata("apiSchemas")
        if raw is not None:
            names.update(name for name in raw.GetAppliedItems()
                         if "CollisionAPI" in name and name != "PhysxMeshMergeCollisionAPI")
        for attribute in prim.GetAttributes():
            name = attribute.GetName()
            if (name not in ("physics:collisionEnabled", "physics:approximation")
                    and not name.startswith(("physxCollision:", "physxSDFMeshCollision:",
                                             "physxTriangleMeshCollision:", "physxConvexHullCollision:",
                                             "physxConvexDecompositionCollision:"))):
                continue
            if attribute.GetNumTimeSamples():
                raise ValueError("Animated collider setting needs an explicit adapter: " + name)
            value = attribute.Get()
            if value is not None:
                target = clone.GetAttribute(name) or clone.CreateAttribute(
                    name, attribute.GetTypeName(), attribute.IsCustom())
                target.Set(value)
    clone.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(sorted(names)))
    UsdPhysics.CollisionAPI.Apply(clone)
    if preserve_collision_enabled:
        for prim in (source, owner):
            api = UsdPhysics.CollisionAPI(prim) if prim.HasAPI(UsdPhysics.CollisionAPI) else None
            attr = api.GetCollisionEnabledAttr() if api else None
            if attr and attr.Get() is not None:
                UsdPhysics.CollisionAPI(clone).CreateCollisionEnabledAttr(attr.Get())
                break
    else:
        UsdPhysics.CollisionAPI(clone).CreateCollisionEnabledAttr(True)


def explicit_mesh_colliders(stage, pristine, mesh_paths):
    """Replace inherited merge collections with their actual per-Mesh shapes.

    A merge collection targets the visible source Mesh, even after its local
    CollisionAPI is disabled. Leaving it active would cook original geometry
    alongside the replacement. Make the existing enabled Mesh inventory explicit
    before removing only the merge API; keep all visual and collection opinions.
    """
    from pxr import Usd, UsdGeom

    merges = []
    for prim in Usd.PrimRange(pristine.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        schemas = prim.GetMetadata("apiSchemas")
        if schemas and "PhysxMeshMergeCollisionAPI" in schemas.GetAppliedItems():
            merges.append(str(prim.GetPath()))
    materialized = 0
    for path in mesh_paths:
        if not any(path == root or path.startswith(root + "/") for root in merges):
            continue
        source = pristine.GetPrimAtPath(path)
        _copy_collision_properties(source, _collision_owner(source), _make_editable(stage, path),
                                   preserve_collision_enabled=True)
        materialized += 1
    for path in merges:
        prim = _make_editable(stage, path)
        # Preserve default-valued API properties as explicit opinions when
        # removing a non-geometric compound collider's API schema.
        attributes = [(a.GetName(), a.GetTypeName(), a.IsCustom(), a.Get(),
                       [(t, a.Get(t)) for t in a.GetTimeSamples()])
                      for a in prim.GetAttributes() if a.GetName().startswith(("physics:", "physx", "collection:"))]
        relationships = [(r.GetName(), r.IsCustom(), r.GetTargets()) for r in prim.GetRelationships() if r.GetName().startswith(("physics:", "physx", "collection:"))]
        prim.RemoveAppliedSchema("PhysxMeshMergeCollisionAPI")
        if not prim.IsA(UsdGeom.Mesh):
            prim.RemoveAppliedSchema("PhysicsCollisionAPI")
        for name, kind, custom, value, samples in attributes:
            target = prim.GetAttribute(name) or prim.CreateAttribute(name, kind, custom)
            if value is not None:
                target.Set(value)
            for sample, sample_value in samples:
                target.Set(sample_value, sample)
        for name, custom, targets in relationships:
            (prim.GetRelationship(name) or prim.CreateRelationship(name, custom)).SetTargets(targets)
    return dict(disabled_merge_owners=merges, explicit_source_meshes=materialized)


def planar_orientations(vertices, original, candidate):
    """Retain the source plane's collision sides after convex retriangulation."""
    triangles = vertices[candidate].astype(np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal = normals[np.argmax(np.linalg.norm(normals, axis=1))]
    triangles = vertices[original].astype(np.float64)
    source_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    projection = source_normals @ normal
    threshold = np.max(np.abs(projection), initial=0.) * 1e-8
    positive, negative = bool(np.any(projection > threshold)), bool(np.any(projection < -threshold))
    if positive and negative:
        both = np.concatenate((candidate, candidate[:, ::-1]))
        return (both, "preserved_both_source_sides") if len(both) < len(original) else (None, "oriented_candidate_has_no_reduction")
    if negative:
        return candidate[:, ::-1].copy(), "restored_source_winding"
    return candidate, "source_winding_preserved"


def author_collision_child(stage, source_prim, vertices, faces, origin, *, scale):
    """Author a compact collider, preserving the visible Mesh and path prefix."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    path = str(source_prim.GetPath())
    source_mesh = UsdGeom.Mesh(source_prim)
    if source_mesh.GetPointsAttr().GetNumTimeSamples():
        raise ValueError("Animated source Mesh needs an explicit adapter: " + path)
    faces = np.asarray(faces, dtype=np.uint32).reshape(-1, 3)
    if not len(faces):
        raise ValueError("A nonempty collision surface cannot be replaced by an empty Mesh")
    used, inverse = np.unique(faces, return_inverse=True)
    indices = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int32)
    transforms = UsdGeom.XformCache()
    original_world = transforms.GetLocalToWorldTransform(source_prim)
    original_points = np.asarray(source_mesh.GetPointsAttr().Get(), dtype=np.float64)
    matrix = np.asarray(original_world)
    # Keep the original collider axes/scales (also its SDF cooking frame).
    # Centering in local coordinates avoids loss of precision from a far-away
    # source origin; only a translation is added beneath the original Mesh.
    linear = matrix[:3, :3]
    if abs(np.linalg.det(linear)) > np.finfo(float).tiny:
        inverse_linear = np.linalg.inv(linear)
        local_origin = (np.asarray(origin) / scale - matrix[3, :3]) @ inverse_linear
    else:
        inverse_linear = np.linalg.pinv(linear)
        local_origin = original_points.mean(0)
    points = np.ascontiguousarray((vertices[used] / scale) @ inverse_linear, dtype=np.float32)
    world = (original_points @ matrix[:3, :3] + matrix[3, :3]) * scale
    quantization = np.linalg.norm((world - origin).astype(np.float32).astype(np.float64)
                                  + origin - world, axis=1).max(initial=0.)
    owner = _collision_owner(source_prim)
    destination = path + "/" + COLLISION_CHILD
    editable = _make_editable(stage, path)
    if stage.GetPrimAtPath(destination):
        raise ValueError("Collision child already exists: " + destination)
    clone_mesh = UsdGeom.Mesh.Define(stage, destination)
    clone = clone_mesh.GetPrim()
    clone_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    clone_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(indices), 3, np.int32)))
    clone_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.reshape(-1)))
    clone_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    clone_mesh.CreateOrientationAttr(source_mesh.GetOrientationAttr().Get())
    clone_mesh.CreateDoubleSidedAttr(source_mesh.GetDoubleSidedAttr().Get())
    clone_mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([points.min(0), points.max(0)])))
    translation = Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(*local_origin))
    UsdGeom.Xformable(clone).MakeMatrixXform().Set(translation)
    UsdGeom.Imageable(clone).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    _copy_collision_properties(source_prim, owner, clone)
    clone.SetCustomDataByKey("collision_simplification_source", path)
    UsdPhysics.CollisionAPI.Apply(editable).CreateCollisionEnabledAttr(False)
    actual_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(clone))
    actual = (points.astype(np.float64) @ actual_matrix[:3, :3] + actual_matrix[3, :3]) * scale
    expected = vertices[used].astype(np.float64) + origin
    roundtrip = np.linalg.norm(actual - expected, axis=1).max(initial=0.)
    if quantization + roundtrip > ROUNDTRIP_BUDGET_M:
        raise ValueError("Source quantization/export exceeds reserved 0.05mm: " + path)
    return dict(source_prim=path, collision_prim=destination, triangles=len(faces),
                referenced_vertices=len(used), source_quantization_m=float(quantization),
                exported_vertex_error_m=float(roundtrip))


def _value_digest(value):
    """Hash typed USD values without allocating giant string representations."""
    if value is None:
        return "none"
    if hasattr(value, "resolvedPath") and hasattr(value, "path"):
        return hashlib.sha256((value.resolvedPath or value.path).encode()).hexdigest()
    try:
        data = np.asarray(value)
        if data.dtype.kind in "biufcSU":
            digest = hashlib.sha256()
            digest.update(str((data.dtype.str, data.shape)).encode())
            digest.update(np.ascontiguousarray(data).tobytes())
            return digest.hexdigest()
    except (ValueError, TypeError):
        pass
    return hashlib.sha256(repr(value).encode()).hexdigest()


def _attribute_digest(attribute, value, scene_source):
    """Compare texture identity in its authored context across relocation."""
    if hasattr(value, "resolvedPath") and hasattr(value, "path"):
        # USD resolves the value against the layer that actually authors it.
        # A stronger property spec may only author metadata or connections.
        # Anchoring that value to the strongest spec changes its identity.
        layers = attribute.GetPropertyStack()
        if value.resolvedPath:
            value = value.resolvedPath
        elif layers:
            value = _portable_asset(value.path, layers[0].layer, scene_source)
        else:
            value = value.resolvedPath or value.path
        return hashlib.sha256(value.encode()).hexdigest()
    return _value_digest(value)


def verify_source_opinions(before, after, root=None):
    """Check every original prim's geometry, materials, transforms and physics."""
    from pxr import Usd, UsdGeom

    checked, meshes = 0, 0
    before_source = Path(before.GetRootLayer().realPath or before.GetRootLayer().identifier)
    after_source = Path(after.GetRootLayer().realPath or after.GetRootLayer().identifier)
    start = before.GetPseudoRoot() if root is None else before.GetPrimAtPath(root)
    for prim in Usd.PrimRange(start, Usd.TraverseInstanceProxies()):
        if prim.IsPseudoRoot():
            continue
        other = after.GetPrimAtPath(prim.GetPath())
        if not other or prim.GetTypeName() != other.GetTypeName():
            raise ValueError("Original prim missing or changed type: " + str(prim.GetPath()))
        is_mesh = prim.IsA(UsdGeom.Mesh)
        meshes += int(is_mesh)
        for attribute in prim.GetAttributes():
            if is_mesh and attribute.GetName() == "physics:collisionEnabled":
                continue
            counterpart = other.GetAttribute(attribute.GetName())
            if (not counterpart or _attribute_digest(attribute, attribute.Get(), before_source)
                    != _attribute_digest(counterpart, counterpart.Get(), after_source)):
                raise ValueError("Original attribute changed: " + str(attribute.GetPath()))
            if attribute.GetTimeSamples() != counterpart.GetTimeSamples():
                raise ValueError("Original animation samples changed: " + str(attribute.GetPath()))
            for sample in attribute.GetTimeSamples():
                if (_attribute_digest(attribute, attribute.Get(sample), before_source)
                        != _attribute_digest(counterpart, counterpart.Get(sample), after_source)):
                    raise ValueError("Original animated value changed: " + str(attribute.GetPath()))
            checked += 1
        for relationship in prim.GetRelationships():
            counterpart = other.GetRelationship(relationship.GetName())
            if not counterpart or relationship.GetTargets() != counterpart.GetTargets():
                raise ValueError("Original relationship changed: " + str(relationship.GetPath()))
        if prim.GetCustomData() != other.GetCustomData():
            raise ValueError("Original prim metadata changed: " + str(prim.GetPath()))
    return dict(original_meshes_checked=meshes, original_attribute_values_checked=checked)


def export_scene(source, input_manifest, mesh_results, output, *, release_id):
    """Integrate every optimizer result; a missing or failed result is fatal."""
    from pxr import Sdf, Usd, UsdGeom, UsdUtils

    source, output = Path(source), Path(output)
    manifest = json.loads(Path(input_manifest).read_text())
    rows = [json.loads(line) for line in Path(mesh_results).read_text().splitlines()]
    inputs = {row["rank"]: row for row in manifest["rows"]}
    results = {row["rank"]: row for row in rows}
    if len(results) != len(rows) or set(inputs) != set(results):
        raise ValueError("Optimizer output does not cover every source Mesh")
    stage = editable_scene(source)
    pristine = Usd.Stage.Open(str(source))
    scale = UsdGeom.GetStageMetersPerUnit(pristine)
    edits, unchanged = [], []
    result_root = Path(mesh_results).parent
    merge_changes = explicit_mesh_colliders(stage, pristine, [row["path"] for row in inputs.values()])
    published_triangles, orientation_changes = 0, []
    for rank in sorted(inputs):
        row, result = inputs[rank], results[rank]
        if row["path"] != result["path"]:
            raise ValueError("Source/result prim identity mismatch")
        original_path = Path(row["input"])
        candidate_path = result_root / f"override_{rank:04d}.npz"
        with np.load(original_path) as original, np.load(candidate_path) as candidate:
            if (not np.array_equal(original["v"], candidate["v"])
                    or not np.array_equal(original["origin"], candidate["origin"])):
                raise ValueError("Optimizer changed vertex positions unexpectedly: " + row["path"])
            if result["status"] == "simplified_validated":
                if (len(candidate["sf"]) >= len(original["f"])
                        or result["observed_maximum_mm"] > .95):
                    raise ValueError("Invalid simplified result: " + row["path"])
                faces = candidate["sf"]
                if result.get("termination") == "validated_planar_retriangulation":
                    faces, action = planar_orientations(candidate["v"], original["f"], faces)
                    orientation_changes.append(dict(source_prim=row["path"], action=action))
                    if faces is None:
                        unchanged.append(row["path"])
                        published_triangles += len(original["f"])
                        continue
                edit = author_collision_child(stage, pristine.GetPrimAtPath(row["path"]),
                    candidate["v"], faces, candidate["origin"], scale=scale)
                edit["observed_maximum_mm"] = result["observed_maximum_mm"]
                edits.append(edit)
                published_triangles += len(faces)
            elif result["status"] in ("kept_empty", "kept_algorithm_converged"):
                if not np.array_equal(original["f"], candidate["sf"]):
                    raise ValueError("Unchanged result differs from source: " + row["path"])
                unchanged.append(row["path"])
                published_triangles += len(original["f"])
            else:
                raise ValueError("Incomplete optimizer result: " + row["path"])
    flat = UsdUtils.FlattenLayerStack(stage)
    metadata = dict(flat.customLayerData)
    metadata.update(source_scene_path=str(source), collision_simplification_release=release_id,
                    collision_simplification_source_sha256=file_sha256(source))
    flat.customLayerData = metadata
    if str(source) in flat.GetExternalReferences():
        raise ValueError("Published scene would reference its own standard path")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not flat.Export(str(output)):
        raise ValueError("USD export failed")
    reopened = Usd.Stage.Open(str(output))
    total = 0
    from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes
    for prim in enabled_collision_meshes(reopened):
        counts = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        total += int(np.maximum(counts - 2, 0).sum())
    expected = published_triangles
    if total != expected:
        raise ValueError(f"Exported collision triangles differ: {total} != {expected}")
    preserved = verify_source_opinions(pristine, reopened)
    # Variant opinions must remain valid when a registered door becomes dynamic.
    dynamic_checks = []
    default = pristine.GetDefaultPrim()
    if default and default.GetCustomDataByKey("compiled_scene_mechanisms"):
        paths = default.GetCustomDataByKey("scene_mechanism_paths") or ()
        for path in paths:
            absolute = str(default.GetPath()) + path
            for instance in (pristine, reopened):
                with Usd.EditContext(instance, instance.GetSessionLayer()):
                    instance.GetPrimAtPath(absolute).GetVariantSets().GetVariantSet(
                        "mechanismPhysics").SetVariantSelection("dynamic")
            dynamic_checks.append(dict(path=absolute,
                **verify_source_opinions(pristine, reopened, root=absolute)))
            pristine.GetSessionLayer().Clear()
            reopened.GetSessionLayer().Clear()
    receipt = dict(scene_source=str(source), source_sha256=file_sha256(source),
                   canonical=str(output), canonical_sha256=file_sha256(output),
                   source_meshes=len(rows), changed_meshes=len(edits), unchanged_meshes=len(unchanged),
                   collision_triangles=total, release_id=release_id, edits=edits,
                   merge_changes=merge_changes, planar_orientation_checks=orientation_changes,
                   optimizer_triangles=sum(row["final_triangles"] for row in rows),
                   preserved_source=preserved, dynamic_mechanism_checks=dynamic_checks, verified=True)
    write_json_atomic(output.with_suffix(".json"), receipt)
    return receipt
