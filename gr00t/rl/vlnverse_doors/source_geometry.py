"""Complete source CAD extraction, independent of task reachability or motion guesses.

The resulting USD is a geometry checkpoint, not a claimed working articulation.
No source mesh is discarded on the basis of size, visibility, or hardware guesses.
"""
import hashlib
import json
from collections import Counter

import numpy as np

from .dimensions import activate_descendants
from .source_contract import source_structure


GEOMETRY_ATTRIBUTES = {
    'points', 'faceVertexCounts', 'faceVertexIndices', 'normals', 'extent',
    'subdivisionScheme', 'orientation', 'doubleSided', 'holeIndices',
    'cornerIndices', 'cornerSharpnesses', 'creaseIndices', 'creaseLengths',
    'creaseSharpnesses', 'interpolateBoundary',
    'faceVaryingLinearInterpolation', 'triangleSubdivisionRule',
    'size', 'radius', 'height', 'axis',
}


def copy_mesh_geometry(source, target):
    """Copy CAD and UV attributes without dangling material or scene references."""
    for attribute in source.GetAttributes():
        name = attribute.GetName()
        if name not in GEOMETRY_ATTRIBUTES and not name.startswith('primvars:'):
            continue
        if attribute.GetNumTimeSamples():
            raise ValueError('animated_source_mesh_requires_time_sample_adapter:' + str(source.GetPath()))
        value = attribute.Get()
        if value is None:
            continue
        copied = target.GetAttribute(name) or target.CreateAttribute(name, attribute.GetTypeName())
        copied.Set(value)
        for key in ('interpolation', 'elementSize'):
            if attribute.HasAuthoredMetadata(key):
                copied.SetMetadata(key, attribute.GetMetadata(key))


def mesh_digest(prim):
    """Hash exact vertex order, polygon topology, surface attributes, and UVs."""
    digest = hashlib.sha256()
    for attribute in sorted(prim.GetAttributes(), key=lambda a: a.GetName()):
        name = attribute.GetName()
        if name not in GEOMETRY_ATTRIBUTES and not name.startswith('primvars:'):
            continue
        value = attribute.Get()
        if value is None:
            continue
        digest.update(name.encode())
        digest.update(str(attribute.GetTypeName()).encode())
        array = np.asarray(value)
        if array.dtype.kind in 'biufc':
            digest.update(str(array.shape).encode())
            digest.update(array.dtype.str.encode())
            digest.update(array.tobytes())
        else:
            digest.update(str(value).encode())
        for key in ('interpolation', 'elementSize'):
            digest.update(str(attribute.GetMetadata(key)).encode())
    return digest.hexdigest()


def mesh_role(path, asset, structure):
    """Unassigned geometry stays present and requires explicit body assignment."""
    leaf = structure.get('leaf_group')
    if leaf and (path == leaf or path.startswith(leaf + '/')):
        return 'moving_leaf_including_hardware'
    for group in asset['groups']:
        if group['path'].rsplit('/', 1)[-1] == 'group_0000' and path.startswith(group['path'] + '/'):
            return 'stationary_frame'
    return 'unassigned_auxiliary'


def audit_saved_geometry(stage, record):
    """Verify serialized geometry and transforms against extraction evidence."""
    from pxr import Usd, UsdGeom
    actual_paths = {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    expected_paths = {row['destination_prim'] for row in record['meshes']}
    if actual_paths != expected_paths:
        raise ValueError('saved_mesh_set_mismatch')
    actual_geometry = {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Gprim)}
    expected_geometry = expected_paths | {r['destination_prim'] for r in record.get('nonmesh_geometry',[]) if 'destination_prim' in r}
    if actual_geometry != expected_geometry:
        raise ValueError('saved_geometry_set_mismatch')
    cache = UsdGeom.XformCache()
    maximum_error = 0.
    for row in record['meshes']:
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if mesh_digest(prim) != row['geometry_sha256']:
            raise ValueError('saved_geometry_digest_mismatch:' + row['source_prim'])
        raw = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
        expected_transform = np.asarray(row['world_transform'])
        actual_transform = np.asarray(cache.GetLocalToWorldTransform(prim))
        expected = raw @ expected_transform[:3, :3] + expected_transform[3, :3]
        actual = raw @ actual_transform[:3, :3] + actual_transform[3, :3]
        error = float(np.max(np.abs(expected-actual))) if len(raw) else 0.
        maximum_error = max(maximum_error, error)
    for row in record.get('nonmesh_geometry', []):
        if 'destination_prim' not in row:
            raise ValueError('source_nonmesh_geometry_not_copied:' + row['path'])
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if not prim or prim.GetTypeName() != row['type'] or mesh_digest(prim) != row['geometry_sha256']:
            raise ValueError('saved_nonmesh_geometry_mismatch:' + row['path'])
        if not np.allclose(np.asarray(cache.GetLocalToWorldTransform(prim)),row['world_transform'],atol=1e-12,rtol=0):
            raise ValueError('saved_nonmesh_transform_mismatch:' + row['path'])
    if maximum_error > 1e-8:
        raise ValueError('saved_world_vertex_mismatch')
    return dict(status='passed', mesh_count=len(actual_paths),
                nonmesh_geometry_count=len(record.get('nonmesh_geometry', [])),
                max_world_vertex_error_m=maximum_error,
                exact_local_geometry_and_topology_hashes_match=True)


def extract_source_geometry(source_stage, asset, destination_stage, *, structure=None):
    """Keep every mesh and audit zero-pose CAD against the live source stage.

    Activation is a session-layer read aid and is restored even on failure.
    All transforms remain world-aligned. No hinge direction is invented here.
    """
    from pxr import Gf, Usd, UsdGeom

    structure = source_structure(asset) if structure is None else dict(structure)
    root = source_stage.GetPrimAtPath(asset['source_prim'])
    if not root:
        raise ValueError('missing_source_prim:' + asset['source_prim'])
    if source_stage.GetEditTarget().GetLayer() != source_stage.GetSessionLayer():
        raise ValueError('source_geometry_extraction_requires_session_edit_target')
    changed = activate_descendants(source_stage, root)
    try:
        UsdGeom.SetStageUpAxis(destination_stage, UsdGeom.GetStageUpAxis(source_stage))
        UsdGeom.SetStageMetersPerUnit(destination_stage, UsdGeom.GetStageMetersPerUnit(source_stage))
        target_root = UsdGeom.Xform.Define(destination_stage, '/SourceDoor').GetPrim()
        destination_stage.SetDefaultPrim(target_root)
        target_root.SetCustomDataByKey('source_asset_id', asset['asset_id'])
        target_root.SetCustomDataByKey('checkpoint_kind', 'complete_source_geometry_without_dynamic_adaptation')
        cache = UsdGeom.XformCache()
        rows = []
        nonmesh = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                if prim.IsA(UsdGeom.Gprim):
                    path = str(prim.GetPath())
                    shape = dict(path=path, type=prim.GetTypeName())
                    if prim.GetTypeName() in ('Cube','Sphere','Cylinder','Cone','Capsule'):
                        role = mesh_role(path, asset, structure)
                        target_path='/SourceDoor/' + role + '/shape_%04d' % len(nonmesh)
                        target = destination_stage.DefinePrim(target_path,prim.GetTypeName())
                        copy_mesh_geometry(prim,target)
                        transform=cache.GetLocalToWorldTransform(prim)
                        UsdGeom.Xformable(target).AddTransformOp().Set(transform)
                        UsdGeom.Imageable(target).CreateVisibilityAttr('inherited')
                        target.SetCustomDataByKey('source_prim',path)
                        shape.update(destination_prim=target_path,role=role,
                                     world_transform=np.asarray(transform).tolist(),
                                     geometry_sha256=mesh_digest(prim))
                        if shape['geometry_sha256']!=mesh_digest(target):
                            raise ValueError('copied_nonmesh_geometry_mismatch:' + path)
                    nonmesh.append(shape)
                continue
            path = str(prim.GetPath())
            role = mesh_role(path, asset, structure)
            target_path = '/SourceDoor/' + role + '/mesh_%04d' % len(rows)
            target = UsdGeom.Mesh.Define(destination_stage, target_path).GetPrim()
            copy_mesh_geometry(prim, target)
            transform = cache.GetLocalToWorldTransform(prim)
            UsdGeom.Xformable(target).AddTransformOp().Set(transform)
            # Source CAD is often hidden because its original physics exporter
            # disabled the assembly. The checkpoint makes all geometry inspectable.
            UsdGeom.Imageable(target).CreateVisibilityAttr('inherited')
            target.SetCustomDataByKey('source_prim', path)
            target.SetCustomDataByKey('body_assignment', role)
            source_hash = mesh_digest(prim)
            copied_hash = mesh_digest(target)
            if source_hash != copied_hash:
                raise ValueError('copied_geometry_digest_mismatch:' + path)
            copied_transform = UsdGeom.XformCache().GetLocalToWorldTransform(target)
            raw = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
            if not np.isfinite(raw).all() or not np.isfinite(np.asarray(transform)).all():
                raise ValueError('nonfinite_source_geometry:' + path)
            expected = raw @ np.asarray(transform)[:3, :3] + np.asarray(transform)[3, :3]
            actual = raw @ np.asarray(copied_transform)[:3, :3] + np.asarray(copied_transform)[3, :3]
            error = float(np.max(np.abs(actual - expected))) if len(raw) else 0.
            if error > 1e-8:
                raise ValueError('copied_world_transform_mismatch:' + path)
            rows.append(dict(source_prim=path, destination_prim=target_path, role=role,
                             geometry_sha256=source_hash, vertex_count=len(raw),
                             world_transform=np.asarray(transform).tolist(),
                             max_world_vertex_error_m=error))
        source_paths = {r['source_prim'] for r in rows}
        inventory_paths = {m['path'] for m in asset['meshes']}
        if not inventory_paths.issubset(source_paths):
            raise ValueError('inventory_mesh_missing_from_extraction:' + json.dumps(sorted(inventory_paths - source_paths)))
        for index, marker in enumerate(asset['hinge_markers']):
            target = UsdGeom.Xform.Define(destination_stage, '/SourceDoor/markers/marker_%04d' % index)
            target.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(marker['world_transform']).flatten()))
            target.GetPrim().SetCustomDataByKey('source_prim', marker['path'])
        roles = dict(Counter(r['role'] for r in rows))
        return dict(asset_id=asset['asset_id'], source_usd=asset['source_usd'],
                    source_prim=asset['source_prim'], structure=structure,
                    geometry_checkpoint_status='all_source_geometry_preserved' if all('destination_prim' in s for s in nonmesh) else 'nonmesh_adapter_required',
                    dynamic_adaptation_status='not_yet_verified',
                    opening_direction_status='requires_intrinsic_source_evidence',
                    geometry_mesh_count=len(rows), role_counts=roles, meshes=rows,
                    nonmesh_geometry=nonmesh, hinge_markers=asset['hinge_markers'],
                    unassigned_geometry_is_not_discarded=True,
                    dimensions_or_world_z_are_not_rejection_criteria=True,
                    handle_placement_rule='existing_doorman_opposite_hinge_free_edge',
                    task_does_not_change_intrinsic_asset=True)
    finally:
        for path in reversed(changed):
            source_stage.GetPrimAtPath(path).SetActive(False)
