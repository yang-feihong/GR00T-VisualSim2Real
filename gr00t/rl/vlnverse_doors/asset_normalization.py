"""Bake CAD mesh scales without moving surfaces or changing joint frames."""

import numpy as np


def normalize_meshes(stage, paths=None):
    """Use parent-local metre coordinates, preserving normals and handedness."""
    from pxr import Gf, UsdGeom, Vt

    cache = UsdGeom.XformCache()
    changes = []
    for prim in stage.Traverse():
        if paths is not None and str(prim.GetPath()) not in paths:
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if prim.GetChildren() or any(a.GetNumTimeSamples() for a in prim.GetAttributes()):
            raise ValueError('animated_or_parent_mesh_requires_explicit_adapter:' + str(prim.GetPath()))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        if not len(points):
            continue
        xf = UsdGeom.Xformable(prim)
        if xf.GetResetXformStack():
            raise ValueError('mesh_reset_xform_stack_requires_explicit_adapter:' + str(prim.GetPath()))
        local = np.asarray(xf.GetLocalTransformation())
        world = np.asarray(cache.GetLocalToWorldTransform(prim))
        parent = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent()))
        baked = (points @ local[:3, :3] + local[3, :3]).astype(np.float32)
        error = float(np.max(np.abs(
            points @ world[:3, :3] + world[3, :3]
            - (baked.astype(float) @ parent[:3, :3] + parent[3, :3]))))
        if error > 1e-6:
            raise ValueError('mesh_normalization_exceeds_1um:' + str(prim.GetPath()))
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(baked))
        mesh.GetExtentAttr().Set([Gf.Vec3f(*baked.min(0).tolist()), Gf.Vec3f(*baked.max(0).tolist())])
        normals = mesh.GetNormalsAttr().Get()
        if normals is not None and len(normals):
            transformed = np.asarray(normals, dtype=float) @ np.linalg.inv(local[:3, :3]).T
            norms = np.linalg.norm(transformed, axis=1, keepdims=True)
            transformed /= np.where(norms > 0, norms, 1.)
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(transformed.astype(np.float32)))
        determinant = float(np.linalg.det(local[:3, :3]))
        if determinant < 0:
            orientation = mesh.GetOrientationAttr().Get()
            mesh.GetOrientationAttr().Set(
                UsdGeom.Tokens.leftHanded if orientation == UsdGeom.Tokens.rightHanded
                else UsdGeom.Tokens.rightHanded)
        xf.ClearXformOpOrder()
        # All authored transform values remain inert; the order is empty.
        changes.append(dict(prim=str(prim.GetPath()), original_local_determinant=determinant,
                            max_world_vertex_error_m=error))
    return dict(method='parent_local_points_inverse_transpose_normals_orientation',
                changes=changes, max_world_vertex_error_m=max(
                    (r['max_world_vertex_error_m'] for r in changes), default=0.))


def restore_runtime_configuration(candidate):
    """Restore the accepted SDF256 configuration on rebuilt assets only."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from .native_articulation import configure_native_dynamic_collision
    from .source_geometry import mesh_digest

    stage = Usd.Stage.Open(candidate['generated_usd'])
    joints = {str(p.GetPath()): {
        a.GetName(): a.Get() for a in p.GetAttributes()
    } for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    audit = normalize_meshes(stage)
    cache = UsdGeom.XformCache()
    for row in candidate['assembly']['copied_geometry']:
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if prim.IsA(UsdGeom.Mesh):
            row['geometry_sha256'] = mesh_digest(prim)
            row['source_world_transform'] = np.asarray(cache.GetLocalToWorldTransform(prim)).tolist()
            if row['body'] != 'source_frame':
                prim.RemoveAppliedSchema('PhysxConvexDecompositionCollisionAPI')
                configure_native_dynamic_collision(prim, 'sdf')
    for path, attributes in joints.items():
        prim = stage.GetPrimAtPath(path)
        if any(prim.GetAttribute(name).Get() != value for name, value in attributes.items()):
            raise ValueError('normalization_changed_joint:' + path)
    stage.GetRootLayer().Save()
    candidate['binding']['dynamic_collision_backend'] = 'sdf'
    candidate['assembly']['dynamic_collision_policy'] = (
        'sdf_resolution256_original_triangles_static_frame_triangles')
    candidate['coordinate_normalization'] = dict(audit, joint_attributes_unchanged=True)
    return candidate
