"""Physics ownership and cloning for imported rooms, independent of task."""


def disable_zero_area_triangle_colliders(stage, scene_roots):
    """Remove empty or exactly zero-area triangle collision declarations.

    CAD can author three collinear vertices as an enabled triangle collider.
    PhysX cannot cook it. Keep the visible mesh and source assets unchanged;
    any positive-area triangle or malformed topology is left for normal
    physics validation. Rigid-body owners are retained, including dynamic
    owners. No geometric tolerance is used.
    """
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    templates, disabled = {}, []
    for root_path, asset_path in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if asset_path not in templates:
            candidates = []
            for prim in Usd.PrimRange(root):
                if (not prim.IsA(UsdGeom.Mesh)
                        or not prim.HasAPI(UsdPhysics.CollisionAPI)
                        or not prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                        or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != 'none'):
                    continue
                mesh = UsdGeom.Mesh(prim)
                if any(a.GetNumTimeSamples() for a in (
                        mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr())):
                    continue
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                if points.size == 0 and counts.size == 0 and indices.size == 0:
                    # An explicitly empty mesh has no collision surface, even
                    # when it belongs to a rigid body. Missing attributes are
                    # not empty arrays and remain subject to validation.
                    candidates.append(prim.GetPath().MakeRelativePath(root.GetPath()))
                    continue
                if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                        or not np.isfinite(points).all() or counts.ndim != 1 or not len(counts)
                        or not np.all(counts == 3) or indices.ndim != 1
                        or len(indices) != 3 * len(counts)
                        or not np.issubdtype(indices.dtype, np.integer)
                        or indices.min() < 0 or indices.max() >= len(points)):
                    continue
                triangles = points[indices.reshape(-1, 3)]
                if not np.any(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])):
                    candidates.append(prim.GetPath().MakeRelativePath(root.GetPath()))
            templates[asset_path] = candidates
        for relative in templates[asset_path]:
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(relative))
            if not prim or not prim.IsActive() or prim.IsInstanceProxy():
                continue
            # PhysX still cooks a CollisionAPI shape when collisionEnabled is
            # false. Remove the two declarations on this zero-surface prim so
            # there is no invalid shape to instantiate in the first place.
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
            disabled.append(str(prim.GetPath()))
    return disabled


def normalize_static_sdf_colliders(stage, scene_roots):
    """Use source triangles for static meshes before PhysX parses the room.

    Frozen mechanisms can retain their dynamic SDF approximation after their
    rigid-body owners are removed. Exact static triangle meshes avoid needless
    GPU SDF cooking. Every enabled rigid-body owner retains its authored shape.
    Points, topology, transforms, materials and collision enablement stay intact.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    templates, repaired = {}, []
    for root_path, asset_path in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if asset_path not in templates:
            templates[asset_path] = [
                prim.GetPath().MakeRelativePath(root.GetPath())
                for prim in Usd.PrimRange(root)
                if prim.IsA(UsdGeom.Mesh)
                and prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == 'sdf'
            ]
        for relative in templates[asset_path]:
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(relative))
            if not prim or not prim.IsActive() or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            owner = prim
            while owner and not owner.IsPseudoRoot():
                if (owner.HasAPI(UsdPhysics.RigidBodyAPI)
                        and UsdPhysics.RigidBodyAPI(owner).GetRigidBodyEnabledAttr().Get() is not False):
                    break
                owner = owner.GetParent()
            if owner and not owner.IsPseudoRoot():
                continue
            mesh = UsdPhysics.MeshCollisionAPI(prim)
            if mesh.GetApproximationAttr().Get() == 'sdf':
                mesh.GetApproximationAttr().Set('none')
                prim.RemoveAppliedSchema('PhysxSDFMeshCollisionAPI')
                repaired.append(str(prim.GetPath()))
    return repaired


def normalize_mirrored_cube_colliders(stage, scene_roots):
    """Remove unsupported Cube reflections while preserving its world point set.

    A cube is invariant under a local axis reflection. Prepending that
    reflection changes handedness without moving any of its occupied volume.
    Apply episode-local overrides only; referenced source files stay intact.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    templates, repaired = {}, []
    cache = UsdGeom.XformCache()
    reflection = Gf.Matrix4d(1.)
    reflection[0, 0] = -1.
    for root_path, asset_path in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if asset_path not in templates:
            templates[asset_path] = [
                prim.GetPath().MakeRelativePath(root.GetPath())
                for prim in Usd.PrimRange(root)
                if prim.IsA(UsdGeom.Cube) and prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
        for relative in templates[asset_path]:
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(relative))
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            if cache.GetLocalToWorldTransform(prim).GetDeterminant() < 0.:
                xform = UsdGeom.Xformable(prim)
                local = xform.GetLocalTransformation()
                xform.MakeMatrixXform().Set(reflection * local)
                cache.Clear()
                repaired.append(str(prim.GetPath()))
    return repaired


def disable_embedded_physics_scenes(stage, scene_roots):
    """Inspect each unique USD hierarchy once, then author only the necessary overrides."""
    from pxr import Usd, UsdPhysics

    relative_paths = {}
    disabled = 0
    for root_path, asset_path in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            raise RuntimeError(f"Missing imported scene root: {root_path}")
        if asset_path not in relative_paths:
            relative_paths[asset_path] = [
                prim.GetPath().MakeRelativePath(root.GetPath())
                for prim in Usd.PrimRange(root)
                if prim.IsA(UsdPhysics.Scene)
            ]
        for relative in relative_paths[asset_path]:
            stage.GetPrimAtPath(root.GetPath().AppendPath(relative)).SetActive(False)
            disabled += 1
    return disabled


def clone_preserving_asset_specs(stage, paths, clone, *, isolate_paths=()):
    """Preserve typed USD specs without serializing geometry through JSON.

    Isolated asset roots also mask children inherited from env0 that were not
    present in that episode. USD arrays, schemas and references retain types.
    """
    from pxr import Sdf, Usd

    paths = tuple(paths)
    before = {
        path: {prim.GetPath() for prim in Usd.PrimRange(stage.GetPrimAtPath(path))}
        for path in isolate_paths
    }
    layer = stage.GetRootLayer()
    saved = Sdf.Layer.CreateAnonymous("episode_assets.usda")
    with Sdf.ChangeBlock():
        for path in paths:
            Sdf.CreatePrimInLayer(saved, Sdf.Path(path).GetParentPath())
            if not Sdf.CopySpec(layer, path, saved, path):
                raise RuntimeError("Could not preserve native asset: " + path)
    result = clone()
    with Sdf.ChangeBlock():
        for path in paths:
            if not Sdf.CopySpec(saved, path, layer, path):
                raise RuntimeError("Could not restore native asset: " + path)
    extras = set()
    for path, expected in before.items():
        extras.update(prim.GetPath() for prim in Usd.PrimRange(stage.GetPrimAtPath(path))
                      if prim.GetPath() not in expected)
    with Sdf.ChangeBlock():
        for path in sorted(extras):
            Sdf.CreatePrimInLayer(layer, path).SetInfo("active", False)
    return result


def normalize_nested_kinematic_bodies(stage, scene_roots):
    """Merge unjointed background collider groups into their kinematic owner.

    Legacy room references can reintroduce a default dynamic RigidBodyAPI on
    a frame group below a kinematic body. PhysX rejects this nested ownership.
    Disable only that redundant body; leave colliders and all transforms intact.
    Registered mechanisms and explicitly jointed bodies are never rewritten.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    templates, repaired = {}, []
    for root_path, asset_path in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if root.GetCustomDataByKey('compiled_scene_mechanisms') != 'v1':
            continue
        if asset_path not in templates:
            protected = tuple(root_path + path for path in
                              root.GetCustomDataByKey('scene_mechanism_paths') or ())
            prims = list(Usd.PrimRange(root))
            jointed = {target for prim in prims if prim.IsA(UsdPhysics.Joint)
                       for side in ('physics:body0', 'physics:body1')
                       for target in prim.GetRelationship(side).GetTargets()}
            paths = []
            for prim in prims:
                path = prim.GetPath()
                if (any(str(path) == p or str(path).startswith(p + '/') for p in protected)
                        or path in jointed or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
                        or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                        or UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False):
                    continue
                owner = prim
                while owner and owner != root:
                    if UsdGeom.Xformable(owner) and UsdGeom.Xformable(owner).GetResetXformStack():
                        break
                    owner = owner.GetParent()
                    if (owner and owner.HasAPI(UsdPhysics.RigidBodyAPI)
                            and UsdPhysics.RigidBodyAPI(owner).GetRigidBodyEnabledAttr().Get() is not False):
                        if UsdPhysics.RigidBodyAPI(owner).GetKinematicEnabledAttr().Get() is True:
                            paths.append(path.MakeRelativePath(root.GetPath()))
                        break
            templates[asset_path] = paths
        for relative in templates[asset_path]:
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(relative))
            prim.RemoveAppliedSchema("PhysicsRigidBodyAPI")
            repaired.append(str(prim.GetPath()))
    return repaired
