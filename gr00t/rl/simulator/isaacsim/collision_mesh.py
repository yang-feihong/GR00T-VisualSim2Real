"""Read immutable indexed collision surfaces without task-specific sampling."""
import hashlib
import numpy as np


def enabled_collision_meshes(stage, *, omit_ground_paths=False, root=None):
    from pxr import Usd, UsdGeom, UsdPhysics
    from .scene_semantics import is_walkable_ground_path

    for prim in Usd.PrimRange(stage.GetPseudoRoot() if root is None else root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if omit_ground_paths and is_walkable_ground_path(str(prim.GetPath())):
            continue
        collider = prim
        while collider and not collider.HasAPI(UsdPhysics.CollisionAPI):
            collider = collider.GetParent()
        if collider and UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is not False:
            yield prim


def relative_transform(prim, transforms, ancestor):
    """Compose below an ancestor without subtracting two translated world poses.

    Reset stacks are world-authored: their position relative to the ancestor
    really does change when that ancestor moves, so retain the full USD rule.
    """
    if not prim.GetPath().HasPrefix(ancestor.GetPath()):
        return (transforms.GetLocalToWorldTransform(prim)
                * transforms.GetLocalToWorldTransform(ancestor).GetInverse())
    matrix, resets = transforms.ComputeRelativeTransform(prim, ancestor)
    if resets:
        matrix = (transforms.GetLocalToWorldTransform(prim)
                  * transforms.GetLocalToWorldTransform(ancestor).GetInverse())
    return matrix


def indexed_relative_mesh(prim, transforms, ancestor):
    """Indexed surfaces in an ancestor frame, independent of env placement."""
    return _indexed_mesh(prim, relative_transform(prim, transforms, ancestor))


def indexed_world_mesh(prim, transforms):
    """Retain source vertices and triangle indices, never expand every vertex."""
    return _indexed_mesh(prim, transforms.GetLocalToWorldTransform(prim))


def _indexed_mesh(prim, transform):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    if not len(points):
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)
    matrix = np.asarray(transform)
    points = points @ matrix[:3, :3] + matrix[3, :3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    starts = np.cumsum(counts) - counts
    faces = []
    # Keep the existing grasp fan order, including mixed polygon sizes.
    for size in np.unique(counts):
        selected = starts[counts == size]
        for corner in range(1, int(size) - 1):
            faces.append(indices[selected[:, None] + np.array([0, corner, corner + 1])])
    return points, np.concatenate(faces) if faces else np.empty((0, 3), dtype=np.int32)


def mesh_surface_identity(prim, transforms):
    """Conservative identity: authored geometry stacks plus its effective pose.

    Different point/index opinions never share even if they happen to contain
    equal arrays. Equivalent source references do share across local overlays.
    This identifies query surfaces; it does not assert matching PhysX materials.
    """
    from pxr import Usd, UsdGeom

    mesh = UsdGeom.Mesh(prim)
    properties = []
    for attr in (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr()):
        properties.append([(spec.layer.identifier, str(spec.path))
                           for spec in attr.GetPropertyStack(Usd.TimeCode.Default())])
    identity = (properties, str(transforms.GetLocalToWorldTransform(prim)))
    return hashlib.sha256(repr(identity).encode()).hexdigest()
