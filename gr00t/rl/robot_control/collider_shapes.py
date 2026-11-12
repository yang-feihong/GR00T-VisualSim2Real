"""USD physical collider corners."""
import numpy as np

def collider_local_corners(prim):
    """Use physical shape dimensions, not visibility/purpose or authored extent.

    The robot's box extents already contain dimensions that are also present
    in Xform scale. BBoxCache therefore double-scales them; PhysX uses size.
    """
    from pxr import Gf, Usd, UsdGeom

    if prim.IsA(UsdGeom.Xform):
        transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        inverse = transforms.GetLocalToWorldTransform(prim).GetInverse()
        points = []
        for child in prim.GetChildren():
            if not child.IsA(UsdGeom.Xformable):
                continue
            transform = transforms.GetLocalToWorldTransform(child) * inverse
            points.extend(
                transform.Transform(Gf.Vec3d(*point))
                for point in collider_local_corners(child).tolist()
            )
        if not points:
            raise RuntimeError(f"Empty collision hierarchy: {prim.GetPath()}")
        return np.asarray(points)

    if prim.IsA(UsdGeom.Mesh):
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        if not points.size:
            raise RuntimeError(f"Empty collision mesh: {prim.GetPath()}")
        lower, upper = points.min(axis=0), points.max(axis=0)
    else:
        if prim.IsA(UsdGeom.Cube):
            half = np.full(3, float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2.0)
        elif prim.IsA(UsdGeom.Sphere):
            half = np.full(3, float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()))
        else:
            shape_type = next(
                (cls for cls in (UsdGeom.Capsule, UsdGeom.Cylinder, UsdGeom.Cone) if prim.IsA(cls)),
                None,
            )
            if shape_type is None:
                raise RuntimeError(
                    f"Unsupported robot collider: {prim.GetPath()} ({prim.GetTypeName()})"
                )
            shape = shape_type(prim)
            radius = float(shape.GetRadiusAttr().Get())
            half = np.full(3, radius)
            axis = {"X": 0, "Y": 1, "Z": 2}[str(shape.GetAxisAttr().Get()).upper()]
            half[axis] = float(shape.GetHeightAttr().Get()) / 2.0
            if shape_type is UsdGeom.Capsule:
                half[axis] += radius
        lower, upper = -half, half
    return np.asarray(
        [
            [x, y, z]
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
            for z in (lower[2], upper[2])
        ]
    )
