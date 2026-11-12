"""Cached robot collision envelopes."""
from functools import lru_cache

@lru_cache(maxsize=4)
def _asset_envelopes(path):
    """Read static collision envelopes once, never per environment or frame."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from gr00t.rl.robot_control.collider_shapes import collider_local_corners

    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    names = [f"link{i:02d}" for i in range(7)] + ["gripperMover"]
    bounds = []
    for name in names:
        body = next(p for p in stage.Traverse() if p.GetName() == name)
        inverse = cache.GetLocalToWorldTransform(body).GetInverse()
        points = []
        for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if (
                not p.HasAPI(UsdPhysics.CollisionAPI)
                or p.GetAttribute("physics:collisionEnabled").Get() is False
            ):
                continue
            xf = cache.GetLocalToWorldTransform(p) * inverse
            # Bounding boxes enclose meshes and capsules, not only their axes.
            points.extend(xf.Transform(Gf.Vec3d(*v)) for v in collider_local_corners(p))
        if not points:
            bounds.append(np.zeros((2, 3)))
        else:
            points = np.asarray(points)
            bounds.append(np.stack((points.min(0), points.max(0))))
    joint = next(p for p in stage.Traverse() if p.GetName() == "jointGripper")
    frames = []
    for side in (0, 1):
        q = joint.GetAttribute(f"physics:localRot{side}").Get()
        frame = Gf.Matrix4d(1.0)
        frame.SetRotate(Gf.Quatd(q))
        frame.SetTranslateOnly(Gf.Vec3d(joint.GetAttribute(f"physics:localPos{side}").Get()))
        frames.append(np.asarray(frame).T)
    return (
        np.asarray(bounds),
        frames[0],
        np.linalg.inv(frames[1]),
        "XYZ".index(joint.GetAttribute("physics:axis").Get()),
    )
