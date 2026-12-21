"""Asset access adapters; opening policy must not branch on scene family."""
import math


def hinge_upper_limit_from_asset(stage,door_path):
    """Return the actual authored hinge limit in radians."""
    from pxr import Usd,UsdPhysics
    root=stage.GetPrimAtPath(door_path)
    joint=next((p for p in Usd.PrimRange(root) if p.GetName()=='hinge_joint'
                and p.IsA(UsdPhysics.RevoluteJoint)),None)
    if joint is None:
        raise ValueError(f'Missing hinge_joint below {door_path}')
    upper=UsdPhysics.RevoluteJoint(joint).GetUpperLimitAttr().Get()
    if upper is None or not math.isfinite(float(upper)):
        return math.inf
    if float(upper)<=0:
        raise ValueError(f'Opening requires a positive hinge upper limit: {door_path}')
    return math.radians(float(upper))


def opening_goal_from_asset(stage,door_path,desired_rad):
    """Requested joint angle capped by the asset's positive opening limit."""
    return min(desired_rad,hinge_upper_limit_from_asset(stage,door_path))
