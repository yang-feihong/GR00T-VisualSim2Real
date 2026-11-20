"""Asset access adapters; opening policy must not branch on scene family."""
import math
import torch


class InfiniteFloorSupport:
    """Doorman's authored infinite ground plane has support at every finite XY."""
    def prepare(self,rows):
        pass

    def __call__(self,rows,corners):
        return torch.isfinite(corners).all(dim=(-1,-2,-3))


def floor_support_from_env(env):
    records=getattr(env,'vlnverse_doorways',None)
    if records is not None:
        from gr00t.rl.vlnverse_doors.room_geometry import NativeFloorSupport
        return NativeFloorSupport(records,env.scene.env_origins,env.device)
    return InfiniteFloorSupport()


def opening_goal_from_asset(stage,door_path,desired_rad):
    """One target rule for both assets: requested angle capped by hinge limits.

    Joint coordinates open positively for both adapters; world-axis sign only
    changes the spatial arc. Catalog sampling recommendations are not controls.
    """
    from pxr import Usd,UsdPhysics
    root=stage.GetPrimAtPath(door_path)
    joint=next((p for p in Usd.PrimRange(root) if p.GetName()=='hinge_joint'
                and p.IsA(UsdPhysics.RevoluteJoint)),None)
    if joint is None:
        raise ValueError(f'Missing hinge_joint below {door_path}')
    upper=UsdPhysics.RevoluteJoint(joint).GetUpperLimitAttr().Get()
    if upper is None or not math.isfinite(float(upper)):
        return desired_rad
    if float(upper)<=0:
        raise ValueError(f'Opening requires a positive hinge upper limit: {door_path}')
    return min(desired_rad,math.radians(float(upper)))
