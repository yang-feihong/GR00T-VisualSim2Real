"""Keep the complete open gripper above the support plane in side grasps."""
from functools import lru_cache
import math
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

SIDE_SUPPORT_MARGIN_M = .006


@lru_cache(maxsize=8)
def open_gripper_vertices(device, dtype):
    from pxr import Usd
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    from gr00t.rl.robot_control.geometry import _read_collider_points
    stage = Usd.Stage.Open(str(ROBOT_USD))
    clouds = []
    for name in ('link06', 'gripperMover'):
        body = next(p for p in stage.Traverse() if p.GetName() == name)
        geom = _read_collider_points(stage, body, ('/collisions/',))
        # Include every mesh triangle vertex, plus primitive extrema. Do not
        # reduce the hand to distal tips or an axis-aligned bounding box.
        points = torch.cat((torch.as_tensor(geom.points_body, device=device, dtype=dtype),
                            torch.as_tensor(geom.triangles_body, device=device, dtype=dtype).reshape(-1,3)))
        if name == 'link06':
            points = (points-points.new_tensor([.1,0,0])) @ points.new_tensor([[1,0,0],[0,0,1],[0,-1,0]])
        else:
            c,s = math.cos(math.pi/3),math.sin(math.pi/3)
            points = points @ points.new_tensor([[c,0,s],[0,1,0],[-s,0,c]])
        clouds.append(points)
    return torch.unique(torch.cat(clouds),dim=0)


def lowest_gripper_offset(orientations):
    vertices = open_gripper_vertices(str(orientations.device),orientations.dtype)
    # Dot each local collider vertex with world-up expressed in the tool frame.
    inv = orientations.clone();inv[...,1:] *= -1
    normal = _quat_rotate(inv,orientations.new_tensor([0,0,1]))
    return torch.einsum('...i,vi->...v',normal,vertices).amin(-1)
