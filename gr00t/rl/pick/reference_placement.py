"""Translate an open gripper's fingertip midpoint onto the target insertion line."""
from functools import lru_cache
import numpy as np
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.insertion import nominal_insertion_direction


@lru_cache(maxsize=1)
def _open_fingertips():
    """Same anatomical distal material points at closed and 60-degree aperture."""
    from pxr import Usd
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    from gr00t.rl.robot_control.geometry import ROBOT_COLLIDER_SPECS, _read_collider_points
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors
    from gr00t.rl.pick.collision import moving_jaw_in_wrist
    stage = Usd.Stage.Open(str(ROBOT_USD))
    offsets = _arm_offset_tensors(torch.float64, torch.device('cpu'))
    rotation = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]], dtype=torch.float64)
    tips = []
    for label in ('fixed_finger', 'moving_finger'):
        body_name, _, tokens = next(x for x in ROBOT_COLLIDER_SPECS if x[1] == label)
        body = next(x for x in stage.Traverse() if x.GetName() == body_name)
        geom = _read_collider_points(stage, body, tokens)
        raw = torch.from_numpy(np.unique(geom.triangles_body.reshape(-1, 3), axis=0)).double()
        closed = moving_jaw_in_wrist(raw, aperture_rad=0.) if label == 'moving_finger' else raw
        closed = (closed - offsets[7] - offsets[8]) @ rotation
        distal = raw[closed[:, 0] >= closed[:, 0].max() - 1e-5]
        opened = moving_jaw_in_wrist(distal) if label == 'moving_finger' else distal
        tips.append(((opened - offsets[7] - offsets[8]) @ rotation).mean(0))
    return torch.stack(tips)


@lru_cache(maxsize=1)
def _open_gripper_points():
    """Full fixed jaw/palm and open moving jaw, in the placement tool frame."""
    from gr00t.rl.pick.collision import ArmCollisionSamples
    model = ArmCollisionSamples.from_robot_usd(device='cpu')
    return torch.cat(model._gripper_local_surfaces(torch.zeros(1, 3))).double()


@lru_cache(maxsize=512)
def _volume_center(shape, data):
    from scipy.spatial import ConvexHull, QhullError
    vertices = np.frombuffer(data, dtype=np.float64).reshape(shape)
    # Zero-volume inputs have no volume centroid; retain their point mean.
    try:
        hull = ConvexHull(vertices)
    except QhullError:
        return vertices.mean(0)
    origin = vertices[hull.vertices].mean(0)
    triangles = vertices[hull.simplices]
    rel = triangles - origin
    volume = np.abs(np.einsum('ij,ij->i', rel[:, 0], np.cross(rel[:, 1], rel[:, 2]))) / 6
    return np.average((triangles.sum(1) + origin) / 4, axis=0, weights=volume)


def target_volume_centers(points, mask, object_state):
    """Cache local collision-hull centroids; rigid transforms stay on device."""
    arrays = points.detach().cpu().double().numpy()
    masks = mask.detach().cpu().numpy()
    centers = []
    for cloud, valid in zip(arrays, masks):
        vertices = np.ascontiguousarray(cloud[valid])
        if not len(vertices):
            raise ValueError('Reference centering requires a nonempty target collision hull')
        centers.append(_volume_center(vertices.shape, vertices.tobytes()))
    local = points.new_tensor(np.array(centers))
    return object_state[:, :3] + _quat_rotate(object_state[:, 3:7], local)


def center_reference_position(position, orientation, target_center):
    """Shift only along AF's component perpendicular to insertion.

    The plane passes through C and spans insertion d and AF. Translating by
    ((G-C) dot e)*e makes C-to-projected-G parallel to d, preserving axial
    distance, orientation, and the plane itself. Parallel AF/d needs no shift.
    Supports any batch shape, with a target center broadcastable to position.
    """
    tips = _open_fingertips().to(position)
    direction = nominal_insertion_direction(orientation.reshape(-1, 4)).reshape_as(position)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    af = _quat_rotate(orientation, tips[1] - tips[0])
    transverse = af - (af * direction).sum(-1, keepdim=True) * direction
    transverse = transverse / transverse.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    c = position + _quat_rotate(orientation, tips.mean(0))
    shift = ((target_center - c) * transverse).sum(-1, keepdim=True) * transverse
    return position + shift, shift
