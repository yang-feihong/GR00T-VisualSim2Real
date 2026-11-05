"""Pick-only rendering setup and deterministic diagnostic viewpoints."""

from functools import lru_cache

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate

DIAGNOSTIC_VIEWS = (
    "robot_top_diagnostic",
    "object_side_diagnostic",
    "object_top_diagnostic",
    "robot_rear_diagnostic",
)


def hide_auxiliary_ground_mesh(stage, terrain_prim_path):
    from pxr import UsdGeom

    path = f"{terrain_prim_path}/terrain/Environment/Geometry"
    mesh = stage.GetPrimAtPath(path)
    if not mesh.IsValid() or not mesh.IsA(UsdGeom.Mesh):
        raise RuntimeError(f"Expected auxiliary ground visual mesh at {path}")
    # Only the render mesh is hidden; the sibling GroundPlane collider stays intact.
    UsdGeom.Imageable(mesh).MakeInvisible()


@lru_cache(maxsize=8)
def basket_camera_center_local(usd_path):
    """Uniform-density geometric centroid of the basket walls and floor."""
    from gr00t.rl.pick.basket import BasketGeometry

    basket = BasketGeometry.from_robot_usd(usd_path, device="cpu")
    boxes = basket.boxes[[n.startswith("back_box_") for n in basket.names]]
    edges = torch.stack(
        (boxes[:, 4] - boxes[:, 0], boxes[:, 2] - boxes[:, 0], boxes[:, 1] - boxes[:, 0]), -1
    )
    volumes = torch.linalg.det(edges).abs()
    center = (boxes.mean(1) * volumes[:, None]).sum(0) / volumes.sum()
    return tuple(center.tolist())


def diagnostic_view_label(name, task_kind):
    labels = {
        "pick_external": {
            "robot_rear_diagnostic": "robot_side_arm_mount",
            "robot_top_diagnostic": "robot_top_arm_mount",
            "object_side_diagnostic": "object_side_close",
            "object_top_diagnostic": "object_top_close",
        },
        "pick_basket": {
            "robot_rear_diagnostic": "basket_side",
            "robot_top_diagnostic": "basket_top",
            "object_side_diagnostic": "basket_side_upper",
            "object_top_diagnostic": "basket_rear_upper",
        },
    }
    return labels.get(task_kind, {}).get(name, name)


def diagnostic_pose(
    name, root, item, *, task_kind="pick_external", arm_mount_local=None, basket_center_local=None
):
    """World-convention camera pose, centered on the task's physical subject."""
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD, read_arm_mount

    w, x, y, z = root[3:7]
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    forward = torch.stack((yaw.cos(), yaw.sin(), yaw.new_zeros(())))
    up = root.new_tensor([0, 0, 1])
    lateral = torch.cross(up, forward, dim=0)
    if task_kind == "pick_basket":
        offset = (
            basket_center_local
            if basket_center_local is not None
            else basket_camera_center_local(str(ROBOT_USD))
        )
    elif task_kind == "pick_external":
        offset = arm_mount_local if arm_mount_local is not None else read_arm_mount()[0]
    else:
        raise ValueError(f"Unknown pick camera task: {task_kind}")
    center = root[:3] + _quat_rotate(root[3:7], root.new_tensor(offset))
    if name == "robot_top_diagnostic":
        target = center
        eye = target + 1.2 * up
    elif name == "robot_rear_diagnostic":
        target = center
        eye = target + 1.0 * lateral
    elif task_kind == "pick_basket" and name == "object_side_diagnostic":
        target = center
        eye = target + 0.52 * lateral + 0.60 * up
    elif task_kind == "pick_basket" and name == "object_top_diagnostic":
        target = center
        eye = target - 0.52 * forward + 0.60 * up
    elif name == "object_top_diagnostic":
        target = item[:3]
        eye = target + 0.75 * up
    elif name == "object_side_diagnostic":
        target = item[:3]
        toward_robot = root[:3] - target
        toward_robot = toward_robot.clone()
        toward_robot[2] = 0
        toward_robot = toward_robot / toward_robot.norm().clamp_min(1e-6)
        item_lateral = torch.cross(up, toward_robot, dim=0)
        eye = target + 0.40 * toward_robot + 0.28 * item_lateral + 0.16 * up
    else:
        raise ValueError(f"Unknown pick diagnostic camera: {name}")
    direction = target - eye
    horizontal = direction[:2].norm()
    heading = torch.where(horizontal > 1e-6, torch.atan2(direction[1], direction[0]), yaw)
    pitch = torch.atan2(-direction[2], horizontal)
    cy, sy = (heading / 2).cos(), (heading / 2).sin()
    cp, sp = (pitch / 2).cos(), (pitch / 2).sin()
    orientation = torch.stack((cy * cp, -sy * sp, cy * sp, sy * cp))
    return eye, orientation
