"""Physical fixed-jaw collider geometry in the tool frame."""

import torch


def fixed_jaw_surface(collision, reference):
    """Load the deployed fixed-finger collider surface."""
    if hasattr(collision, "_fixed_jaw_surface"):
        return collision._fixed_jaw_surface
    from gr00t.rl.robot_control.geometry import read_gripper_colliders
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors

    offsets = _arm_offset_tensors(reference.dtype, reference.device)
    shift = offsets[7] + offsets[8]
    rotation = reference.new_tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    geom = read_gripper_colliders(scopes=("fixed_finger",))["fixed_finger"]
    points = reference.new_tensor(geom.points_body)
    collision._fixed_jaw_surface = torch.unique((points - shift) @ rotation, dim=0)
    return collision._fixed_jaw_surface
