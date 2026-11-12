"""Physical fixed-jaw collider geometry in the tool frame."""

import torch


def fixed_jaw_surface(collision, reference):
    """Load the deployed fixed-finger collider surface."""
    if hasattr(collision, "_fixed_jaw_surface"):
        return collision._fixed_jaw_surface
    from pxr import Usd
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    from gr00t.rl.robot_control.geometry import _read_collider_points, ROBOT_COLLIDER_SPECS
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors

    stage = Usd.Stage.Open(str(ROBOT_USD))
    body = next(p for p in stage.Traverse() if p.GetName() == "link06")
    tokens = next(tokens for _, name, tokens in ROBOT_COLLIDER_SPECS if name == "fixed_finger")
    offsets = _arm_offset_tensors(reference.dtype, reference.device)
    shift = offsets[7] + offsets[8]
    rotation = reference.new_tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    geom = _read_collider_points(stage, body, tokens)
    points = reference.new_tensor(geom.points_body)
    collision._fixed_jaw_surface = torch.unique((points - shift) @ rotation, dim=0)
    return collision._fixed_jaw_surface
