"""Choose a reachable staging position before constructing the transit route."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.pose_planning import PLANNING_POSITION_TOLERANCE_M, solve_pose_grid
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M


def reachable_pregrasp_position(state, nominal, orientation, limits, collision, geometry):
    """Raise/withdraw the staging pose; never change the prescribed grasp axes.

    Pregrasp has room to move before insertion is calculated. Search that room
    jointly on the GPU instead of rejecting the first unreachable staging pose.
    """
    up, back, shift = torch.meshgrid(
        nominal.new_tensor([0, .03, .06, .10, .15, .20]),
        nominal.new_tensor([0, .02, .04, .08]), torch.arange(9, device=nominal.device, dtype=nominal.dtype),
        indexing="ij",
    )
    up, back, shift = up.flatten(), back.flatten(), shift.flatten()
    axis = _quat_rotate(orientation, nominal.new_tensor([1, 0, 0]))
    candidates = nominal[:, None] - back[None, :, None] * axis[:, None]
    candidates[..., 2] += up
    toward = state["root_states"][:, :2] - nominal[:, :2]
    toward = toward / toward.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    lateral = torch.stack((-toward[:, 1], toward[:, 0]), -1)
    offsets = nominal.new_tensor([[0, 0], [.06, 0], [.12, 0], [-.06, 0], [-.12, 0],
                                  [0, .06], [0, -.06], [0, .12], [0, -.12]])[shift.long()]
    candidates[..., :2] += (offsets[None, :, :1] * toward[:, None]
                            + offsets[None, :, 1:] * lateral[:, None])
    q = orientation[:, None].expand(-1, len(up), -1)
    result = solve_pose_grid(
        candidates.double(), q.double(), state["root_states"].double(),
        state["arm_joint_positions"].double(), limits.double()
    )
    error = result.position_error.norm(dim=-1)
    angle = result.orientation_error.norm(dim=-1)
    joints = result.arm_joint_positions
    margin = torch.minimum(joints - limits[:, 0], limits[:, 1] - joints).amin(-1)
    clearance = collision.gripper_clearance(
        geometry, candidates, q, maximum_distance_m=GRASP_CLEARANCE_M + .0001
    )
    feasible = ((error <= PLANNING_POSITION_TOLERANCE_M) & (angle <= 1e-4) & (margin >= 0)
                & (clearance >= GRASP_CLEARANCE_M))
    # Prefer a small staging adjustment and avoid a solution pinned to a stop.
    distance = (candidates - nominal[:, None]).norm(dim=-1)
    cost = distance + (0.035 - margin).clamp_min(0)
    selected = cost.masked_fill(~feasible, torch.inf).argmin(-1)
    found = feasible.any(-1)
    rows = torch.arange(len(nominal), device=nominal.device)
    chosen = candidates[rows, selected]
    chosen = torch.where(found[:, None], chosen, nominal)
    return chosen, {
        "nominal_pregrasp_position_world_m": nominal,
        "pregrasp_position_search_found": found,
        "pregrasp_position_adjustment_m": chosen - nominal,
        "pregrasp_candidate_reachable": feasible,
        "pregrasp_candidate_position_error_m": error,
        "pregrasp_candidate_joint_margin_rad": margin,
        "pregrasp_selected_candidate": torch.where(found, selected, -1),
        "candidate_positions": candidates,
        "candidate_cost": cost.masked_fill(~feasible, torch.inf),
    }
