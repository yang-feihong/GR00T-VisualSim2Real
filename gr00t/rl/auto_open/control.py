"""Arrival configuration, episode initialization and passive audit helpers."""

from gr00t.rl.robot_control.arrival import BaseArrivalProfile

import math

import numpy as np

from gr00t.rl.robot_control.geometry import _quat_rotate_np
from gr00t.rl.robot_control.utils import as_numpy as _as_np

ROBOT_TRUNK_REAR_X = -0.284
THROUGH_TAIL_TARGET_DISTANCE = 1.0
THROUGH_TARGET_LEAD_DISTANCE = 0.05


# These values are deliberately centralized and stage-specific.  The controller
# architecture does not depend on them, so they can be tuned without changing
# stage logic.
APPROACH_ARRIVAL = BaseArrivalProfile(0.02, 0.10, 0.05, 0.15, 25, 0.02, 0.05)
# A held wall-follow endpoint can retain a few centimetres of gait tracking
# error. Stop inside3cm, then apply the unchanged physical clearance gate.
FOLLOW_WALL_ARRIVAL = BaseArrivalProfile(0.03, 0.10, 0.05, 0.15, 25, 0.02, 0.05)
ALIGN_PANEL_ARRIVAL = BaseArrivalProfile(0.02, 0.10, 0.05, 0.15, 25, 0.02, 0.05)

# Distance used by traversal progress/stall diagnostics, not arrival tolerance.
BASE_STATION_TOLERANCE_M = 0.12



def through_forward_targets_gpu(nominal_xy, forward_xy, seeds, bounds):
    """Sample an episode-scoped nonnegative extension along the traversal line."""
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    delta = episode_uniform(seeds, 0x54485255, 1, lanes=1)[:, 0, 0] * bounds
    return nominal_xy + delta[:, None] * forward_xy, delta


def release_handle_target_gpu(current, handle_z_bounds, open_tip_offsets_world):
    """Center the handle's height interval between the open distal jaw caps.

    Tip offsets include each cap's thickness and the current EE orientation.
    Only world z changes; XY and the caller's orientation remain fixed.
    """
    tip_z = open_tip_offsets_world[..., 2]
    lower_inner = tip_z.amax(dim=-1).amin(dim=-1)
    upper_inner = tip_z.amin(dim=-1).amax(dim=-1)
    target = current.clone()
    target[:, 2] = handle_z_bounds.mean(dim=-1) - (lower_inner + upper_inner) / 2
    return target


def _quat_distance(q0, q1):
    q0 = np.asarray(q0, dtype=np.float32)
    q1 = np.asarray(q1, dtype=np.float32)
    q0 /= max(float(np.linalg.norm(q0)), 1e-8)
    q1 /= max(float(np.linalg.norm(q1)), 1e-8)
    return 2.0 * math.acos(float(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0)))


def _through_tail_clearance(self, state):
    """Signed distance from the trunk rear edge to the door-frame plane."""
    base = _as_np(state["root_states"])[0]
    rear_offset_world = _quat_rotate_np(
        base[3:7],
        np.array([ROBOT_TRUNK_REAR_X, 0.0, 0.0], dtype=np.float32),
    )
    tail_xy = base[:2] + rear_offset_world[:2]
    return float(
        np.dot(
            tail_xy - self.initial_door_root[:2],
            self.door_forward[:2],
        )
    )


def _effective_grasp_target(self, grasp_center, ee_quat=None):
    target = np.asarray(grasp_center, dtype=np.float32).copy()
    if ee_quat is None:
        offset_world = getattr(self, "grasp_ee_offset_world", np.zeros(3, dtype=np.float32))
    else:
        offset_world = _quat_rotate_np(ee_quat, self.grasp_ee_offset_local)
    target -= offset_world
    return target
