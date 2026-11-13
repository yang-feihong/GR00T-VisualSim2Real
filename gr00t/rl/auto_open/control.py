"""Arrival configuration, episode initialization and passive audit helpers."""

from gr00t.rl.robot_control.arrival import BaseArrivalProfile

import math

import numpy as np
import torch

from gr00t.rl.robot_control.geometry import _quat_rotate_np
from gr00t.rl.robot_control.utils import as_numpy as _as_np

ROBOT_TRUNK_REAR_X = -0.284
THROUGH_TAIL_TARGET_DISTANCE = 1.0
THROUGH_TARGET_LEAD_DISTANCE = 0.05
THROUGH_TAIL_RELEASE_DISTANCE = 0.95


# These values are deliberately centralized and stage-specific.  The controller
# architecture does not depend on them, so they can be tuned without changing
# stage logic.
APPROACH_ARRIVAL = BaseArrivalProfile(0.02, 0.10, 0.05, 0.15, 25, 0.02, 0.05)
ALIGN_PANEL_ARRIVAL = BaseArrivalProfile(0.02, 0.10, 0.05, 0.15, 25, 0.02, 0.05)

# Distance used by traversal progress/stall diagnostics, not arrival tolerance.
BASE_STATION_TOLERANCE_M = 0.12

def approach_targets_gpu(state, nominal_xy, normal_xy, seeds, bounds, *, hinge_xy=None, attempt=0,
                         heading_delta=None):
    """Sample base goals, compensating heading along the door normal.

    With a hinge, lateral bounds apply to actual base translation; compensation
    cannot enlarge them. All calculations remain on the state device.
    """
    from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    nominal_yaw = torch.atan2(-normal_xy[:, 1], -normal_xy[:, 0])
    uniform = episode_uniform(seeds, 0x41505052 + attempt*104729, 1, lanes=3)[:, 0]
    delta = (2.0 * uniform - 1.0) * bounds
    if heading_delta is not None:
        delta[:,2] = heading_delta
    # The door normal points toward the robot: only enlarge the approach distance.
    delta[:, 0] = uniform[:, 0] * bounds[:, 0]
    normal_xy = torch.nn.functional.normalize(normal_xy, dim=-1)
    tangent = torch.stack((-normal_xy[:, 1], normal_xy[:, 0]), dim=-1)
    if hinge_xy is not None:
        hinge_sign = torch.where(((hinge_xy-nominal_xy)*tangent).sum(-1) >= 0, 1., -1.)
        # Uniform over [-opposite_bound, +20cm] in the hinge-directed frame.
        delta[:, 1] = hinge_sign * (-bounds[:, 1] + uniform[:, 1]*(bounds[:, 1]+.20))
    translation = delta[:, :1] * normal_xy + delta[:, 1:2] * tangent
    yaw = nominal_yaw + delta[:, 2]
    roots = state["root_states"]
    offset = state["ee_pos"][:, :2] - roots[:, :2]

    def rotate(vector, angle):
        c, s = angle.cos(), angle.sin()
        x, y = vector.unbind(-1)
        return torch.stack((c * x - s * y, s * x + c * y), dim=-1)

    nominal_offset = rotate(offset, nominal_yaw - _yaw_from_wxyz(roots[:, 3:7]))
    rotated_offset = rotate(nominal_offset, delta[:, 2])
    compensation = nominal_offset - rotated_offset
    if hinge_xy is not None:
        # The requested 20cm/3cm limits constrain the actual base position.
        # Yaw compensation must not silently add another lateral displacement.
        compensation -= (compensation*tangent).sum(-1)[:,None]*tangent
    xy = nominal_xy + translation + compensation
    return xy, yaw, nominal_yaw, {
        "semantic_delta": delta,
        "world_position_delta_m": translation + compensation,
        "pivot_world_xy_m": xy + rotated_offset,
    }


def through_forward_targets_gpu(nominal_xy, forward_xy, seeds, bounds):
    """Sample an episode-scoped nonnegative extension along the traversal line."""
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    delta = episode_uniform(seeds, 0x54485255, 1, lanes=1)[:, 0, 0] * bounds
    return nominal_xy + delta[:, None] * forward_xy, delta


def release_handle_target_gpu(current, preclose_height, hinge_xy, frame_xy, forward_xy, offset):
    """Use the hinge side seen along the robot's approach, independent of world yaw."""
    left = torch.stack((-forward_xy[:, 1], forward_xy[:, 0]), -1)
    hinge_left = ((hinge_xy - frame_xy) * left).sum(-1) > 0.0
    target = current.clone()
    target[:, 2] = preclose_height + torch.where(hinge_left, offset, -offset)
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
