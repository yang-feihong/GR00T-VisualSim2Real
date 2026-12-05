"""Handle wrist branches expressed in the robot-facing door frame."""

import numpy as np

from gr00t.rl.auto_open.geometry import _matrix_to_quat_np


def handle_grasp_candidates(door_normal, handle_axis_world, hinge_direction_world):
    """Return wrist candidates and the branch selected by the hinge side.

    The normal points toward the robot. Canonicalize the unoriented handle
    axis toward the robot's left, so right/left branch numbers retain their
    meaning on either side of the door and under asset-axis sign changes.
    """
    normal = np.array(door_normal, dtype=np.float64, copy=True)
    normal /= max(float(np.linalg.norm(normal)), 1.e-8)
    forward = -normal
    viewer_right = np.cross(forward, [0., 0., 1.])
    viewer_right /= max(float(np.linalg.norm(viewer_right)), 1.e-8)
    axis = np.array(handle_axis_world, dtype=np.float64, copy=True)
    axis -= forward * float(np.dot(axis, forward))
    axis /= max(float(np.linalg.norm(axis)), 1.e-8)
    if float(np.dot(axis, -viewer_right)) < 0.:
        axis = -axis

    candidates = tuple(
        _matrix_to_quat_np(np.column_stack((forward, joint_axis, np.cross(forward, joint_axis))))
        for joint_axis in (-axis, axis)
    )
    hinge_direction = np.array(hinge_direction_world, dtype=np.float64, copy=True)
    hinge_direction -= float(np.dot(hinge_direction, normal)) * normal
    hinge_direction[2] = 0.
    hinge_direction /= max(float(np.linalg.norm(hinge_direction)), 1.e-8)
    selected = int(float(np.dot(hinge_direction, viewer_right)) > 0.)
    return candidates, selected, axis, hinge_direction
