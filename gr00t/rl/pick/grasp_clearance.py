"""Shared grasp-planning clearance for external and basket tasks."""

from gr00t.rl.robot_control.path_acceptance import lower_bound_path

GRASP_CLEARANCE_M = 0.006


def path_clearance_with_escape(gap, positions, active, *, allow_escape=None,
                               escape_distance_m=.03, orientations=None):
    """Accept inherited contact only while separating; restore the motion buffer."""
    return lower_bound_path(gap, GRASP_CLEARANCE_M, positions, active,
                            orientations=orientations, distance_m=escape_distance_m,
                            allow_escape=allow_escape)
