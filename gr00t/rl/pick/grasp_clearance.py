"""Shared grasp-planning clearance for external and basket tasks."""

from gr00t.rl.robot_control.path_acceptance import contact_departure

GRASP_CLEARANCE_M = 0.006


def path_clearance_with_escape(gap, positions, active, *, allow_escape=None,
                               dt=.02, sample_times_s=None, orientations=None):
    """Shared one-second initial-contact rule; the endpoint retains its buffer."""
    return contact_departure(gap, active, dt, sample_times_s=sample_times_s,
                             endpoint_clearance_m=GRASP_CLEARANCE_M,
                             allow_escape=allow_escape)
