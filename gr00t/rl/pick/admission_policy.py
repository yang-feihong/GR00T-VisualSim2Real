"""One physical initialization policy for external and basket picking."""

CONTACT_LIMIT_N = 20.0
SUPPORT_TOLERANCE_M = 0.02


def physical_checks(robot_stable, object_frames, distractor_frames, contact_force):
    return {
        "robot_stable_25_frames": robot_stable,
        "all_objects_stable_15_frames": (object_frames >= 15) & (distractor_frames >= 15),
        "no_unexpected_nonfoot_contact": contact_force < CONTACT_LIMIT_N,
    }
