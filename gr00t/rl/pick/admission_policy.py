"""One physical initialization policy for external and basket picking."""

from gr00t.rl.robot_control.initialization_safety import INITIALIZATION_CONTACT_LIMIT_N as CONTACT_LIMIT_N
SUPPORT_TOLERANCE_M = 0.02


def same_support_instance(actual_ids, expected_ids, actual_labels, expected_labels,
                          actual_hits, expected_hits, actual_normals, expected_normals):
    """Preserve furniture identity while treating overlapping floors as one support."""
    import torch
    from gr00t.rl.scene.support_surfaces import upward_support

    actual_labels = torch.where(
        (actual_labels == 5) & (actual_hits[..., 2] < 0.12), 0, actual_labels
    )
    expected_labels = torch.where(
        (expected_labels == 5) & (expected_hits[..., 2] < 0.12), 0, expected_labels
    )
    same_floor = ((actual_labels == 0) & (expected_labels == 0)
                  & ((actual_hits[..., 2] - expected_hits[..., 2]).abs() < SUPPORT_TOLERANCE_M))
    return (
        ((actual_ids == expected_ids) | same_floor)
        & (actual_ids >= 0) & (expected_ids >= 0)
        & upward_support(actual_normals) & upward_support(expected_normals)
    )


def physical_checks(robot_stable, object_frames, distractor_frames, contact_force):
    return {
        "robot_initialization_stable": robot_stable,
        "all_objects_stable_15_frames": (object_frames >= 15) & (distractor_frames >= 15),
        "no_unexpected_nonfoot_contact": contact_force < CONTACT_LIMIT_N,
    }
