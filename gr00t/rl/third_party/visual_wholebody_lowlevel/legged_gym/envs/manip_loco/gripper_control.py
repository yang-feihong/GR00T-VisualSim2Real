from __future__ import annotations

import torch

GRIPPER_MAX_SPEED_RAD_S = 1.0


def advance_gripper_actuator_targets(
    semantic_targets: torch.Tensor,
    actual_positions: torch.Tensor,
    actuator_targets: torch.Tensor,
    hold_active: torch.Tensor,
    finger_forces: torch.Tensor,
    *,
    contact_force_threshold: float = 1.0,
    bilateral_preload_rad: float = 0.0,
    bilateral_close_speed_rad_s: float = 0.0,
    contact_force_limit_n: float = 8.0,
    dt: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance physical jaw targets while preserving semantic commands.

    Angles increase from the fully-open position toward zero when closing.
    The returned tensors are new actuator state; ``semantic_targets`` is never
    modified or replaced with feedback-derived values. Only the low-level
    actuator reference is slew-limited; high-level commands can jump freely.
    """
    if semantic_targets.shape != actual_positions.shape:
        raise ValueError("semantic_targets and actual_positions must have equal shape")
    if actuator_targets.shape != semantic_targets.shape:
        raise ValueError("actuator_targets must match semantic_targets")
    if hold_active.shape != semantic_targets.shape[:1]:
        raise ValueError("hold_active must contain one value per environment")
    if finger_forces.shape != (semantic_targets.shape[0], 2):
        raise ValueError("finger_forces must have shape (num_envs, 2)")
    if dt <= 0:
        raise ValueError("gripper control dt must be positive")

    delta = semantic_targets - actuator_targets
    contacts = finger_forces >= contact_force_threshold
    bilateral = torch.all(contacts, dim=1)
    unilateral = torch.any(contacts, dim=1) & ~bilateral
    close_speed = torch.full_like(actuator_targets, GRIPPER_MAX_SPEED_RAD_S)
    close_speed = torch.where(unilateral[:, None], 0.5, close_speed)
    # Optional bounded preload: touching both pads must not freeze a weak grip
    # indefinitely. Retain the door/default contract when preload is disabled.
    preload_speed = torch.where(
        finger_forces.amax(dim=1) < contact_force_limit_n,
        bilateral_close_speed_rad_s, 0.0,
    )
    close_speed = torch.where(bilateral[:, None], preload_speed[:, None], close_speed)
    step = torch.maximum(
        torch.minimum(delta, close_speed * dt),
        torch.full_like(delta, -GRIPPER_MAX_SPEED_RAD_S * dt),
    )
    next_targets = actuator_targets + step
    if bilateral_preload_rad > 0:
        lead_limit = torch.maximum(actuator_targets, actual_positions + bilateral_preload_rad)
        next_targets = torch.where(bilateral[:, None] & (delta > 0),
                                   torch.minimum(next_targets, lead_limit), next_targets)
    next_hold = bilateral & torch.any(delta > 0, dim=1)
    return next_targets, next_hold
