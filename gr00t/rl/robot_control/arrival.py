"""Task-configured hysteretic arrival controller."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class BaseArrivalProfile:
    """Stage-owned thresholds for the shared hysteretic arrival controller."""

    inner_distance_m: float
    outer_distance_m: float
    inner_yaw_rad: float
    outer_yaw_rad: float
    settle_frames: int
    max_linear_speed_m_s: float
    max_angular_speed_rad_s: float

    def __post_init__(self):
        if self.inner_distance_m > self.outer_distance_m:
            raise ValueError("inner distance must not exceed outer distance")
        if self.inner_yaw_rad > self.outer_yaw_rad:
            raise ValueError("inner yaw must not exceed outer yaw")
        if self.settle_frames <= 0:
            raise ValueError("settle_frames must be positive")
        if self.max_linear_speed_m_s <= 0.0:
            raise ValueError("maximum linear speed must be positive")
        if self.max_angular_speed_rad_s <= 0.0:
            raise ValueError("maximum angular speed must be positive")


def update_base_target_arrival(
    confirmed,
    settle_steps,
    inside_inner,
    inside_outer,
    *,
    required_settle_frames,
):
    """Advance a zero-command arrival window with inner/outer hysteresis.

    Entering the inner region starts dispatching exact zero commands.  During
    that braking window the state may drift into the outer region without
    restarting motion.  Leaving the outer region cancels the window.
    """
    device = confirmed.device
    was_confirmed = torch.as_tensor(confirmed, device=device, dtype=torch.bool)
    steps = torch.as_tensor(settle_steps, device=device)
    required = torch.as_tensor(required_settle_frames, device=device, dtype=steps.dtype)
    inner = torch.as_tensor(inside_inner, device=device, dtype=torch.bool)
    outer = torch.as_tensor(inside_outer, device=device, dtype=torch.bool)
    settling = steps > 0
    zero_command = torch.where(was_confirmed | settling, outer, inner)
    next_steps = torch.where(
        zero_command,
        torch.minimum(
            steps + 1,
            torch.ones_like(steps) * required,
        ),
        torch.zeros_like(steps),
    )
    next_confirmed = (was_confirmed & outer) | (~was_confirmed & (next_steps >= required))
    return next_confirmed, next_steps, zero_command
