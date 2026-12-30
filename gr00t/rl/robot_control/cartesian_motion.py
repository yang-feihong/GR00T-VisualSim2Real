"""Shared GPU feedback between physical Cartesian references and commands."""

import math
from dataclasses import dataclass

import torch

from gr00t.rl.robot_control.motion_math import _quat_distance
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

BLOCKED_MOTION_WINDOW_S = 1.5
BLOCKED_MOTION_MIN_PROGRESS_M = 0.003


@dataclass(frozen=True)
class CartesianFeedbackConfig:
    """Task-independent correction dynamics, in metres and seconds."""

    proportional_gain: float = 0.0
    integral_gain: float = 1.5
    error_filter_s: float = 0.02
    correction_speed_m_s: float = 0.02
    correction_limit_m: float = 0.12
    anti_windup_s: float = 0.2
    deadband_m: float = 0.0005
    velocity_feedforward_s: float = 0.0
    velocity_filter_s: float = 0.06
    proportional_deadband_m: float = 0.0
    derivative_gain_s: float = 0.0
    derivative_filter_s: float = 0.06
    derivative_limit_m: float = 0.01

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("correction_speed_m_s", "correction_limit_m", "anti_windup_s",
                     "derivative_limit_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

def proportional_correction(error, gain, deadband_m):
    """Continuous radial dead zone for the optional proportional response.

    Small filtered residuals get no additional proportional amplification.
    This changes only the position-input correction, never reference timing.
    A zero dead zone preserves the established proportional arithmetic.
    """
    if deadband_m == 0:
        return gain * error
    scale = (1 - deadband_m / error.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_min(0)
    return gain * (scale * error)


class CartesianMotionFeedback:
    """Position compensation and motion observation; no reference scheduling.

    Reference, measurement and command share one caller-owned Cartesian frame.
    The caller owns path geometry, nominal timing, orientation and completion
    policy, including when to advance, hold or finish the trajectory.
    Each call tracks the supplied reference without delaying its publication.
    This layer never treats a stall as task success/failure.
    Begin a new motion explicitly; retain the complete last command on handoff.
    """

    def __init__(self, count, device, *, config=None):
        self.config = config or CartesianFeedbackConfig()
        self.offset = torch.zeros(count, 3, device=device)
        self.integral = torch.zeros_like(self.offset)
        self.filtered_error = torch.zeros_like(self.offset)
        self.previous_error = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.error_derivative = torch.zeros_like(self.previous_error)
        self.derivative_requested = torch.zeros_like(self.previous_error)
        self.derivative_ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.previous_reference = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.reference_ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.reference_velocity = torch.zeros_like(self.offset)
        self.anchor = torch.zeros_like(self.offset)
        self.axis = torch.zeros_like(self.offset)
        self.axis[:, 2] = -1
        self.transverse_speed = torch.full((count,), 0.02, device=device)
        self.orientation_anchor = torch.zeros(count, 4, device=device)
        self.orientation_anchor[:, 0] = 1
        self.still_steps = torch.zeros(count, device=device, dtype=torch.int32)
        self.correction_steps = torch.zeros_like(self.still_steps)
        self.still_time = torch.zeros(count, device=device)
        self.correction_time = torch.zeros_like(self.still_time)
        self.stalled = torch.zeros(count, device=device, dtype=torch.bool)
        self.progress_origin = torch.zeros_like(self.offset)
        self.progress_steps = torch.zeros_like(self.still_steps)
        self.axial_correction_steps = torch.zeros_like(self.still_steps)
        self.axial_window_progress = torch.zeros_like(self.still_time)
        self.axial_blocked = torch.zeros_like(self.stalled)
        self.progress_samples = None

    def begin(self, rows, actual, orientation=None, *, axis=None, transverse_speed=0.02,
              preserve_correction=False):
        """Reset selected rows in the caller's reference frame.

        A transverse_speed below 20 mm/s additionally limits transverse
        correction norm, preserving the caller's constrained approach policy.
        preserve_correction restarts only motion observation at an EE phase
        boundary; feedback correction and its filters remain continuous.
        """
        actual = actual.to(dtype=self.offset.dtype)
        if orientation is not None:
            orientation = orientation.to(dtype=self.offset.dtype)
        if not preserve_correction:
            self.offset[rows] = 0
            self.integral[rows] = 0
            self.filtered_error[rows] = 0
            self.previous_error[rows] = 0
            self.error_derivative[rows] = 0
            self.derivative_requested[rows] = 0
            self.derivative_ready[rows] = False
            self.reference_ready[rows] = False
            self.reference_velocity[rows] = 0
        self.anchor[rows] = actual
        if orientation is not None:
            self.orientation_anchor[rows] = orientation
            self.axis[rows] = _quat_rotate(orientation, actual.new_tensor([1.0, 0.0, 0.0]))
        if axis is not None:
            normalized = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            self.axis[rows] = normalized.to(dtype=self.offset.dtype)
        self.transverse_speed[rows] = torch.as_tensor(
            transverse_speed, device=actual.device, dtype=self.offset.dtype
        )
        self.progress_origin[rows] = actual
        for value in (
            self.still_steps,
            self.correction_steps,
            self.still_time,
            self.correction_time,
            self.stalled,
            self.progress_steps,
            self.axial_correction_steps,
            self.axial_window_progress,
            self.axial_blocked,
        ):
            value[rows] = 0
        if self.progress_samples is not None:
            self.progress_samples[rows] = 0

    def command(self, rows, reference, actual, dt):
        """Return a corrected command without changing the physical reference."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        # Planning uses float64 local differences while controller state is
        # float32. Cast only the residual, never the geometric reference.
        error = (reference - actual).to(dtype=self.offset.dtype)
        cfg = self.config
        # A continuous dead zone avoids a command jump when noise crosses it.
        error = error.sign() * (error.abs() - cfg.deadband_m).clamp_min(0)
        filtered = self.filtered_error[rows]
        filtered = filtered + (dt / (cfg.error_filter_s + dt)) * (error - filtered)
        self.filtered_error[rows] = filtered
        gain = cfg.integral_gain
        speed = cfg.correction_speed_m_s * dt
        integral = self.integral[rows] + gain * dt * filtered
        proportional = proportional_correction(
            filtered, cfg.proportional_gain,
            cfg.proportional_deadband_m if cfg.proportional_gain > 0 else 0.)
        desired = integral + proportional
        if cfg.derivative_gain_s > 0:
            # Damp changes of position tracking error. Common motion of the
            # desired and measured positions cancels; no body velocity or
            # future body pose is needed. Keep this state through EE handoffs.
            physical_error = reference.double() - actual.double()
            rate = (physical_error-self.previous_error[rows]) / dt
            rate = torch.where(self.derivative_ready[rows, None], rate, 0.)
            derivative = self.error_derivative[rows]
            derivative = derivative + dt / (cfg.derivative_filter_s+dt) * (
                rate-derivative)
            self.previous_error[rows] = physical_error
            self.error_derivative[rows] = derivative
            self.derivative_ready[rows] = True
            correction = cfg.derivative_gain_s * derivative
            correction = correction * (cfg.derivative_limit_m /
                correction.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
            self.derivative_requested[rows] = correction
            # Apply the existing total correction limits and antiwindup below;
            # the derivative must not bypass those limits or contact handling.
            desired = desired + correction.to(desired)
        if cfg.velocity_feedforward_s > 0:
            velocity = ((reference.double() - self.previous_reference[rows]) / dt).to(self.offset.dtype)
            velocity = torch.where(self.reference_ready[rows, None], velocity, 0.0)
            self.previous_reference[rows] = reference.double()
            self.reference_ready[rows] = True
            velocity = self.reference_velocity[rows] + dt / (cfg.velocity_filter_s + dt) * (
                velocity - self.reference_velocity[rows]
            )
            self.reference_velocity[rows] = velocity
            direction = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            # Add lead only when measurements show lag in the direction of
            # travel. An already accurate/leading actuator gets no feedforward.
            lag = (filtered * direction).sum(-1, keepdim=True)
            confidence = (lag / 0.003).clamp(0, 1)
            desired = desired + cfg.velocity_feedforward_s * velocity * confidence
        previous = self.offset[rows]
        delta = (desired - previous).clamp(-speed, speed)
        # Explicit caller constraints remain tighter than the shared defaults.
        axis = self.axis[rows]
        axial = (delta * axis).sum(-1, keepdim=True) * axis
        transverse = delta - axial
        limit = self.transverse_speed[rows, None] * dt
        limited = transverse * (limit / transverse.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1)
        delta = torch.where((self.transverse_speed[rows] < 0.02)[:, None], axial + limited, delta)
        applied = (previous + delta).clamp(-cfg.correction_limit_m, cfg.correction_limit_m)
        # Track the correction actually published after slew/magnitude limits.
        # This prevents a hidden integral backlog during contact or saturation.
        self.integral[rows] = (
            integral + min(dt / cfg.anti_windup_s, 1.0) * (applied - desired)
            if cfg.integral_gain > 0
            else 0.0
        )
        self.offset[rows] = applied
        return reference + self.offset[rows]

    def observe(
        self,
        rows,
        actual,
        reference,
        dt,
        actual_orientation=None,
        reference_orientation=None,
        *,
        command_position=None,
    ):
        """Report the existing 1.5-second stillness/ineffective-progress gates."""
        actual = actual.to(dtype=self.offset.dtype)
        if actual_orientation is not None:
            actual_orientation = actual_orientation.to(dtype=self.offset.dtype)
        moved = (actual - self.anchor[rows]).norm(dim=-1) >= 0.001
        if actual_orientation is not None:
            moved |= _quat_distance(actual_orientation, self.orientation_anchor[rows]) >= 0.01
            self.orientation_anchor[rows] = torch.where(
                moved[:, None], actual_orientation, self.orientation_anchor[rows]
            )
        self.anchor[rows] = torch.where(moved[:, None], actual, self.anchor[rows])
        correcting = (reference - actual).norm(dim=-1) > 0.004
        if actual_orientation is not None:
            correcting |= _quat_distance(actual_orientation, reference_orientation) > 0.06
        # Integer control ticks avoid float32 accumulation missing the boundary.
        self.still_steps[rows] = torch.where(moved | ~correcting, 0, self.still_steps[rows] + 1)
        self.correction_steps[rows] = torch.where(correcting, self.correction_steps[rows] + 1, 0)
        self.still_time[rows] = self.still_steps[rows] * dt
        self.correction_time[rows] = self.correction_steps[rows] * dt
        required_steps = math.ceil(BLOCKED_MOTION_WINDOW_S / dt)
        no_motion = (self.still_steps[rows] >= required_steps) & (
            self.correction_steps[rows] >= required_steps
        )
        # Transverse rocking and wrist rotation are not directed progress.
        capacity = required_steps + 1
        if self.progress_samples is None or self.progress_samples.shape[1] != capacity:
            self.progress_samples = self.offset.new_zeros(len(self.offset), capacity)
            self.progress_steps.zero_()
        steps = self.progress_steps[rows] + 1
        self.progress_steps[rows] = steps
        index = (steps % capacity).long()
        progress = ((actual - self.progress_origin[rows]) * self.axis[rows]).sum(-1)
        self.progress_samples[rows, index] = progress
        previous = ((steps - required_steps).clamp_min(0) % capacity).long()
        window_progress = progress - self.progress_samples[rows, previous]
        self.axial_window_progress[rows] = window_progress
        # Pushing uses the corrected command; remaining error uses the reference.
        remaining = (reference - actual).norm(dim=-1) > 0.004
        published = reference + self.offset[rows] if command_position is None else command_position
        command_error = ((published - actual) * self.axis[rows]).sum(-1)
        pushing = remaining & (command_error > 0.004)
        self.axial_correction_steps[rows] = torch.where(pushing, self.axial_correction_steps[rows] + 1, 0)
        blocked = (steps >= required_steps) & (self.axial_correction_steps[rows] >= required_steps)
        blocked &= window_progress < BLOCKED_MOTION_MIN_PROGRESS_M
        self.axial_blocked[rows] = blocked
        self.stalled[rows] = no_motion | blocked
        return self.stalled[rows]
