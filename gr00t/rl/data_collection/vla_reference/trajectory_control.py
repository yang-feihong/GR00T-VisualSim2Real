"""Execution-side SE(2) feedforward and pose feedback for real/sim adapters."""

from __future__ import annotations

import math
import numpy as np

B2_REFERENCE_VELOCITY_WINDOW_STEPS = 5
B2_FEEDBACK_POSITION_GAIN = 2.0
B2_FEEDBACK_YAW_GAIN = 2.5
B2_FEEDBACK_MAX_LINEAR_SPEED = 0.6
B2_FEEDBACK_MAX_YAW_RATE = 0.8
B2_FEEDBACK_MAX_LINEAR_ACCELERATION = 1.5
B2_FEEDBACK_MAX_YAW_ACCELERATION = 2.0

def _wrap_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def trajectory_reference(
    poses: np.ndarray, index: int, dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the interval-start pose and fitted trajectory velocity.

    Row i is the endpoint of action interval i. Fit within this chunk only:
    differencing across re-anchored RTC chunks would turn anchor jumps into speed.
    """
    poses = np.asarray(poses, dtype=np.float64)
    start = max(0, index - B2_REFERENCE_VELOCITY_WINDOW_STEPS)
    stop = min(len(poses), index + B2_REFERENCE_VELOCITY_WINDOW_STEPS + 1)
    window = poses[start:stop].copy()
    window[:, 2] = np.unwrap(window[:, 2])
    window -= window[0].copy()
    times = np.arange(len(window), dtype=np.float64) * dt
    times -= times.mean()
    velocity = (times @ window / (times @ times) if len(window) > 1
                else np.zeros(3, dtype=np.float64))
    target = poses[index - 1].copy() if index else poses[0] - velocity * dt
    target[2] = _wrap_angle(float(target[2]))
    return target, velocity


class SE2TrajectoryController:
    def __init__(self, control_frequency_hz: float):
        self.control_frequency_hz = float(control_frequency_hz)
        if not math.isfinite(self.control_frequency_hz) or self.control_frequency_hz <= 0:
            raise ValueError("Control frequency must be finite and positive")
        self._control_epoch: int | None = None
        self._last_step = -1
        self._last_command = np.zeros(3, dtype=np.float64)

    def command(
        self,
        *,
        control_epoch: int,
        sim_step: int,
        actual_pose: np.ndarray,
        target_pose: np.ndarray | None,
        reference_velocity_world: np.ndarray | None = None,
    ) -> np.ndarray:
        if actual_pose.shape != (3,) or not np.isfinite(actual_pose).all():
            raise ValueError(f"Invalid B2 actual pose: {actual_pose}")
        if target_pose is None:
            requested = np.zeros(3, dtype=np.float64)
        else:
            if target_pose.shape != (3,) or not np.isfinite(target_pose).all():
                raise ValueError(f"Invalid B2 target pose: {target_pose}")
            world_error = target_pose[:2] - actual_pose[:2]
            yaw_cos = math.cos(float(actual_pose[2]))
            yaw_sin = math.sin(float(actual_pose[2]))
            body_error = np.asarray(
                (
                    yaw_cos * world_error[0] + yaw_sin * world_error[1],
                    -yaw_sin * world_error[0] + yaw_cos * world_error[1],
                )
            )
            requested = np.asarray(
                (
                    B2_FEEDBACK_POSITION_GAIN * body_error[0],
                    B2_FEEDBACK_POSITION_GAIN * body_error[1],
                    B2_FEEDBACK_YAW_GAIN * _wrap_angle(float(target_pose[2] - actual_pose[2])),
                ),
                dtype=np.float64,
            )
            if reference_velocity_world is not None:
                velocity = np.asarray(reference_velocity_world, dtype=np.float64)
                if velocity.shape != (3,) or not np.isfinite(velocity).all():
                    raise ValueError(f"Invalid reference world velocity: {velocity}")
                requested += np.asarray((
                    yaw_cos * velocity[0] + yaw_sin * velocity[1],
                    -yaw_sin * velocity[0] + yaw_cos * velocity[1],
                    velocity[2],
                ))
            requested[:2] = np.clip(
                requested[:2], -B2_FEEDBACK_MAX_LINEAR_SPEED, B2_FEEDBACK_MAX_LINEAR_SPEED
            )
            requested[2] = np.clip(requested[2], -B2_FEEDBACK_MAX_YAW_RATE, B2_FEEDBACK_MAX_YAW_RATE)

        if self._control_epoch != control_epoch or sim_step <= self._last_step:
            self._control_epoch = control_epoch
            self._last_step = sim_step - 1
            self._last_command.fill(0.0)
        step_delta = sim_step - self._last_step
        max_change = np.asarray(
            (
                B2_FEEDBACK_MAX_LINEAR_ACCELERATION,
                B2_FEEDBACK_MAX_LINEAR_ACCELERATION,
                B2_FEEDBACK_MAX_YAW_ACCELERATION,
            )
        ) * (step_delta / self.control_frequency_hz)
        command = self._last_command + np.clip(requested - self._last_command, -max_change, max_change)
        self._last_step = sim_step
        self._last_command = command
        return command.copy()
