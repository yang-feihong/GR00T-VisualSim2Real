"""Shared pick/place operation and deployed six-joint arm presets."""

import torch

from gr00t.rl.robot_control.arrival import BaseArrivalProfile
from gr00t.rl.robot_control.tensor_random import episode_uniform

MIDDLE_PRESET = (-1.57, 1.75, -0.785, -0.93, 0.0, 0.0)
FRONT_PRESET = (-1.57, 2.6, -1.5, 0.4, 0.0, 0.0)
BACK_PRESET = (1.57, 1.57, -1.3, 1.1, 0.0, 0.0)
INITIAL_ARM_NOISE_RAD = 0.25

# Braking drift must stay inside the reset-stage distance acceptance.
RESET_ARRIVAL = BaseArrivalProfile(
    inner_distance_m=0.015,
    outer_distance_m=0.025,
    inner_yaw_rad=0.05,
    outer_yaw_rad=0.15,
    settle_frames=25,
    max_linear_speed_m_s=0.02,
    max_angular_speed_rad_s=0.05,
)


def places_object(episode):
    # Episodes without pick_operation default to pick-only.
    return episode.get("pick_operation", "pick_only") in ("pick_place", "place_only")


def initial_middle_joints(seeds, limits, *, noise_rad=INITIAL_ARM_NOISE_RAD):
    seeds = torch.as_tensor(seeds, device=limits.device, dtype=torch.int64)
    noise = episode_uniform(seeds, 0x41524D, 1, 6)[:, 0] * 2 - 1
    nominal = limits.new_tensor(MIDDLE_PRESET)
    randomized = (nominal + noise * noise_rad).clamp(
        limits[:, 0], limits[:, 1]
    )
    from gr00t.rl.robot_control.initialization import mix_initial_preset
    return mix_initial_preset(nominal, randomized, seeds)


# Pick approach arrival and settling thresholds.
APPROACH_ARRIVAL = BaseArrivalProfile(0.02, 0.10, 0.05, 0.15, 25, 0.02, 0.05)
