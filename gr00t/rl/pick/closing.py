"""EE lateral relief and gradual jaw closure from measured gaps and contacts."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.insertion import jaw_gaps
from gr00t.rl.auto_open.acceptance import BILATERAL_CONTACT_FORCE_N


class BilateralClosingFeedback:
    def __init__(self, count, device):
        self.offset = torch.zeros(count, device=device)
        self.aperture = torch.zeros_like(self.offset)
        self.gaps = torch.full((count, 2), torch.inf, device=device)
        self.initialized = torch.zeros(count, dtype=torch.bool, device=device)

    def begin(self, rows, aperture):
        self.offset[rows] = 0
        self.aperture[rows] = aperture
        self.initialized[rows] = True

    def update(
        self, rows, state, points, mask, actual_aperture, dt, *, reference_position=None
    ):
        local = {k: state[k][rows] for k in ("ee_pos", "ee_orn", "object_state")}
        gaps = jaw_gaps(local, points, mask, actual_aperture)
        self.gaps[rows] = gaps
        force = state["object_finger_forces"][rows].norm(dim=-1)
        contact = force >= BILATERAL_CONTACT_FORCE_N
        qualified = contact.all(-1)
        reliable = torch.isfinite(gaps).all(-1)
        difference = torch.where(reliable, gaps[:, 0] - gaps[:, 1], 0)
        single = contact[:, 0] ^ contact[:, 1]
        both = contact.all(-1)
        axis = _quat_rotate(local["ee_orn"], local["ee_orn"].new_tensor([0, 0, 1]))
        measured = self.offset[rows]
        if reference_position is not None:
            measured = ((local["ee_pos"] - reference_position) * axis).sum(-1)
        # Accumulate relief until the measured EE actually responds. Bound
        # command lead to 12mm, preventing windup without erasing the policy's
        # steady position bias at every frame.
        single_direction = torch.where(contact[:, 0], -1.0, 1.0)
        correction = (0.3 * difference).clamp(-0.012 * dt, 0.012 * dt)
        correction = torch.where(single, single_direction * 0.004 * dt, correction)
        force_relief = ((force[:, 1] - force[:, 0]) * 0.0004 * dt).clamp(-0.002 * dt, 0.002 * dt)
        correction = torch.where(both, force_relief, correction)
        correction = torch.where(reliable | contact.any(-1), correction, 0)
        next_offset = self.offset[rows] + correction
        next_offset = torch.maximum(torch.minimum(next_offset, measured + 0.012), measured - 0.012)
        self.offset[rows] = next_offset.clamp(-0.06, 0.06)
        # A few millimetres of estimated imbalance must not prevent all
        # closure. Continue slowly while recentering, pause on first contact.
        permitted = reliable & ~single
        speed = torch.where(difference.abs() < 0.006, 0.18, 0.08)
        speed = torch.where(both, 0.015, speed)
        desired = torch.maximum(
            self.aperture[rows] - speed * dt, actual_aperture - 0.012
        ).clamp_min(0)
        desired = torch.where(permitted & ~qualified, desired, self.aperture[rows])
        # Hold on bilateral touch, matching the shared low-level jaw controller.
        soft_limit = 8.0
        desired = torch.where(
            force.amax(-1) > soft_limit, torch.maximum(desired, actual_aperture + 0.001), desired
        )
        self.aperture[rows] = desired.clamp(0, torch.pi / 3)
        return self.offset[rows, None] * axis, -self.aperture[rows]
