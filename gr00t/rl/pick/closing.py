"""Coordinated jaw/EE closure: hold the near side until the far side catches up."""

import torch

from gr00t.rl.pick.closing_projection import closing_axis, jaw_gaps, moving_gap_rates
from gr00t.rl.robot_control.acceptance import BILATERAL_CONTACT_FORCE_N

GAP_BALANCE_TOLERANCE_M = .001
CLOSING_SPEED_RAD_S = .18


class BilateralClosingFeedback:
    def __init__(self, count, device):
        self.offset = torch.zeros(count, device=device)
        self.aperture = torch.zeros_like(self.offset)
        self.previous_actual_aperture = torch.zeros_like(self.offset)
        self.gaps = torch.full((count, 2), torch.inf, device=device)
        self.initialized = torch.zeros(count, dtype=torch.bool, device=device)
        # 0: awaiting reliable geometry, 1: fixed side held, 2: moving side held,
        # 3: both sides approach together. These are feedback modes, not FSM stages.
        self.phase = torch.zeros(count, dtype=torch.long, device=device)
        self.contact_side = torch.zeros_like(self.phase)
        self.held_gap = torch.zeros_like(self.offset)

    def begin(self, rows, aperture):
        self.offset[rows] = 0
        self.aperture[rows] = aperture.to(self.aperture)
        self.previous_actual_aperture[rows] = aperture.to(self.aperture)
        self.phase[rows] = 0
        self.contact_side[rows] = 0
        self.held_gap[rows] = 0
        self.initialized[rows] = True

    def update(
        self, rows, state, points, mask, actual_aperture, dt, *, reference_position=None
    ):
        local = {k: state[k][rows] for k in ("ee_pos", "ee_orn", "object_state")}
        if 'insertion_axis_world' in state:
            local['insertion_axis_world'] = state['insertion_axis_world'][rows]
        actual_aperture = actual_aperture.to(self.aperture)
        gaps = jaw_gaps(local, points, mask, actual_aperture).to(self.gaps)
        self.gaps[rows] = gaps
        force = state["object_finger_forces"][rows].norm(dim=-1).to(self.offset)
        contact = force >= BILATERAL_CONTACT_FORCE_N
        qualified = contact.all(-1)
        reliable = torch.isfinite(gaps).all(-1)
        difference = torch.where(reliable, gaps[:, 0] - gaps[:, 1], 0)
        single = contact[:, 0] ^ contact[:, 1]
        fixed_only = single & contact[:, 0]
        moving_only = single & contact[:, 1]
        axis = closing_axis(local).to(self.offset)
        measured = self.offset[rows]
        if reference_position is not None:
            measured = ((local["ee_pos"] - reference_position) * axis).sum(-1).to(self.offset)

        phase = self.phase[rows]
        first = (phase == 0) & reliable
        near = torch.where(difference <= 0, 1, 2)
        phase = torch.where(first, near, phase)
        held = torch.where(first, gaps.amin(-1), self.held_gap[rows])
        phase = torch.where(reliable & (difference.abs() <= GAP_BALANCE_TOLERANCE_M), 3, phase)
        separated = reliable & (phase == 3) & (difference.abs() > GAP_BALANCE_TOLERANCE_M)
        held = torch.where(separated, gaps.amin(-1), held)
        phase = torch.where(separated, near, phase)
        # If one finger touches first, hold that side at touch while the other
        # approaches. A single contact must not stop the far finger's closure.
        touching_side = torch.where(contact[:, 0], 1, 2)
        changed_touch = single & (
            (phase != touching_side) | (self.contact_side[rows] != touching_side)
        )
        # Physical pad contact can occur with a nonzero TIP-projection gap.
        # Preserve that measured gap; forcing it to zero would chase an
        # unrelated geometric target and pause the far jaw indefinitely.
        touching_gap = torch.where(contact[:, 0], gaps[:, 0], gaps[:, 1])
        touching_gap = torch.where(reliable, touching_gap, 0)
        held = torch.where(changed_touch, touching_gap, held)
        phase = torch.where(single, touching_side, phase)
        self.contact_side[rows] = torch.where(single, touching_side, 0)
        self.phase[rows], self.held_gap[rows] = phase, held

        # Transverse EE translation reduces the fixed gap and increases the
        # moving gap. Jaw-angle sensitivity uses the same projected A point.
        # Decreasing jaw angle reduces only the moving gap by k_angle * da.
        k_angle, k_move = moving_gap_rates(local, points, mask, actual_aperture)
        k_angle, k_move = k_angle.to(self.offset), k_move.to(self.offset)
        rates_valid = (torch.isfinite(k_angle) & torch.isfinite(k_move)
                       & (k_angle >= 0) & (k_move > .1))
        model_valid = reliable & rates_valid
        k_angle = torch.where(rates_valid, k_angle, 0)
        k_move = torch.where(rates_valid, k_move, 1)
        ratio = torch.where(phase == 2, k_angle / k_move,
                            torch.where(phase == 3, k_angle / (1 + k_move), 0))
        # The semantic target follows a fixed-rate ramp, independent of contact
        # and tracking lag. Only the low-level contact loop stops actual closure.
        desired = (self.aperture[rows] - CLOSING_SPEED_RAD_S * dt).clamp_min(0)
        # Follow measured jaw travel: an actuator held by contact must not make
        # the wrist translate merely because the semantic ramp keeps advancing.
        travel = self.previous_actual_aperture[rows] - actual_aperture
        self.previous_actual_aperture[rows] = actual_aperture
        feedforward = ratio * travel
        fixed_error = gaps[:, 0] - held
        moving_error = (held - gaps[:, 1]) / k_move
        error = torch.where(phase == 1, fixed_error,
                            torch.where(phase == 2, moving_error, difference / (1 + k_move)))
        correction = feedforward + (2.0 * error).clamp(-.004, .004) * dt
        correction = torch.where(model_valid, correction, 0)
        # Kinematic coupling is still available without object projection gaps.
        correction = torch.where(moving_only & ~reliable & rates_valid, feedforward, correction)
        force_relief = ((force[:, 1] - force[:, 0]) * .0004 * dt).clamp(-.002 * dt, .002 * dt)
        correction = torch.where(qualified, force_relief, correction)
        next_offset = self.offset[rows] + correction
        # Inherit the already-dispatched tracking deficit without enlarging it.
        # A strict measured +/-12mm clamp would rebase the EE command when a
        # stage starts with a larger residual, bypassing the feedback rate.
        lead = (self.offset[rows] - measured).abs().clamp_min(.012)
        next_offset = torch.maximum(torch.minimum(next_offset, measured + lead), measured - lead)
        # Holding contact retains the previous command, never a measurement.
        next_offset = torch.where(fixed_only, self.offset[rows], next_offset)
        next_offset = torch.where(moving_only & ~rates_valid, self.offset[rows], next_offset)
        self.offset[rows] = next_offset.clamp(-.06, .06)
        self.aperture[rows] = desired
        return self.offset[rows, None] * axis, -self.aperture[rows]
