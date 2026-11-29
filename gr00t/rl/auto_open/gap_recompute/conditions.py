"""Shared condition reduction for worker, queue validation and finalization."""
import numpy as np
from gr00t.rl.auto_open.gap_clearance import (
    CONDITION_TYPE, DEFAULT_CLEARANCES_M, DEFAULT_HEIGHT_M, canonical_gap_section)


def clearance_conditions(widths, frame, *, clearances=DEFAULT_CLEARANCES_M,
                         height_m=DEFAULT_HEIGHT_M):
    import torch
    from gr00t.rl.auto_open.gap_clearance_gpu import GapClearanceGPU
    sections = [canonical_gap_section(width, height_m=height_m, **frame) for width in widths]
    backend = GapClearanceGPU(sections)
    rows = torch.arange(len(sections), device=backend.device).repeat(len(clearances))
    targets = torch.tensor(clearances, dtype=torch.float32, device=backend.device).repeat_interleave(len(sections))
    angles = backend.angles_for_clearance(targets, rows, -torch.ones_like(targets))
    starts = np.rad2deg(angles.cpu().numpy().astype(np.float64)).reshape(len(clearances), len(sections)).tolist()
    return dict(condition_type=CONDITION_TYPE, condition_clearance_m=list(clearances),
                measurement_height_m=height_m, condition_start_angles_deg=starts,
                field_start_angles_deg=np.unique(starts).tolist())



def condition_valid(record, config):
    """Reduce suffixes per width BEFORE intersecting the width domain.

    An exact boundary must be on the evaluated angle axis. Previously archived
    fields missing a boundary cannot silently certify it by rounding the angle.
    """
    if not np.array_equal(record['widths_m'], config['widths']):
        raise ValueError('Clearance condition width domain mismatch')
    starts = np.asarray(config['condition_start_angles_deg'])
    if starts.shape != (config['starts'], len(config['widths'])):
        raise ValueError('Invalid per-width clearance boundaries')
    angles = np.asarray(record['angles_deg'])
    field, known = record['angle_has_yaw'], record['angle_evaluated']
    positive = np.logical_and.accumulate((field & known)[..., ::-1], axis=-1)[..., ::-1]
    negative = np.logical_or.accumulate((known & ~field)[..., ::-1], axis=-1)[..., ::-1]
    valid = np.ones((len(field), len(starts)), dtype=bool)
    rejected = np.zeros_like(valid)
    for si, by_width in enumerate(starts):
        for wi, angle in enumerate(by_width):
            index = np.searchsorted(angles, angle)
            if index == len(angles) or abs(angles[index]-angle) > 1e-8:
                raise ValueError('Actual-clearance boundary absent from evaluated angle axis')
            valid[:, si] &= positive[:, wi, :, :, index].any(axis=(1, 2))
            rejected[:, si] |= negative[:, wi, :, :, index].all(axis=(1, 2))
    body_reject = ~record['body_clear_by_width'].all(1)
    observed = record.get('point_evaluated', np.ones(len(field), dtype=bool))
    if (observed[:, None] & ~(valid | rejected | body_reject[:, None])).any():
        raise ValueError('Insufficient evidence for actual-clearance conditions')
    return valid


def accepted_result_fingerprints(config):
    """Explicit, audited backend-equivalence revisions; never accept arbitrary sources."""
    return {config['fingerprint'], *config.get('compatible_result_fingerprints', [])}
