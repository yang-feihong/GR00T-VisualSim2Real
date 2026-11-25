"""Real free-jamb clearance conditioned, two-side intersection tuple sampling."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gr00t.rl.auto_open.gap_clearance import (
    DEFAULT_CLEARANCES_M,
)
from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution


@lru_cache(maxsize=1)
def distribution_data():
    path = Path(__file__).with_name('gap_stance_clearance_distribution.json')
    raw = path.read_bytes()
    data = json.loads(raw)
    manifest = json.loads(path.with_suffix('.manifest.json').read_text())
    if hashlib.sha256(raw).hexdigest() != manifest['sha256']:
        raise ValueError('Pull-gap joint distribution does not match its manifest')
    points = np.asarray(data['points'], dtype=float)
    axes = [np.asarray(a, dtype=float) for a in data['rate_grid_axes']]
    rates = np.asarray(data['train_rates_by_clearance'], dtype=float)
    expected = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    if (len(axes) != 3 or not len(points) or not np.array_equal(points, expected)
            or any(not np.isfinite(a).all() or not (np.diff(a) > 0).all() for a in axes)
            or rates.shape != (len(DEFAULT_CLEARANCES_M), len(points))
            or not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any()
            or (rates >= .95).sum(1).tolist() != manifest['intersection_counts']):
        raise ValueError('Invalid real-clearance pull-gap support')
    data['sha256'] = manifest['sha256']
    return data


def sample_gap_stances(uniform, start_xy=None, *, clearance_m, start_angle_deg=None, width_m=None):
    """Select one intact tuple from the measured-clearance condition's support.

    Door angle only enforces the physical 30-degree terminal bound; it never
    selects a table condition. A typical-width prior is checked at actual width
    by the subsequent runtime precomputation.
    """
    data = distribution_data()
    if clearance_m.ndim != 1:
        raise ValueError('Expected [batch] clearance measurements')
    batch_size = len(clearance_m)
    if uniform.ndim != 2 or uniform.shape[0] != batch_size:
        raise ValueError('Gap samples require [batch,candidates] draws')
    axis = uniform.new_tensor(data['condition_clearance_m'])
    value = clearance_m.to(uniform)
    index = torch.searchsorted(axis, (value + 1e-7).contiguous(), right=True)-1
    supported = torch.isfinite(value) & (index >= 0)
    if start_angle_deg is not None:
        supported &= torch.isfinite(start_angle_deg) & (start_angle_deg <= data['terminal_angle_deg']+1e-5)
    if width_m is not None:
        supported &= torch.isfinite(width_m) & (width_m > 0)
    rates = uniform.new_tensor(data['train_rates_by_clearance'])[index.clamp(0, len(axis)-1)]
    sampler = JointStanceDistribution.from_tuple_rates(
        uniform.new_tensor(data['points']), rates[0], batch_size=batch_size,
        grid_axes=[uniform.new_tensor(a) for a in data['rate_grid_axes']])
    sampler.rates = rates
    eligible = (rates >= .95-1e-7) & supported[:, None]
    sampler.cumulative = eligible.long().cumsum(-1)
    sampler.count = sampler.cumulative[:, -1]
    sampler.valid = sampler.count > 0
    sampler.margin_rates = rates
    rows = torch.arange(batch_size, device=uniform.device)[:, None].expand_as(uniform).reshape(-1)
    if start_xy is not None:
        if start_xy.shape != (batch_size, 2):
            raise ValueError('Runtime gap starts require [batch,2] coordinates')
        sampler.prefer_forward_margin(start_xy)
    values, _, _ = sampler.sample(rows, uniform.reshape(-1))
    return values.reshape(*uniform.shape, 3)


def distribution_metadata():
    data = distribution_data()
    return dict(kind='joint_tuple_support', file='gap_stance_clearance_distribution.json',
                tuple_count=len(data['points']), threshold=data['threshold'],
                condition_axes=data['condition_axes'], sha256=data['sha256'],
                condition_type=data['condition_type'],
                condition_clearance_m=data['condition_clearance_m'],
                measurement_height_m=data['measurement_height_m'],
                qualified_tuple_counts=(np.asarray(data['train_rates_by_clearance']) >= .95).sum(1).tolist(),
                width_policy=data['width_policy'], typical_width_m=data['typical_width_m'],
                coordinate_frame=data['coordinate_frame'], source_fingerprint=data['source_fingerprint'],
                rate_semantics=data.get('rate_semantics'))
