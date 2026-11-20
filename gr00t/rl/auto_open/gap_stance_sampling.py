"""Door-angle conditioned, two-side intersection using the approach tuple sampler."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution


@lru_cache(maxsize=1)
def distribution_data():
    path = Path(__file__).with_name('gap_stance_distribution.json')
    raw = path.read_bytes()
    data = json.loads(raw)
    manifest = json.loads(path.with_suffix('.manifest.json').read_text())
    if hashlib.sha256(raw).hexdigest() != manifest['sha256']:
        raise ValueError('Pull-gap joint distribution does not match its manifest')
    if not data['points'] or len(data['points']) != len(data['train_rates']):
        raise ValueError('Pull-gap joint distribution has invalid support')
    if data.get('condition_type') == 'free_jamb_clearance_m':
        axis = np.asarray(data['condition_clearance_m'], dtype=float)
        rates = np.asarray(data['train_rates_by_clearance'], dtype=float)
        if (axis.ndim != 1 or not len(axis) or not np.isfinite(axis).all()
                or (axis <= 0).any() or not (np.diff(axis) > 0).all()
                or rates.shape != (len(axis), len(data['points']))
                or not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any()
                or not np.isfinite(data['measurement_height_m'])
                or data['measurement_height_m'] <= 0):
            raise ValueError('Invalid actual-clearance pull-gap distribution')
    elif data.get('version') == 2:
        points = np.asarray(data['points'])
        axes = [np.asarray(a) for a in data['rate_grid_axes']]
        field_points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        rates = np.asarray(data['train_rates_by_start_angle'])
        angles = np.asarray(data['start_angles_deg'])
        if (not np.array_equal(points, field_points) or rates.shape != (len(angles), len(points))
                or not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any()
                or not (np.diff(angles) > 0).all()
                or ((rates[:-1] >= .95) & (rates[1:] < .95)).any()
                or (rates >= .95).sum(1).tolist() != manifest['intersection_counts']):
            raise ValueError('Invalid conditioned pull-gap distribution')
    data['sha256'] = manifest['sha256']
    return data


def sample_gap_stances(uniform, start_xy=None, *, start_angle_deg=None, width_m=None, clearance_m=None):
    """Select an intact eligible tuple; never jitter or mix its coordinates."""
    data = distribution_data()
    batch_size = (len(clearance_m) if clearance_m is not None else len(start_angle_deg) if start_angle_deg is not None
                  else 1 if start_xy is None else len(start_xy))
    rates = uniform.new_tensor(data['train_rates'])[None].expand(batch_size, -1)
    supported = torch.ones(batch_size, device=uniform.device, dtype=torch.bool)
    is_clearance = data.get('condition_type') == 'free_jamb_clearance_m'
    if is_clearance:
        if clearance_m is None or clearance_m.shape != (batch_size,):
            raise ValueError('Actual free-jamb clearance is required by this table')
        axis = uniform.new_tensor(data['condition_clearance_m'])
        value = clearance_m.to(uniform)
        index = torch.searchsorted(axis, (value + 1e-7).contiguous(), right=True)-1
        supported = torch.isfinite(value) & (index >= 0)
        if start_angle_deg is not None:
            supported &= torch.isfinite(start_angle_deg) & (start_angle_deg <= data['terminal_angle_deg']+1e-5)
        rates = uniform.new_tensor(data['train_rates_by_clearance'])[index.clamp(0, len(axis)-1)]
    elif 'start_angles_deg' in data:
        angle = (uniform.new_full((batch_size,), data['start_angles_deg'][0])
                 if start_angle_deg is None else start_angle_deg.to(uniform))
        axis = uniform.new_tensor(data['start_angles_deg'])
        # A lower start checks a superset of the requested angle suffix.
        index = torch.searchsorted(axis, (angle + 1e-5).contiguous(), right=True) - 1
        supported = torch.isfinite(angle) & (index >= 0) & (angle <= data['terminal_angle_deg'] + 1e-5)
        rates = uniform.new_tensor(data['train_rates_by_start_angle'])[index.clamp(0, len(axis)-1)]
    if width_m is not None and data.get('width_policy') == 'typical_offline_actual_runtime':
        # A typical-width prior is not an all-width certificate. The following
        # runtime precomputation checks every candidate at the actual leaf width.
        supported &= torch.isfinite(width_m) & (width_m > 0)
    elif width_m is not None:
        lower_width, upper_width = data['width_range_m']
        supported &= torch.isfinite(width_m) & (width_m >= lower_width - 1e-6) & (width_m <= upper_width + 1e-6)
    axes = data.get('rate_grid_axes')
    field = data.get('rate_grid')
    if field is not None:
        # JSON null denotes an unobserved field vertex, never a failure or success.
        field = np.asarray(field, dtype=float)
    if start_xy is not None and (axes is None or field is None) and 'start_angles_deg' not in data:
        # During bundle migration only the old recorded tuple rates are known.
        # Keep missing vertices unknown: they cannot certify a preferred margin.
        # The shared approach sampler then uses its existing eligible fallback.
        points = uniform.new_tensor(data['points'])
        axes = [points[:, i].unique(sorted=True) for i in range(3)]
        field = uniform.new_full(tuple(len(axis) for axis in axes), float('nan'))
        index = tuple(torch.searchsorted(axis, points[:, i].contiguous()) for i, axis in enumerate(axes))
        field[index] = uniform.new_tensor(data['train_rates'])
    sampler = JointStanceDistribution.from_tuple_rates(
        uniform.new_tensor(data['points']), uniform.new_tensor(data['train_rates']),
        batch_size=batch_size,
        grid_axes=None if axes is None else [torch.as_tensor(a, device=uniform.device, dtype=uniform.dtype) for a in axes],
        grid_rates=None if field is None else torch.as_tensor(field, device=uniform.device, dtype=uniform.dtype))
    sampler.rates = rates
    eligible = (rates >= .95-1e-7) & supported[:, None]
    sampler.cumulative = eligible.long().cumsum(-1)
    sampler.count = sampler.cumulative[:, -1]
    sampler.valid = sampler.count > 0
    if is_clearance or 'start_angles_deg' in data:
        # Full-grid certified lower bounds; unobserved successes are never invented.
        sampler.margin_rates = rates
    if batch_size > 1 or start_angle_deg is not None:
        if uniform.ndim != 2 or uniform.shape[0] != batch_size:
            raise ValueError('Conditioned gap samples require [batch,candidates] draws')
        rows = torch.arange(batch_size, device=uniform.device)[:, None].expand_as(uniform).reshape(-1)
    else:
        rows = torch.zeros(uniform.numel(), device=uniform.device, dtype=torch.long)
    if start_xy is not None:
        if uniform.ndim != 2 or uniform.shape[0] != batch_size or start_xy.shape != (batch_size,2):
            raise ValueError('Runtime gap samples require [batch,candidates] draws and [batch,2] starts')
        # This mutates only this call's sampling subset, never published rates.
        sampler.prefer_forward_margin(start_xy)
        rows = torch.arange(batch_size,device=uniform.device)[:,None].expand_as(uniform).reshape(-1)
    values, _, _ = sampler.sample(rows, uniform.reshape(-1))
    return values.reshape(*uniform.shape, 3)


def distribution_metadata():
    data = distribution_data()
    return dict(kind='joint_tuple_support', file='gap_stance_distribution.json',
                tuple_count=len(data['points']), threshold=data['threshold'],
                condition_axes=data['condition_axes'], sha256=data['sha256'],
                condition_type=data.get('condition_type', 'door_angle_deg'),
                condition_clearance_m=data.get('condition_clearance_m'),
                measurement_height_m=data.get('measurement_height_m'),
                start_angles_deg=data.get('start_angles_deg'),
                qualified_tuple_counts=(None if 'train_rates_by_start_angle' not in data else
                    (np.asarray(data['train_rates_by_start_angle']) >= .95).sum(1).tolist()),
                width_range_m=data.get('width_range_m'),
                width_policy=data.get('width_policy'),
                typical_width_m=data.get('typical_width_m'),
                coordinate_frame=data.get('coordinate_frame'),
                source_fingerprint=data.get('source_fingerprint'),
                rate_semantics=data.get('rate_semantics'))
