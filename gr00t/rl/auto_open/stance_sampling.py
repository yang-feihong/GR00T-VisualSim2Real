"""Sample intact feasible x/y/yaw tuples from the complete offline stance table.

No rectangular region or independent marginal sampling is used. Height linearly
interpolates the recorded per-tuple rates; this is a lookup estimate, not a fresh
IK or collision check. The bundled rates retain the target geometry and IK criterion recorded at publication.
"""
from gr00t.rl.startup_timing import startup_phase, get_startup_timing, timed_call
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch


@lru_cache(maxsize=1)
@startup_phase('precompute.stance_table_read_validate')
def _distribution_data():
    from gr00t.rl.auto_open.stance_table.validation import validate_bundle
    get_startup_timing().mark('stance_table_cache',outcome='lru_miss')
    timed_call('precompute.stance_bundle_validate',validate_bundle)
    with get_startup_timing().phase('precompute.stance_npz_read_decompress'):
        with np.load(Path(__file__).with_name('stance_distribution.npz')) as data:
            return {key: data[key].copy() for key in data.files}


class JointStanceDistribution:
    @classmethod
    def from_tuple_rates(cls, points, rates, *, batch_size=1, grid_axes=None, grid_rates=None):
        """Use the same whole-tuple sampler for a prior without height axes."""
        result = cls.__new__(cls)
        result.points = points
        result.rates = rates[None].expand(batch_size,-1)
        result.grid_axes = grid_axes
        result.margin_rates = (None if grid_rates is None else
                               grid_rates.reshape(1,-1).expand(batch_size,-1))
        result.cumulative = (result.rates >= .95-1e-7).long().cumsum(-1)
        result.count = result.cumulative[:, -1]
        result.valid = result.count > 0
        return result

    def __init__(self, height, motion):
        data = _distribution_data()
        modes = data['motions'].tolist()
        if motion not in modes:
            raise ValueError(f'Unknown door motion: {motion}')
        heights = height.new_tensor(data['heights'])
        self.points = torch.cartesian_prod(*(height.new_tensor(data[key])
                                            for key in ('x', 'y', 'yaw')))
        rates = height.new_tensor(data['rates'][:, modes.index(motion)]).flatten(1)
        upper = torch.searchsorted(heights, height.contiguous(), right=True).clamp(1, len(heights)-1)
        fraction = ((height-heights[upper-1])/(heights[upper]-heights[upper-1])).clamp(0, 1)
        self.rates = torch.lerp(rates[upper-1], rates[upper], fraction[:, None])
        self.grid_axes = [height.new_tensor(data[k]) for k in ('x','y','yaw')]
        self.margin_rates = self.rates
        supported = torch.isfinite(height) & (height >= heights[0]) & (height <= heights[-1])
        eligible = (self.rates >= .95-1e-7) & supported[:, None]
        self.cumulative = eligible.long().cumsum(-1)
        self.count = self.cumulative[:, -1]
        self.valid = self.count > 0

    def prefer_forward_margin(self, start_xy, margin_m=.06, yaw_margin_deg=2.):
        """Prefer 6cm forward room with ±2° yaw tolerance; sample uniformly."""
        from torch.nn.functional import grid_sample

        axes = self.grid_axes
        if axes is None or self.margin_rates is None:
            raise ValueError('Forward-margin selection requires the original joint rate field')
        lower, upper = (torch.stack([a[i] for a in axes]) for i in (0, -1))
        direction = self.points[None, :, :2] - start_xy[:, None]
        direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        probe = self.points[None, :, None, None].expand(len(start_xy), -1, 3, 3, -1).clone()
        probe[..., :2] += direction[:, :, None, None] * self.points.new_tensor([0., .5, 1.])[None, None, :, None, None] * margin_m
        probe[..., 2] += self.points.new_tensor([-1., 0., 1.])[None, None, None, :] * yaw_margin_deg
        probe = probe.flatten(2, 3)
        grid = (2*(probe-lower)/(upper-lower)-1).flip(-1)
        field = self.margin_rates.reshape(len(start_xy), 1, *(len(a) for a in axes))
        rates = grid_sample(field, grid.clamp(-1, 1).unsqueeze(-2),
                            align_corners=True, mode='bilinear')[:, 0, :, :, 0]
        eligible = (self.rates >= .95-1e-7) & self.valid[:, None]
        preferred = eligible & ((rates >= .95-1e-7) & (grid.abs() <= 1+1e-6).all(-1)).all(-1)
        selected = torch.where(preferred.any(-1, keepdim=True), preferred, eligible)
        self.cumulative = selected.long().cumsum(-1)
        self.count = self.cumulative[:, -1]

    def sample(self, rows, uniform):
        """Uniformly choose a whole eligible tuple, preserving its correlations."""
        target = (uniform*self.count[rows]).floor().long()
        index = torch.searchsorted(self.cumulative[rows].contiguous(),
                                   target[:, None].contiguous(), right=True)[:, 0]
        index = index.clamp_max(len(self.points)-1)
        values = self.points[index].clone()
        values[~self.valid[rows]] = torch.nan
        return values, index, self.rates[rows, index]

    def contains(self, coordinates, *, minimum_rate=.95, rows=None):
        """Query the joint rate field at continuous x/y/yaw (metres/degrees).

        Use the same trilinear field interpolation as forward-margin sampling;
        all coordinates belong to one tuple. Outside-table queries are invalid.
        """
        from torch.nn.functional import grid_sample
        if self.grid_axes is None or self.margin_rates is None:
            raise ValueError('Continuous stance queries require the joint rate field')
        lower, upper = (torch.stack([a[i] for a in self.grid_axes]) for i in (0, -1))
        grid = (2*(coordinates-lower)/(upper-lower)-1).flip(-1)
        finite = torch.isfinite(grid).all(-1)
        rates = self.margin_rates if rows is None else self.margin_rates[rows]
        valid = self.valid if rows is None else self.valid[rows]
        field = rates.reshape(len(coordinates), 1,
                                          *(len(a) for a in self.grid_axes))
        rate = grid_sample(field, torch.nan_to_num(grid).clamp(-1, 1).reshape(len(grid), -1, 1, 1, 3),
                           align_corners=True, mode='bilinear')[:, 0, :, 0, 0].reshape(grid.shape[:-1])
        valid = valid.reshape((len(grid),) + (1,) * (finite.ndim - 1))
        return finite & (grid.abs() <= 1+1e-6).all(-1) & valid & (rate >= minimum_rate-1e-7)

    def contains_with_margin(self, coordinates, *, rows=None, position_margin_m=.03,
                             yaw_margin_deg=3.):
        """Require the 27 neighbouring x/y/yaw probes, not just a boundary point."""
        offsets = torch.cartesian_prod(*(coordinates.new_tensor([-v, 0., v])
            for v in (position_margin_m, position_margin_m, yaw_margin_deg)))
        return self.contains(coordinates[:, None] + offsets, rows=rows).all(-1)
