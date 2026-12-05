"""Reject narrow support during placement sampling, before physics admission."""

import pytest
import torch

from gr00t.rl.pick.randomization import PickRandomizationConfig, _evaluate_candidates
from gr00t.rl.pick.support_features import flat_support_probe_mask, flat_support_probe_origins


class StripSurface:
    device = torch.device('cpu')

    def __init__(self, width, *, hole=False):
        self.width, self.hole = width, hole

    def rays(self, origins, ends):
        on_top = (origins[..., 0].abs() <= self.width / 2 + 1e-7) & (origins[..., 2] > 1)
        if self.hole:
            on_top &= (origins[..., 0] - 0.00625).abs() > 0.001
        hits = origins.clone()
        hits[..., 2] = torch.where(on_top, 0.8, 0.0)
        normals = torch.zeros_like(hits)
        normals[..., 2] = 1
        self.last_hit_types = torch.where(on_top, 2, 0)
        return hits, normals, (hits - origins).norm(dim=-1)

    def visible(self, origins, ends):
        return torch.ones(origins.shape[:-1], dtype=torch.bool)


class ClearOccupancy:
    def free(self, positions, **kwargs):
        return torch.ones(positions.shape[:-1], dtype=torch.bool)

    contains = free

    def segment_clear(self, start, end):
        return self.free(start)


@pytest.mark.parametrize('width,accepted', [(0.01367, False), (0.049, False), (0.05, True), (0.08, True)])
def test_target_sampling_excludes_narrow_support_before_selection(width, accepted):
    random = torch.full((1, 8), 0.5)
    random[:, 3] = 0.5
    contacts = torch.tensor([[[-0.002, -0.002, 0], [-0.002, 0.002, 0],
                              [0.002, -0.002, 0], [0.002, 0.002, 0]]])
    result = _evaluate_candidates(
        StripSurface(width), ClearOccupancy(),
        (random, torch.tensor([[-0.6, 0.0]]), torch.zeros(1), torch.tensor([[1.0, 0.0]]),
         torch.zeros(1, 2), torch.tensor([[0.0183, 0.0183, 0.1164]])),
        PickRandomizationConfig(), support_contacts=contacts, support_centers=torch.zeros(1, 3),
        starts=(torch.tensor([[-1.5, 0.0]]), torch.zeros(1), torch.ones(1, dtype=torch.bool)),
    )
    assert bool(result['checks']['flat_support_width_at_least_5cm'][0]) is accepted
    assert bool(result['checks']['valid'][0]) is accepted


def test_width_probe_checks_interior_not_only_bounding_edges():
    surface = StripSurface(0.2, hole=True)
    origins = torch.tensor([[0.0, 0.0, 1.35]])
    probes = flat_support_probe_origins(origins)
    ends = probes.clone()
    ends[..., 2] = -0.2
    hits, normals, _ = surface.rays(probes, ends)
    assert not flat_support_probe_mask(hits, normals, torch.tensor([0.8])).any()


def test_distractor_sampling_also_excludes_narrow_strips():
    from gr00t.rl.pick.distractors import sample_nearby_objects
    from gr00t.rl.tests.test_pick_distractors import Surfaces, episode

    class NarrowStrips(Surfaces):
        def rays(self, origins, targets):
            hits, normals, distance = super().rays(origins, targets)
            # Periodic 4cm flat strips separated by lower surfaces.
            on_strip = torch.remainder(origins[..., 1] + 0.02, 0.08) <= 0.04
            hits[..., 2] = torch.where(on_strip, hits[..., 2], hits[..., 2] - 0.1)
            return hits, normals, distance

    assets = [{'name': '015_peach', 'size_m': [0.005, 0.005, 0.02]}]
    _, diagnostics = sample_nearby_objects(episode(), assets, NarrowStrips(), count=1)
    assert diagnostics['placed_count'] == 0


def test_geometric_preparation_does_not_predict_balance_from_bottom_band():
    # Same failure shape as seed35: COM lies outside the raw bottom-band probes,
    # but the full planar support can receive the object as it physically settles.
    contacts = torch.tensor([[[.01, -.006, 0.], [.02, -.006, 0.],
                              [.02, .006, 0.], [.01, .006, 0.]]])
    random = torch.full((1, 8), .5)
    proposals = (random, torch.tensor([[-.6, 0.]]), torch.zeros(1),
                 torch.tensor([[1., 0.]]), torch.zeros(1, 2), torch.tensor([[.15, .07, .07]]))
    def evaluate(width, center):
        return _evaluate_candidates(StripSurface(width), ClearOccupancy(), proposals,
            PickRandomizationConfig(), support_contacts=contacts, support_centers=center,
            starts=(torch.tensor([[-1.5, 0.]]), torch.zeros(1), torch.ones(1, dtype=torch.bool)))
    assert evaluate(.20, torch.tensor([[-.01, 0., 0.]]))['checks']['flat_supported'].all()
    # Retain the existing minimum surface width and actual COM support ray.
    assert not evaluate(.04, torch.tensor([[-.01, 0., 0.]]))['checks']['flat_supported'].any()
    assert not evaluate(.20, torch.tensor([[.15, 0., 0.]]))['checks']['flat_supported'].any()
