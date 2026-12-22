import copy

import numpy as np
import pytest
import torch

from gr00t.rl.manual_doors.runtime import scene_slot_origins
from gr00t.rl.data_collection.replay import align_world_fixed_anchor_snapshots


@pytest.mark.parametrize('count', [1, 4, 8, 48])
def test_scene_pool_is_separated_and_keeps_contact_precision(count):
    origins = scene_slot_origins(count, 250.)
    assert origins.shape == (count, 3)
    assert origins.abs().max() <= 1000.
    if count > 1:
        distances = torch.cdist(origins, origins)
        distances.fill_diagonal_(float('inf'))
        assert distances.min() >= 250.
    assert torch.equal(origins[:, 2], torch.zeros(count))


def snapshot(position, body0=False):
    return {'prims': [dict(path='/Door/Fixed', type='PhysicsFixedJoint',
        attributes={'physics:localPos0': position},
        relationships={'physics:body0': ['/Body']} if body0 else {})]}


def test_fixed_world_anchor_replay_checks_translation_and_rejects_drift():
    expected = snapshot([-7254.5009765625, -1495.4532470703125, 0.])
    original = copy.deepcopy(expected)
    actual = snapshot([-129.50104, -120.45326, 0.])
    align_world_fixed_anchor_snapshots(actual, expected,
        np.array([-7250., -1500., 0.]), np.array([-125., -125., 0.]))
    assert actual == expected == original
    with pytest.raises(RuntimeError, match='anchor changed'):
        align_world_fixed_anchor_snapshots(snapshot([-129.4, -120.45326, 0.]), expected,
            np.array([-7250., -1500., 0.]), np.array([-125., -125., 0.]))


def test_body_relative_anchor_is_not_translated_or_hidden():
    actual, expected = snapshot([1., 0., 0.], True), snapshot([2., 0., 0.], True)
    align_world_fixed_anchor_snapshots(actual, expected, np.zeros(3), np.ones(3))
    assert actual != expected
    assert actual['prims'][0]['attributes']['physics:localPos0'] == [1., 0., 0.]
