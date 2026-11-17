"""Scalar randomization must not depend on batch order or global RNG state."""
from types import SimpleNamespace

import numpy as np
import pytest

from gr00t.rl.scene.door_parameters import physics_recipe, sample_hinge_resistance, sample_native_door_physics


def config(seed=1700, **overrides):
    values = dict(random_seed=seed, rand_door_width=.9, rand_door_height=2.,
        rand_door_handle_height=1., rand_door_handle_width=.1,
        door_weight=(70., 120.), rand_door_weight=None,
        rand_door_handle_type=None, door_handle_type=['lever'],
        rand_door_open_lr=None, door_open_lr=['left'],
        rand_door_open_io=None, door_open_io=['in'],
        rand_total_wall_height=None, rand_axle_length=None, rand_handle_length=None,
        rand_hook_length=None, rand_handle_radius=None, rand_spawn_hook=None,
        rand_hinge_joint_friction=None, rand_hinge_drive_damping=None,
        rand_hinge_drive_max_force=None, rand_handle_drive_max_force=None,
        hinge_resistance_mixture=[(.8, (.0001, .001), (.2, .8), (.05, .15)),
                                  (.2, (.001, .002), (1., 2.), (.2, .4))])
    values.update(overrides)
    return SimpleNamespace(**values)


def test_local_stream_preserves_global_rng_and_batch_independence():
    state = np.random.get_state()
    expected = {seed: sample_native_door_physics(config(seed)) for seed in range(32)}
    after = np.random.get_state()
    assert state[0] == after[0]
    assert np.array_equal(state[1], after[1])
    assert state[2:] == after[2:]
    for seed in reversed(range(32)):
        assert sample_native_door_physics(config(seed)) == expected[seed]
    assert len({r['doorWeight'] for r in expected.values()}) == 32


def test_explicit_physics_overrides_are_preserved():
    result = sample_native_door_physics(config(rand_door_weight=25.,
        rand_hinge_joint_friction=.003, rand_hinge_drive_damping=.4,
        rand_hinge_drive_max_force=.7, rand_handle_drive_max_force=1.3))
    assert result['doorWeight'] == 25.
    assert result['hingeJointFriction'] == .003
    assert result['hingeDriveDamping'] == .4
    assert result['hingeDriveMaxForce'] == .7
    assert result['handleDriveMaxForce'] == 1.3


def test_asset_recipe_roundtrip_keeps_scalar_sampling_and_contains_no_geometry():
    import json
    cfg = config()
    recipe = json.loads(json.dumps(physics_recipe(cfg)))
    restored = SimpleNamespace(**recipe['parameters'], random_seed=cfg.random_seed)
    assert sample_native_door_physics(restored) == sample_native_door_physics(cfg)
    assert 'random_seed' not in recipe['parameters']
    assert not any('mesh' in name or 'geometry' in name for name in recipe['parameters'])


@pytest.mark.parametrize('name', ['random_seed', 'rand_door_width', 'rand_door_height',
                                'rand_door_handle_height', 'rand_door_handle_width'])
def test_unfitted_templates_are_rejected(name):
    with pytest.raises(ValueError, match='fitted dimensions'):
        sample_native_door_physics(config(**{name: None}))


@pytest.mark.parametrize('mixture', [[], [(-1., (0., 1.), (0., 1.), (0., 1.))],
                                  [(1., (-1., 0.), (0., 1.), (0., 1.))]])
def test_invalid_hinge_mixtures_are_rejected(mixture):
    with pytest.raises(ValueError):
        sample_hinge_resistance(SimpleNamespace(hinge_resistance_mixture=mixture), np.random.RandomState(0))
