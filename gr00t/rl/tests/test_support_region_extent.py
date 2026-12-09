import numpy as np
from gr00t.rl.scene.support_region_extent import inspect_sampling_extent


def test_long_narrow_sill_has_position_diversity():
    mask = np.ones((1, 21), bool)
    result = inspect_sampling_extent(mask, mask, .00625, .05)
    assert result['has_reference_separated_positions']
    assert result['components'][0]['witness']['separation_m'] == .125


def test_dense_fixed_pocket_is_not_many_independent_positions():
    mask = np.ones((6, 6), bool)
    result = inspect_sampling_extent(mask, mask, .00625, .05)
    assert not result['has_reference_separated_positions']
    assert result['components_without_position_diversity'] == 1


def test_coarse_cell_with_certified_jitter_has_continuous_freedom():
    mask = np.ones((1, 1), bool)
    assert inspect_sampling_extent(mask, ~mask, .1, .05)['has_reference_separated_positions']
    assert not inspect_sampling_extent(mask, mask, .1, .05)['has_reference_separated_positions']


def test_large_component_does_not_hide_disconnected_remnant():
    mask = np.zeros((10, 30), bool)
    mask[0, :20] = True
    mask[9, 29] = True
    result = inspect_sampling_extent(mask, mask, .00625, .05)
    assert result['has_reference_separated_positions']
    assert result['components_without_position_diversity'] == 1
    assert len(result['components']) == 2


def test_open_cell_limit_is_not_a_positive_probability_diversity_witness():
    # Real0049: 8 columns at 6.25mm. Floating subtraction at offset194
    # yielded .050000000000000044m, although only excluded cell endpoints
    # could be 5cm apart. Moving the same component must not alter admission.
    for offset in (0, 194, 1000):
        mask = np.zeros((2, offset+8), bool)
        mask[:, offset:offset+8] = True
        result = inspect_sampling_extent(mask, np.zeros_like(mask), .00625, .05)
        assert not result['has_reference_separated_positions']


def test_fixed_grid_positions_at_reference_separation_are_real_draws():
    mask = np.ones((1, 9), bool)
    result = inspect_sampling_extent(mask, mask, .00625, .05)
    assert result['has_reference_separated_positions']
    assert result['components'][0]['witness']['construction'] == 'two_fixed_centers'
