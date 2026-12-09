import numpy as np
from shapely.affinity import rotate
from shapely.geometry import box

from gr00t.rl.scene.support_position_groups import (
    extent_witness, native_geometry, reference_component_groups,
)


def test_native_strip_rejoins_reference_neighbours_without_adding_positions():
    cells = np.array([[0, 0], [2, 1], [4, 2], [6, 3], [8, 4]])
    ids = np.arange(1, 6)
    groups, links = reference_component_groups(
        cells, np.zeros(5), ids, set(ids), .00625, .05, .006)
    assert groups == [[1, 2, 3, 4, 5]]
    assert links
    assert extent_witness(cells, np.ones(5, bool), .00625, .05)[
        'has_reference_separated_positions']


def test_wide_source_fragments_cannot_borrow_each_others_freedom():
    cells = np.array([[0, 0], [2, 1], [4, 2]])
    points = cells[:, ::-1] * .00625
    proof = native_geometry(box(-.1, -.1, .5, .5), points,
                            np.ones(3, bool), .00625, .05)
    assert not proof['native_narrow']
    groups, links = reference_component_groups(
        cells, np.zeros(3), [1, 2, 3], set(), .00625, .05, .006)
    assert groups == [[1], [2], [3]] and not links


def test_height_discontinuity_and_reference_gap_do_not_join():
    groups, links = reference_component_groups(
        [[0, 0], [1, 0], [20, 0]], [0., .006, .006],
        [1, 2, 3], {1, 2, 3}, .00625, .05, .006)
    assert groups == [[1], [2], [3]] and not links


def test_short_fragments_can_be_native_narrow_before_group_travel_check():
    source = rotate(box(-.4, -.035, .4, .035), 71, origin=(0, 0))
    proof = native_geometry(source, np.array([[0., 0.]]),
                            np.ones(1, bool), .00625, .05)
    assert proof['confirmed'] and proof['native_narrow']
    assert not proof['has_longitudinal_freedom']


def test_jitter_open_endpoints_do_not_claim_attained_equal_separation():
    cells = np.array([[0, 0], [0, 7]])
    assert not extent_witness(cells, [False, False], .00625, .05)[
        'has_reference_separated_positions']
    assert extent_witness([[0, 0], [0, 8]], [True, True], .00625, .05)[
        'has_reference_separated_positions']
