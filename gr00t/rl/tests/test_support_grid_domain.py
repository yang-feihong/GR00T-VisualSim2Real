import numpy as np
import pytest
from gr00t.rl.scene.support_grid_domain import support_grid_domain


def test_sill_outside_floor_domain_gets_full_probe_halo_and_keeps_old_lattice():
    old = dict(x0=-1., y0=-1., step_m=.00625, shape=[321, 321])
    new, evidence = support_grid_domain(old, [-1., -1.], [1., 1.16])
    offset = np.array(evidence['old_grid_offset_yx'])
    assert new['shape'][0] > old['shape'][0]
    for y, x in [(0, 0), (170, 90), (320, 320)]:
        np.testing.assert_allclose(
            [new['x0']+(x+offset[1])*new['step_m'],
             new['y0']+(y+offset[0])*new['step_m']],
            [old['x0']+x*old['step_m'], old['y0']+y*old['step_m']], atol=1e-14)
    assert new['y0']+(new['shape'][0]-1-4)*new['step_m'] >= 1.16


def test_existing_complete_domain_is_not_shrunk_or_shifted():
    old = dict(x0=-2., y0=-2., step_m=.01, shape=[401, 401])
    new, evidence = support_grid_domain(old, [-1., -1.], [1., 1.])
    assert new == old
    assert evidence['old_grid_offset_yx'] == [0, 0]


def test_resource_limit_does_not_fall_back_to_truncated_floor_bounds():
    old = dict(x0=0., y0=0., step_m=.01, shape=[101, 101])
    with pytest.raises(ValueError, match='instead of clipping'):
        support_grid_domain(old, [0., 0.], [100., 100.], maximum_cells=20_000)


def test_query_envelope_includes_window_outside_floor_but_not_remote_unroomed_fragments():
    from shapely.geometry import box, mapping
    from gr00t.rl.scene.support_grid_domain import structured_query_bounds
    rooms = [dict(type_confirmed=True, geometry=mapping(box(0, 0, 4, 4)))]
    entities = [dict(raw_class='window', footprint=mapping(box(1, 4.1, 3, 4.2))),
                dict(raw_class='window', footprint=mapping(box(1, 264, 3, 265))),
                dict(raw_class='unknown', footprint=mapping(box(-23, 126, -22, 127)))]
    lower, upper = structured_query_bounds(rooms, entities, .35)
    np.testing.assert_allclose(lower, [0, 0])
    np.testing.assert_allclose(upper, [4, 4.55])
