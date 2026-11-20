"""Side clearance uses only the first20mm and stays6mm above top-grasp support."""
import math
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick import reference_placement, straight_insertion
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.scene.batched_geometry import BatchedCompositeGeometry
from gr00t.rl.tests.test_prism_clearance import box


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    return request.param


def place(monkeypatch, device, geometry, *, bottom=-.048, top=.055, support=-.048,
          downward=True, support_normal=None, basket=None):
    points = torch.cartesian_prod(torch.tensor([-.02, .02], dtype=torch.float64, device=device),
                                 torch.tensor([-.02, .02], dtype=torch.float64, device=device),
                                 torch.tensor([bottom, top], dtype=torch.float64, device=device))[None]
    tips = points.new_tensor([[.1, 0, -.04], [.1, 0, .04]])
    monkeypatch.setattr(reference_placement, '_open_fingertips', lambda: tips)
    monkeypatch.setattr(reference_placement, '_open_gripper_points',
                        lambda: points.new_tensor([[.1, -.05, -.04], [.1, .05, .04]]))
    q = points.new_tensor([[math.sqrt(.5), 0, math.sqrt(.5), 0] if downward else [1, 0, 0, 0]])
    start = -_quat_rotate(q, tips.mean(0))
    obj = points.new_zeros(1, 13); obj[:, 3] = 1
    state = dict(root_states=obj, object_state=obj, support_z=points.new_tensor([support]))
    if support_normal is not None:
        state['support_normal_world'] = points.new_tensor([support_normal])
        state['support_point_world'] = points.new_tensor([[0, 0, support]])
    result, detail = straight_insertion.plane_side_placement(
        state, world_points=points, points=points, mask=torch.ones(points.shape[:2], dtype=torch.bool, device=device),
        q=q, start=start, axis=_quat_rotate(q, points.new_tensor([1., 0, 0])), obstacle_geometry=geometry, basket=basket)
    return result-start, detail


def test_seed4_height_example_is_only_35_to55mm(monkeypatch, device):
    below = box(device, [-.5, -.5, -.1], [.5, .5, -.043])
    wall = box(device, [.035, .015, .006], [.04, .017, .05])
    shift, d = place(monkeypatch, device, BatchedCompositeGeometry([below, wall]))
    interval = d['start_prism_axial_interval_m']
    torch.testing.assert_close(interval, interval.new_tensor([[-.055, -.035]]), atol=1e-9, rtol=0)
    gaps = d['start_plane_side_gaps_m']
    assert torch.isinf(gaps[0, 0])
    torch.testing.assert_close(gaps[0, 1], gaps.new_tensor(.015), atol=2e-6, rtol=0)
    torch.testing.assert_close(shift, shift.new_tensor([[-.0125, 0, 0]]), atol=2e-6, rtol=0)
    assert not d['start_plane_side_conflict'].any()


@pytest.mark.parametrize('below_top', [-.05, -.048, -.043, -.03, .003])
def test_lower_bumps_cannot_zero_side_gaps(monkeypatch, device, below_top):
    # Below the requested35mm search floor, including bumps above the support.
    below = box(device, [-.5, -.5, -.1], [.5, .5, below_top])
    shift, d = place(monkeypatch, device, below)
    assert torch.isinf(d['start_plane_side_gaps_m']).all()
    torch.testing.assert_close(shift, torch.zeros_like(shift))


def test_short_object_uses_support_plus6mm(monkeypatch, device):
    below = box(device, [-.5, -.5, -.1], [.5, .5, .005])
    wall = box(device, [.035, .015, .007], [.04, .017, .009])
    _, d = place(monkeypatch, device, BatchedCompositeGeometry([below, wall]), bottom=0, top=.01, support=0)
    torch.testing.assert_close(d['start_prism_axial_interval_m'], d['start_prism_axial_interval_m'].new_tensor([[-.01, -.006]]), atol=1e-9, rtol=0)
    assert torch.isinf(d['start_plane_side_gaps_m'][0, 0])
    torch.testing.assert_close(d['start_plane_side_gaps_m'][0, 1], d['start_plane_side_gaps_m'].new_tensor(.015), atol=2e-6, rtol=0)


def test_too_short_for6mm_has_no_search_volume(monkeypatch, device):
    geom = box(device, [.03, -.1, 0], [.04, .1, .01])
    shift, d = place(monkeypatch, device, geom, bottom=0, top=.005, support=0)
    assert torch.isinf(d['start_plane_side_gaps_m']).all()
    assert (d['start_prism_axial_interval_m'][:, 1] == d['start_prism_axial_interval_m'][:, 0]).all()
    torch.testing.assert_close(shift, torch.zeros_like(shift))


def test_side_grasp_caps_depth_without_applying_top_support_rule(monkeypatch, device):
    geom = box(device, [-.1, -.1, -.1], [-.09, .1, .1])
    _, d = place(monkeypatch, device, geom, support=10, downward=False)
    torch.testing.assert_close(d['start_prism_axial_interval_m'], d['start_prism_axial_interval_m'].new_tensor([[-.02, 0.]]), atol=1e-9, rtol=0)


def test_tilted_support_uses_existing_support_plane(monkeypatch, device):
    geom = box(device, [-.5, -.5, -.1], [.5, .5, -.01])
    tilt = .1
    _, d = place(monkeypatch, device, geom, bottom=0, top=.01, support=0,
                 support_normal=[math.sin(tilt), 0, math.cos(tilt)])
    upper = d['start_prism_axial_interval_m'][0, 1]
    torch.testing.assert_close(upper, upper.new_tensor(-.006/math.cos(tilt)), atol=1e-9, rtol=0)


@pytest.mark.parametrize('basket_task', [False, True])
def test_props_and_room_are_not_replaced_by_basket_only_query(monkeypatch, device, basket_task):
    wall = box(device, [.20, -.1, .006], [.21, .1, .05])
    # An off-centre prop is inside the jaw-width slab, like seed46's can.
    prop = box(device, [.035, .015, .006], [.04, .017, .05])
    room = box(device, [-.06, -.05, .006], [-.055, -.03, .05])
    full_scene = BatchedCompositeGeometry([wall, prop, room])
    basket = SimpleNamespace(geometry=wall) if basket_task else None
    _, detail = place(monkeypatch, device, full_scene, basket=basket)
    torch.testing.assert_close(detail['start_plane_side_gaps_m'],
        torch.tensor([[.035, .015]], dtype=torch.float64, device=device), atol=2e-6, rtol=0)
