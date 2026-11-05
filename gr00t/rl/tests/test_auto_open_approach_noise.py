"""Approach heading variation must preserve the predicted gripper position."""

import pytest
import torch

from gr00t.rl.auto_open.control import approach_targets_gpu, through_forward_targets_gpu


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def rotate(vector, angle):
    c, s = angle.cos(), angle.sin()
    x, y = vector.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def inputs(device):
    current_yaw = torch.tensor([.7, -1.2, 2.4, -.4], device=device)
    roots = torch.zeros(4, 13, device=device)
    roots[:, :2] = torch.tensor([[2., 3.], [-4., 1.], [.2, -.8], [-1., 2.]], device=device)
    roots[:, 3] = (current_yaw / 2).cos()
    roots[:, 6] = (current_yaw / 2).sin()
    arm_offset = torch.tensor([[.5, .1], [.3, -.2], [.6, 0.], [.4, .12]], device=device)
    ee = roots[:, :3].clone()
    ee[:, :2] += rotate(arm_offset, current_yaw)
    normal = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], device=device)
    nominal = torch.tensor([[.85, 0.], [-.85, 0.], [0., .85], [0., -.85]], device=device)
    seeds = torch.tensor([1700, 1701, 1702, 1703], device=device)
    return dict(root_states=roots, ee_pos=ee), nominal, normal, seeds, arm_offset


@pytest.mark.parametrize("translation", [False, True])
def test_heading_preserves_gripper_target_with_independent_translation(device, translation):
    state, nominal, normal, seeds, arm_offset = inputs(device)
    bounds = torch.tensor([.04, .03, .3] if translation else [0., 0., .3], device=device).expand(4, -1)
    xy, yaw, nominal_yaw, record = approach_targets_gpu(state, nominal, normal, seeds, bounds)
    delta = record["semantic_delta"]
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
    shifted_gripper = (
        nominal + rotate(arm_offset, nominal_yaw)
        + delta[:, :1] * normal + delta[:, 1:2] * tangent
    )
    actual_gripper = xy + rotate(arm_offset, yaw)
    torch.testing.assert_close(actual_gripper, shifted_gripper, atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(record["pivot_world_xy_m"], shifted_gripper)
    assert torch.all(delta.abs() <= bounds)
    assert torch.any((xy - nominal).abs() > .001)
    assert xy.device == state["root_states"].device


def test_normal_noise_only_moves_away_from_door_for_all_door_directions(device):
    state, nominal, normal, seeds, _ = inputs(device)
    bounds = torch.tensor([[.03, 0., 0.]], device=device).expand(4, -1)
    xy, yaw, nominal_yaw, record = approach_targets_gpu(state, nominal, normal, seeds, bounds)
    displacement = xy - nominal
    distance_increase = (displacement * normal).sum(-1)
    assert torch.all(distance_increase >= 0.0)
    assert torch.all(distance_increase <= .03)
    assert torch.all(distance_increase > 0.0)
    torch.testing.assert_close(displacement, distance_increase[:, None] * normal)
    torch.testing.assert_close(distance_increase, record["semantic_delta"][:, 0])
    torch.testing.assert_close(yaw, nominal_yaw)


def test_zero_noise_keeps_exact_nominal_target(device):
    state, nominal, normal, seeds, _ = inputs(device)
    xy, yaw, nominal_yaw, _ = approach_targets_gpu(
        state, nominal, normal, seeds, torch.zeros(4, 3, device=device)
    )
    assert torch.equal(xy, nominal)
    assert torch.equal(yaw, nominal_yaw)


def test_through_extension_is_forward_only_and_batch_independent(device):
    _, nominal, forward, seeds, _ = inputs(device)
    bounds = torch.tensor([.2, .2, .2, 0.], device=device)
    target, delta = through_forward_targets_gpu(nominal, forward, seeds, bounds)
    progress = ((target - nominal) * forward).sum(-1)
    assert torch.all(progress >= 0.)
    assert torch.all(progress <= bounds)
    assert torch.all(progress[:3] > 0.)
    torch.testing.assert_close(progress, delta)
    assert torch.equal(target[3], nominal[3])
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    torch.testing.assert_close(((target - nominal) * lateral).sum(-1), torch.zeros_like(delta))
    order = torch.tensor([2, 0], device=device)
    sparse_target, sparse_delta = through_forward_targets_gpu(
        nominal[order], forward[order], seeds[order], bounds[order],
    )
    torch.testing.assert_close(target[order], sparse_target, atol=0, rtol=0)
    torch.testing.assert_close(delta[order], sparse_delta, atol=0, rtol=0)


def test_samples_and_compensation_do_not_depend_on_batch_order(device):
    state, nominal, normal, seeds, _ = inputs(device)
    bounds = torch.tensor([[.04, .03, .3]], device=device).expand(4, -1)
    full = approach_targets_gpu(state, nominal, normal, seeds, bounds)
    order = torch.tensor([3, 1], device=device)
    subset = approach_targets_gpu(
        {key: value[order] for key, value in state.items()},
        nominal[order], normal[order], seeds[order], bounds[order],
    )
    for complete, sparse in zip(full[:3], subset[:3]):
        torch.testing.assert_close(complete[order], sparse, atol=0, rtol=0)
