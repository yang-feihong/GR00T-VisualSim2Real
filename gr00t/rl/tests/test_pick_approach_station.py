"""External approach geometry and installation into the common base/gaze paths."""

import pytest
import torch

from gr00t.rl.pick.approach_station import approach_station

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_height_ranges_line_front_distance_and_heading(device):
    height = torch.tensor([-0.1, 0, 0.2, 0.3, 0.4, 1.0], device=device)
    initial = torch.tensor([[1.0, -2.0]], device=device).expand(6, -1)
    target = initial + torch.tensor([3.0, 4.0], device=device)
    outline = torch.tensor([[0.48, -0.06, 0], [0.48, 0.06, 0], [-0.284, -0.1475, 0]], device=device)
    pose, report = approach_station(
        initial, target, height, torch.arange(6, device=device), outline
    )
    torch.testing.assert_close(
        report["front_gap_min_m"], torch.tensor([0.2, 0.2, 0.2, 0.3, 0.4, 0.4], device=device)
    )
    torch.testing.assert_close(
        report["front_gap_max_m"], torch.tensor([0.3, 0.3, 0.3, 0.4, 0.5, 0.5], device=device)
    )
    gap = report["sampled_front_gap_m"]
    assert (gap >= report["front_gap_min_m"] - 1e-7).all()
    assert (gap <= report["front_gap_max_m"] + 1e-7).all()
    direction = (target - initial) / 5
    offset = target - pose[:, :2]
    assert ((pose[:, 0] - initial[:, 0]) * 4 - (pose[:, 1] - initial[:, 1]) * 3).abs().max() < 2e-6
    assert ((pose[:, :2] - initial) * direction).sum(-1).min() > 0
    assert report["sampled_heading_offset_rad"].abs().max() <= torch.pi / 12
    c, s = pose[:, 2].cos(), pose[:, 2].sin()
    world_outline = torch.stack(
        (
            c[:, None] * outline[None, :, 0] - s[:, None] * outline[None, :, 1],
            s[:, None] * outline[None, :, 0] + c[:, None] * outline[None, :, 1],
        ),
        -1,
    )
    front = (world_outline * direction[:, None]).sum(-1).amax(-1)
    torch.testing.assert_close((offset * direction).sum(-1) - front, gap, atol=1e-6, rtol=1e-5)
    # Seed draws do not depend on batch order, translation, or unrelated environments.
    single, _ = approach_station(
        initial[3:4], target[3:4], height[3:4], torch.tensor([3], device=device), outline
    )
    torch.testing.assert_close(single[0], pose[3])
    translated, _ = approach_station(
        initial + 100, target + 100, height, torch.arange(6, device=device), outline
    )
    torch.testing.assert_close(translated[:, :2] - 100, pose[:, :2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(translated[:, 2], pose[:, 2])


def test_front_outline_comes_from_deployed_robot_collision_geometry():
    from gr00t.rl.pick.collision import ArmCollisionSamples

    collision = ArmCollisionSamples.from_robot_usd(device="cpu")
    points = collision.base_outline_points
    assert points.shape[1] == 3
    assert torch.isfinite(points).all()
    # Includes the front body extension, rather than treating the root as its front.
    assert 0.45 < float(points[:, 0].max()) < 0.55
