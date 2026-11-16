from gr00t.rl.robot_control.precision import planning_tensor
"""Release pose height uses scene ground for every wrist and location option."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick.transfer import release_pose, release_ee_height
from gr00t.rl.pick.grasp_rules import wrist_tilt_bank
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@pytest.mark.parametrize('top', [False, True])
@pytest.mark.parametrize('nearby', [False, True])
def test_all_release_wrists_and_offsets_obey_scene_relative_height_floor(top, nearby):
    delta, _ = wrist_tilt_bank(torch.zeros(1, 3))
    base = torch.tensor([2**-.5, 0., 2**-.5, 0.]) if top else torch.tensor([1., 0., 0., 0.])
    q = _quat_multiply(base.expand(len(delta), -1), delta).repeat(4, 1)
    count = len(q)
    ground = torch.tensor([0., 2., 0., 2.]).repeat_interleave(len(delta))
    surface = ground + torch.tensor([0., 0., .5, .5]).repeat_interleave(len(delta))
    object_state = torch.zeros(count, 13);object_state[:, 3] = 1
    state = {'object_state': object_state, 'ee_pos': torch.zeros(count, 3),
             'ee_orn': torch.tensor([1., 0., 0., 0.]).expand(count, -1)}
    held = torch.cartesian_prod(*[torch.tensor([-.02, .02])]*3)[None].expand(count, -1, -1)
    mask = torch.ones(count, 8, dtype=torch.bool)
    sweep = torch.tensor([[-.01, -.01, -.01], [.01, .01, .01]])
    collision = SimpleNamespace(_release_closing_sweep=sweep)
    destination = torch.stack((surface*0 + 1., surface*0 - 1., surface+.02), -1)
    offset = torch.stack((torch.linspace(-.03, .03, count), torch.linspace(.03, -.03, count)), -1) if nearby else None
    end, world = release_pose(state, held, mask, destination, surface, q, collision,
                              offset, ground_z=ground)
    assert (end[:, 2] >= ground.double() + .30).all()
    # Preserve the geometric release clearance when it already demands >30cm.
    height = world[..., 2].amax(-1)-world[..., 2].amin(-1)
    object_height = torch.where(_quat_rotate(q, q.new_tensor([1., 0., 0.]))[:, 2].abs()<.7, 0., height)
    original = release_ee_height(surface, world[..., 2].amin(-1), q, sweep, object_height)
    high = original > ground.double()+.30
    assert high.any() and (~high).any()
    torch.testing.assert_close(end[high, 2], original[high])
    torch.testing.assert_close(end[~high, 2], (ground.double()+.30)[~high])
    torch.testing.assert_close(end[:, :2], planning_tensor(destination[:, :2] + (offset if nearby else 0)))
