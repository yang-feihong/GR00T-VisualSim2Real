"""Shared exterior costs retain obstacle semantics, batching and derivatives."""
from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.auto_open.gripper_soft_region import GripperSoftRegion, soft_scene
from gr00t.rl.auto_open.ee_red_box_cover import BoxCover


def test_soft_scene_omits_only_panel_and_preserves_original_hard_scene():
    room = object()
    scene = NS(room=room, mesh_groups=[(0, 'panel'), (1, 'frame'), (2, 'handle')],
               box_groups=[(0, 'panel'), (3, 'static')])
    soft = soft_scene(scene, 0)
    assert soft.room is room
    assert soft.mesh_groups == [(1, 'frame'), (2, 'handle')]
    assert soft.box_groups == [(3, 'static')]
    assert scene.mesh_groups[0] == (0, 'panel')
    assert scene.box_groups[0] == (0, 'panel')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_shared_cost_batched_owners_matches_analytic_overlap_and_gradient():
    from gr00t.rl.tests.test_ee_red_boxes import box_scene
    scene = box_scene()
    cover = BoxCover(
        points=torch.zeros(1, 1, 3, device='cuda'),
        halves=torch.full((1, 1, 3), .005, device='cuda'),
        weights=torch.ones(1, 1, device='cuda'), local_axes=[1., 0., 0., 0.],
        angle_low=-1., angle_step=2., stats={})
    region = GripperSoftRegion(NS(_ee_red_box_cover=cover), scene,
                               torch.arange(3, device='cuda'), panel_index=0)
    owners = torch.tensor([2, 0, 2], device='cuda')
    local = torch.tensor([.024, .026, .05], device='cuda', dtype=torch.float64)
    p = scene.body[owners, 1, :3, None].transpose(1, 2).expand(-1, 3, -1).clone()
    p[:, :, 0] += local
    p.requires_grad_()
    q = torch.zeros(3, 3, 4, device='cuda'); q[..., 0] = 1.
    cost = region.select(owners).penalty(p, q, torch.zeros(3, 3, device='cuda'))
    expected = torch.tensor([.002541, .000361, 0.], device='cuda').expand(3, -1)
    torch.testing.assert_close(cost, expected, atol=2e-10, rtol=1e-4)
    cost.sum().backward()
    torch.testing.assert_close(p.grad[:, 0, 0], torch.full((3,), -2.242, device='cuda',
                                                        dtype=torch.float64), atol=2e-7, rtol=1e-4)
    torch.testing.assert_close(p.grad[:,1,0],torch.full((3,),-.038,device='cuda',dtype=torch.float64),atol=2e-7,rtol=1e-4)
    assert (p.grad[:,2] == 0).all()
