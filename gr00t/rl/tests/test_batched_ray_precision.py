"""Explicit absence and distant real frames preserve collision-query semantics."""
import pytest
import torch

from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry, BatchedCompositeGeometry
from gr00t.rl.scene.scene_geometry import static_scene_geometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU spatial queries')


@pytest.mark.parametrize('backend', ['native', 'packet'])
def test_short_rays_preserve_length_with_far_away_rigid_frames(backend):
    points = torch.tensor([[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]], device='cuda')
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], device='cuda')
    mesh = static_scene_geometry(points, faces, 'cuda', backend=backend)
    offsets = torch.tensor([[0., 0., -10000.], [0., 0., 0.]], device='cuda', dtype=torch.float64)
    scene = BatchedSceneGeometry([mesh], torch.zeros(2, device='cuda', dtype=torch.long), offsets)
    t = torch.linspace(0, 1, 129, device='cuda', dtype=torch.float64)
    start = t.new_tensor([-1854.4, -255.2, .837]).expand(2, len(t), 3).clone()
    delta = torch.stack((.04*t.cos(), .04*t.sin(), .04*(2*t-1)), -1)
    end = start + delta
    hit, normals, distance = scene.rays(start, end)
    torch.testing.assert_close(distance, delta.norm(dim=-1).expand_as(distance), atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(hit, end, atol=0, rtol=0)
    assert not normals.any()
    assert (scene.last_hit_support_ids == -1).all()
    assert scene.visible(start, end, tolerance_m=.0005).all()
    # An extra distant real layer must not change any visible segment.
    combined = BatchedCompositeGeometry([scene.select(torch.tensor([1], device='cuda')),
                                        scene.select(torch.tensor([0], device='cuda'))])
    assert combined.visible(start[:1], end[:1], tolerance_m=.0005).all()
    # Keep real hits: a ray crossing the actual plane is still obstructed.
    origin = start.new_tensor([[[0., 0., .02]], [[0., 0., .02]]])
    target = origin.clone(); target[..., 2] = -.02
    hit, _, distance = scene.rays(origin, target)
    torch.testing.assert_close(distance[:, 0], distance.new_tensor([.04, .02]), atol=1e-7, rtol=0)
    assert scene.visible(origin, target, tolerance_m=.0005)[:, 0].tolist() == [True, False]
    torch.testing.assert_close(hit[1, 0], hit.new_zeros(3), atol=1e-7, rtol=0)


@pytest.mark.parametrize('backend', ['native', 'packet'])
@pytest.mark.parametrize('absent_nan', [False, True])
def test_absent_slots_skip_all_spatial_queries_without_moving_mesh(backend, absent_nan):
    points = torch.tensor([[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]], device='cuda')
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], device='cuda')
    mesh = static_scene_geometry(points, faces, 'cuda', backend=backend)
    offsets = torch.zeros(2, 3, device='cuda', dtype=torch.float64)
    rotations = offsets.new_tensor([[1., 0., 0., 0.]]).repeat(2, 1)
    if absent_nan:
        offsets[1] = torch.nan
        rotations[1] = torch.nan
    scene = BatchedSceneGeometry([mesh], torch.zeros(2, device='cuda', dtype=torch.long),
                                 offsets, rotations, present=torch.tensor([True, False], device='cuda'))
    start = points.new_tensor([[[0., 0., .02]]]).repeat(2, 2, 1).double()
    end = start.clone(); end[..., 2] = -.02
    expected = start.new_tensor([[.02, .02], [.04, .04]])
    for query in (scene.rays, scene.support_rays):
        hit, normal, distance = query(start, end)
        torch.testing.assert_close(distance, expected, atol=1e-7, rtol=0)
        torch.testing.assert_close(hit[1], end[1], atol=0, rtol=0)
        assert not normal[1].any()
        assert (scene.last_hit_support_ids[1] == -1).all()
    torch.testing.assert_close(scene.distances(start), expected.new_tensor([[.02, .02], [2., 2.]]), atol=1e-7, rtol=0)
    orientation = start.new_zeros(2, 2, 4); orientation[..., 0] = 1
    cloud = start.new_tensor([[0., 0., -.04]])
    query_mask = torch.tensor([[True, False], [True, True]], device='cuda')
    for signed in (False, True):
        clearance = scene.rigid_surface_clearance(start, orientation, cloud,
            maximum_distance_m=.1, query_mask=query_mask, signed_distance=signed)
        torch.testing.assert_close(clearance, start.new_tensor([[-1., .1], [.1, .1]]), atol=1e-7, rtol=0)
    order = torch.tensor([1, 0, 1], device='cuda')
    selected = scene.select(order)
    torch.testing.assert_close(selected.rays(start[order], end[order])[2], expected[order], atol=1e-7, rtol=0)
    torch.testing.assert_close(selected.support_rays(start[order], end[order])[2], expected[order], atol=1e-7, rtol=0)
    assert selected.present.tolist() == [0, 1, 0]
