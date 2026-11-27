"""Exercise actual mesh queries and the GPU hull/boundary kernels, not mocks."""
from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.pick.placement_footprint import external_footprint_inside, placement_footprint_inside
from gr00t.rl.scene.scene_geometry import SceneGeometry
from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry


@pytest.fixture(params=['cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA required')
    return torch.device(request.param)


def room(rectangles, device):
    points, faces, ids = [], [], []
    for x0, y0, x1, y1, identity, z in rectangles:
        start = len(points)
        points += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        faces += [(start, start+1, start+2), (start, start+2, start+3)]
        ids += [identity]*2
    g = SceneGeometry(points, faces, device=device)
    g.support_ids = torch.tensor(ids, device=device, dtype=torch.int32)
    return g


def footprint(boxes, device):
    return torch.tensor([[[[x0, y0, .6], [x1, y0, .6], [x1, y1, .6], [x0, y1, .6]]
                          for x0, y0, x1, y1 in boxes]], device=device, dtype=torch.float64)


def query(g, boxes, device, anchor=(0., 0., .5)):
    view = BatchedSceneGeometry([g], torch.zeros(1, device=device, dtype=torch.long),
                                torch.zeros(1, 3, device=device))
    world = footprint(boxes, device)
    return external_footprint_inside(view, world, torch.ones(1, 4, device=device, dtype=torch.bool),
            torch.tensor([anchor], device=device, dtype=torch.float64), world.new_tensor([.5]))


def test_inside_overhang_and_shared_triangle_seams(device):
    g = room([(-1, -1, 1, 1, 7, .5)], device)
    result = query(g, [(-.8, -.8, .8, .8), (.8, -.1, 1.01, .1), (-1, -1, 1, 1)], device)
    assert result.tolist() == [[True, False, True]]


def test_hole_cannot_pass_even_when_every_vertex_is_supported(device):
    # An actual table hole. Every large footprint vertex and its centre ray hit
    # the same furniture; only complete footprint containment exposes the hole.
    g = room([(-1, -1, 1, .2, 7, .5), (-1, .4, 1, 1, 7, .5),
              (-1, .2, .2, .4, 7, .5), (.4, .2, 1, .4, 7, .5)], device)
    assert query(g, [(-.8, -.8, .8, .8), (-.1, -.1, .1, .1)], device).tolist() == [[False, True]]


def test_concave_edge_crosses_projection_between_supported_vertices(device):
    g = room([(-1, -1, 1, 0, 7, .5), (-1, 0, -.2, 1, 7, .5), (.2, 0, 1, 1, 7, .5)], device)
    assert query(g, [(-.8, -.8, .8, .8)], device, anchor=(0, -.5, .5)).tolist() == [[False]]


def test_wrong_furniture_or_lower_shelf_does_not_fill_hole(device):
    for identity, z in [(8, .5), (7, .48)]:
        g = room([(-1, -1, 0, 1, 7, .5), (0, -1, 1, 1, identity, z)], device)
        assert query(g, [(-.8, -.8, .8, .8)], device, anchor=(-.5, 0, .5)).tolist() == [[False]]


def test_selected_rows_rigid_frames_masking_and_world_translation(device):
    g = room([(-1, -1, 1, 1, 7, .5)], device)
    origins = torch.tensor([[0., 0., 0.], [-1856., 512., 3.]], device=device, dtype=torch.float64)
    view = BatchedSceneGeometry([g], torch.zeros(2, device=device, dtype=torch.long), origins)
    rows = torch.tensor([1, 0], device=device)
    view = view.select(rows)
    world = footprint([(-.8, -.8, .8, .8)], device).expand(2, -1, -1, -1).clone()+origins[rows, None, None]
    # Padded outlier must not be tested or become part of the projected hull.
    world = torch.cat((world, world.new_full((2, 1, 1, 3), 1e5)), 2)
    mask = torch.tensor([[True]*4+[False]]*2, device=device)
    anchor = origins[rows]+origins.new_tensor([0., 0., .5])
    assert external_footprint_inside(view, world, mask, anchor, anchor[:, 2]).tolist() == [[True], [True]]


def test_basket_projection_uses_tilted_floor_world_projection(device):
    lo = torch.tensor([-1., -1., .5], device=device, dtype=torch.float64)
    hi = torch.tensor([1., 1., .6], device=device, dtype=torch.float64)
    root = torch.zeros(1, 13, device=device, dtype=torch.float64); root[:, 3] = 1
    runtime = NS(to_basket=True, basket=NS(floor_lower=lo, floor_upper=hi,
                      boxes=torch.cartesian_prod(*[torch.stack((lo[i], hi[i])) for i in range(3)])[None],
                      names=['back_box_062']),
                  point_mask=torch.ones(1, 4, device=device, dtype=torch.bool))
    world = footprint([(-.8, -.8, .8, .8), (.8, -.1, 1.01, .1)], device)
    rows = torch.zeros(1, device=device, dtype=torch.long)
    args = (runtime, None, dict(root_states=root), rows, world, None, None)
    assert placement_footprint_inside(*args).tolist() == [[True, False]]
    root[:, 3] = .9659258262890683; root[:, 5] = .25881904510252074  #30deg pitch
    # A tall object directly above the floor can lie outside its worldXY
    # projection even when inverse-root coordinates would suggest otherwise.
    assert placement_footprint_inside(*args).tolist() == [[False, True]]


def test_t_junction_and_overlapping_support_meshes_are_not_false_obstacles(device):
    # T-junction: the upper quad's lower edge is a subsegment of the lower
    # quad's upper edge. Raw edge counting cannot cancel this internal seam.
    g = room([(-1, -1, 1, 0, 7, .5), (-.8, 0, .8, 1, 7, .5)], device)
    assert query(g, [(-.5, -.5, .5, .5)], device, anchor=(0., -.1, .5)).tolist() == [[True]]
    g = room([(-1, -1, .3, 1, 7, .5), (-.3, -1, 1, 1, 7, .5)], device)
    assert query(g, [(-.8, -.8, .8, .8)], device).tolist() == [[True]]


def test_mixed_room_batches_preserve_scene_and_support_identity(device):
    full = room([(-1, -1, 1, 1, 7, .5)], device)
    narrow = room([(-.3, -1, .3, 1, 7, .5)], device)
    view = BatchedSceneGeometry([full, narrow], torch.tensor([1, 0, 1], device=device),
                                torch.zeros(3, 3, device=device))
    rows = torch.tensor([2, 1, 0], device=device)
    world = footprint([(-.8, -.8, .8, .8), (-.1, -.1, .1, .1)], device).expand(3, -1, -1, -1)
    anchor = world.new_tensor([[0., 0., .5]]).expand(3, -1).clone()
    result = external_footprint_inside(view.select(rows), world, torch.ones(3, 4, device=device, dtype=torch.bool), anchor, anchor[:, 2])
    assert result.tolist() == [[False, True], [True, True], [False, True]]
    # A missing/padded scene must fail even if its backing mesh is a real room.
    view.present[1] = 0
    result = external_footprint_inside(view, world, torch.ones(3, 4, device=device, dtype=torch.bool), anchor, anchor[:, 2])
    assert result.tolist() == [[False, True], [False, False], [False, True]]
