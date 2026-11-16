"""Upward support must agree across samplers, admission, views and query backends."""

import pytest
import torch

from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
from gr00t.rl.scene.geometry_views import CompositeGeometry, TranslatedGeometry
from gr00t.rl.scene.scene_geometry import static_scene_geometry
from gr00t.rl.scene.support_surfaces import support_geometry, support_rays

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU support queries")


def room(backend, *, floor=True):
    points = torch.tensor(
        [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0],
         [-2, -2, .03], [2, -2, .03], [2, 2, .03], [-2, 2, .03],
         [.5, -.5, .6], [1.5, -.5, .6], [1.5, .5, .6], [.5, .5, .6]],
        device="cuda", dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                          [8, 9, 10], [8, 10, 11]], device="cuda", dtype=torch.int32)
    labels = torch.tensor([0, 0, 5, 5, 1, 1], device="cuda", dtype=torch.int32)
    ids = torch.tensor([11, 11, 22, 22, 33, 33], device="cuda", dtype=torch.int32)
    if not floor:
        faces, labels, ids = faces[2:4], labels[2:4], ids[2:4]
    return static_scene_geometry(points, faces, labels=labels, support_ids=ids, backend=backend)


@pytest.mark.parametrize("backend", ["native", "packet"])
def test_support_skips_underside_but_collision_still_hits_it(backend):
    geometry = room(backend)
    start = geometry.points.new_tensor([[0, 0, .04], [1, 0, 1]])
    end = start.clone(); end[:, 2] = -.2
    raw, _, _ = geometry.rays(start, end)
    torch.testing.assert_close(raw[:, 2], start.new_tensor([.03, .6]))
    support, normal, _ = support_rays(geometry, start, end)
    torch.testing.assert_close(support[:, 2], start.new_tensor([0, .6]))
    assert (normal[:, 2] > .97).all()
    assert geometry.last_hit_types.tolist() == [0, 1]
    assert geometry.last_hit_support_ids.tolist() == [11, 33]
    assert support_geometry(geometry) is support_geometry(geometry)
    assert not geometry.visible(start[:1], end[:1]).any()
    torch.testing.assert_close(geometry.rays(start, end)[0], raw)


@pytest.mark.parametrize("backend", ["native", "packet"])
def test_translated_batched_and_selected_support_keep_scene_metadata(backend):
    source = room(backend)
    origins = source.points.new_tensor([[0, 0, 0], [10, 0, 0]])
    views = [TranslatedGeometry(source, x) for x in origins]
    batch = BatchedSceneGeometry.from_views(views)
    start = origins[:, None] + origins.new_tensor([[[0, 0, .04], [1, 0, 1]]])
    end = start.clone(); end[..., 2] = -.2
    hits, _, _ = support_rays(batch, start, end)
    torch.testing.assert_close(hits[..., 2], start.new_tensor([[0, .6], [0, .6]]))
    assert batch.last_hit_support_ids.tolist() == [[11, 33], [11, 33]]
    order = torch.tensor([1, 0], device="cuda")
    selected = batch.select(order)
    torch.testing.assert_close(support_rays(selected, start[order], end[order])[0], hits[order])
    for row, view in enumerate(views):
        torch.testing.assert_close(support_rays(view, start[row], end[row])[0], hits[row])


@pytest.mark.parametrize("backend", ["native", "packet"])
def test_only_downward_geometry_has_no_support_and_composites_use_floor(backend):
    down = room(backend, floor=False)
    start = down.points.new_tensor([[0, 0, .04]])
    end = start.clone(); end[:, 2] = -.2
    hit, normal, distance = support_rays(down, start, end)
    assert down.last_hit_support_ids.tolist() == [-1]
    assert (normal == 0).all()
    torch.testing.assert_close(hit, end)
    mixed = CompositeGeometry([down, room(backend)])
    hit, normal, _ = support_rays(mixed, start, end)
    assert mixed.last_hit_support_ids.tolist() == [11]
    assert hit[0, 2] == 0
    batched = BatchedSceneGeometry.from_views([mixed])
    torch.testing.assert_close(support_rays(batched, start[None], end[None])[0], hit[None])
