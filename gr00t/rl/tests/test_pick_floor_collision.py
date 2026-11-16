"""Floor skirts may support feet; walls and raised floor edges still block."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick.approach_collision import scene_collision
from gr00t.rl.robot_control.triangle_collision import TriangleCollision


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("floor,top,expected", [(True, -.000005, True),
                                               (False, -.000005, False),
                                               (True, .03, False)])
def test_floor_sidefaces_require_label_and_ground_height(device, floor, top, expected):
    triangles = torch.tensor([[[0., -.2, -.001005], [0., .2, -.001005],
                               [0., 0., top]]], device=device)
    geometry = TriangleCollision(triangles, device, floor_faces=[floor])
    corners = torch.tensor([[[x, y, z] for x in (-.03, .03) for y in (-.03, .03)
                             for z in (-.012, .08)]], device=device)
    ground = torch.tensor([0.], device=device)
    assert bool(geometry.clear(corners, margin=0., ground_z=ground)[0]) == expected
    # Without an admitted ground plane, even a labelled floor remains solid.
    assert not geometry.clear(corners, margin=0.).any()


@pytest.mark.parametrize("device", DEVICES)
def test_pick_adapter_preserves_floor_labels_and_translated_ground(device):
    mesh = TriangleCollision(torch.tensor([[[0., -.2, -.001], [0., .2, -.001],
                                            [0., 0., 0.]]], device=device), device)
    mesh.labels = torch.tensor([0], device=device)
    origins = torch.tensor([[12., -4., 2.]], device=device)
    ground = origins[:, 2]
    view = SimpleNamespace(geometries=[mesh], scene_indices=torch.tensor([0], device=device),
                           origins=origins, orientations=None)
    adapter = scene_collision(view, ground)
    corners = torch.tensor([[[[x, y, z] for x in (-.03, .03) for y in (-.03, .03)
                              for z in (-.012, .08)]]], device=device) + origins[:, None, None]
    assert adapter.clear(torch.tensor([0], device=device), corners, margin=0.).all()
    assert mesh._pose_collision.mesh is mesh.mesh
    assert mesh._pose_collision.floor_faces.tolist() == [1]
