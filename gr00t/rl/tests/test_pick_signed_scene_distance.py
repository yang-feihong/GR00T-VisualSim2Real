"""Signed scene distances distinguish solid overlap from cross-pocket rays."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU geometry")
def test_signed_target_surface_distinguishes_solid_overlap_from_cross_pocket_ray():
    import trimesh

    from gr00t.rl.scene.scene_geometry import SceneGeometry

    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    geometry = SceneGeometry(box.vertices, box.faces)
    p = torch.tensor([[[-0.3, 0.0, 0.0]]], device="cuda:0")
    q = p.new_tensor([[[1.0, 0.0, 0.0, 0.0]]])
    outside = p.new_tensor([[0.6, 0.0, 0.0]])
    assert geometry.rigid_surface_clearance(p, q, outside).item() == -1.0
    actual = geometry.rigid_surface_clearance(p, q, outside, check_rays=False, signed_distance=True)
    torch.testing.assert_close(actual, p.new_tensor([[0.2]]))
    inside = p.new_tensor([[0.3, 0.0, 0.0]])
    actual = geometry.rigid_surface_clearance(p, q, inside, check_rays=False, signed_distance=True)
    torch.testing.assert_close(actual, p.new_tensor([[-0.1]]))
