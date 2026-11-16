"""Shared scene-query construction must preserve results with bounded scratch space."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from gr00t.rl.scene import resources, support_surfaces


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("native_only", [False, True])
def test_chunked_support_mask_matches_original(device, native_only, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator(device=device).manual_seed(1823)
    points = torch.randn(123, 3, generator=generator, device=device)
    points[0] = float("nan")
    points[1] = float("inf")
    faces = torch.randint(0, len(points), (20_017, 3), generator=generator, device=device)
    native = torch.arange(len(faces), device=device) % 3 != 0 if native_only else None
    a = points[faces[:, 0].long()]
    normal = torch.cross(points[faces[:, 1].long()] - a,
                         points[faces[:, 2].long()] - a, dim=-1)
    length = normal.norm(dim=-1)
    expected = torch.isfinite(normal).all(-1) & (length > 0)
    expected &= normal[:, 2] > support_surfaces.MIN_SUPPORT_NORMAL_Z * length
    if native is not None:
        expected &= native
    original_cross = torch.cross
    sizes = []

    def bounded_cross(a, b, **kwargs):
        sizes.append(len(a))
        return original_cross(a, b, **kwargs)

    monkeypatch.setattr(torch, "cross", bounded_cross)
    actual = support_surfaces._upward_face_mask(points, faces, native)
    assert torch.equal(actual, expected)
    assert sizes == [10_000, 10_000, 17]


def test_empty_support_filter():
    mask = support_surfaces._upward_face_mask(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.int32))
    assert mask.shape == (0,)
    assert mask.dtype == torch.bool


def test_allocator_handoff_uses_requested_device_and_never_synchronizes_cpu(monkeypatch):
    context = Mock()
    context.__enter__ = Mock()
    context.__exit__ = Mock(return_value=False)
    device_context = Mock(return_value=context)
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    resources.release_idle_torch_cache("cpu")
    empty_cache.assert_not_called()
    resources.release_idle_torch_cache("cuda:3")
    device_context.assert_called_once_with(torch.device("cuda:3"))
    empty_cache.assert_called_once_with()
    context.__enter__.assert_called_once()
    context.__exit__.assert_called_once()


def test_scene_layer_has_no_task_dependencies_or_obsolete_geometry_modules():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "scene").glob("*.py"):
        source = path.read_text()
        assert "gr00t.rl.pick" not in source, path
        assert "gr00t.rl.auto_open" not in source, path
    for name in ("scene_geometry", "batched_geometry", "support_surfaces", "geometry_views",
                 "packet_geometry", "packet_batch", "surface_worklist"):
        assert not (root / "pick" / f"{name}.py").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU BVH construction")
def test_native_mesh_handoff_precedes_warp_allocation(monkeypatch):
    from gr00t.rl.scene import scene_geometry

    events = []
    release = scene_geometry.release_idle_torch_cache
    construct = scene_geometry.wp.Mesh

    def handoff(device):
        events.append("handoff")
        release(device)

    def build(**kwargs):
        events.append("warp_mesh")
        return construct(**kwargs)

    monkeypatch.setattr(scene_geometry, "release_idle_torch_cache", handoff)
    monkeypatch.setattr(scene_geometry.wp, "Mesh", build)
    points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], device="cuda", dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32)
    geometry = scene_geometry.SceneGeometry(points, faces)
    derived = support_surfaces.support_geometry(geometry)
    assert events == ["handoff", "warp_mesh", "handoff", "warp_mesh"]
    assert derived.points.data_ptr() == geometry.points.data_ptr()
    assert support_surfaces.support_geometry(geometry) is derived
    assert events == ["handoff", "warp_mesh", "handoff", "warp_mesh"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU peak memory measurement")
def test_million_face_support_filter_has_bounded_peak_memory():
    points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], device="cuda", dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32).repeat(1_000_003, 1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    keep = support_surfaces._upward_face_mask(points, faces)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    assert keep.all()
    assert extra < 16 * 1024**2, f"Support scratch/output peak was {extra} bytes"
