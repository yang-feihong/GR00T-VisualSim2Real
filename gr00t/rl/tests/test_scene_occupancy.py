"""Shared runtime maps retain doors, support and exclusions without NPZ IO."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.scene import occupancy
from gr00t.rl.scene.collision_grid import CollisionGrid, collision_triangles, read_collision_surfaces


def quad(stage, path, points):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh


def room(tmp_path):
    path = tmp_path / 'room.usda'
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/Root')
    stage.SetDefaultPrim(root.GetPrim())
    quad(stage, '/Root/floor', [(-2, -2, 0), (0, -2, 0), (0, 2, 0), (-2, 2, 0)])
    quad(stage, '/Root/door/panel', [(-1, -.5, 0), (-1, .5, 0), (-1, .5, 2), (-1, -.5, 2)])
    stage.GetRootLayer().Save()
    return path


def occupied(grid, point):
    x, y = grid.pixels(point)
    return bool(grid.occupied[y, x])


def test_full_map_keeps_door_and_exclusion_is_explicit(tmp_path):
    path = room(tmp_path)
    full, support = occupancy.load_scene_occupancy(path)
    excluded, _ = occupancy.load_scene_occupancy(path, excluded_prims=['/Root/door'])
    assert occupied(full, [-1, 0])
    assert not occupied(excluded, [-1, 0])
    x, y = full.pixels([.25, 0])
    assert not support[y, x]
    x, y = full.pixels([-1.5, 0])
    assert support[y, x]


def test_door_and_pick_share_runtime_map_without_npz(tmp_path, monkeypatch):
    from gr00t.rl.vlnverse_doors.room_geometry import load_room_grid
    path = room(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('Runtime occupancy must not read or write NPZ')
    monkeypatch.setattr(np, 'load', forbidden)
    monkeypatch.setattr(np, 'savez', forbidden)
    full, _ = occupancy.load_scene_occupancy(path)
    removed, _ = occupancy.load_scene_occupancy(path, excluded_prims=['/Root/door'])
    record = dict(source_usd=str(path), source_prim='/Root/door', center=[0, 0, 0])
    assert load_room_grid(record) is removed
    assert occupied(full, [-1, 0]) and not occupied(removed, [-1, 0])
    assert not list(tmp_path.rglob('*.npz'))


def test_parallel_duplicate_requests_generate_once_and_keep_failures_local(tmp_path, monkeypatch):
    from threading import Lock
    path = room(tmp_path)
    original = occupancy.read_collision_surfaces
    calls, lock = [], Lock()
    def read(*args, **kwargs):
        with lock:
            calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(occupancy, 'read_collision_surfaces', read)
    results = occupancy.prepare_scene_occupancies(
        [dict(usd_path=path)] * 20 + [dict(usd_path=tmp_path / 'missing.usda')])
    assert calls == [1]
    assert all(item is results[0] for item in results[:20])
    assert isinstance(results[-1], Exception)


def test_cold_parallel_scene_loading_finishes(tmp_path):
    import subprocess
    import sys
    path = room(tmp_path)
    other = tmp_path / 'other.usda'
    other.write_text(path.read_text())
    # Existing tests initialize USD while creating fixtures. A fresh process is
    # needed to exercise the first schema lookup performed by parallel workers.
    subprocess.run([
        sys.executable, '-c',
        'import sys; from gr00t.rl.scene.occupancy import prepare_scene_occupancies; '
        'results = prepare_scene_occupancies([dict(usd_path=p) for p in sys.argv[1:]]); '
        'assert len(results) == 2 and not any(isinstance(r, Exception) for r in results), results',
        str(path), str(other),
    ], check=True, timeout=30)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_no_navigation_files_required_for_gpu_sampling(tmp_path, monkeypatch, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    path = room(tmp_path)
    monkeypatch.setenv('AUTO_OPEN_DERIVED_CACHE_ROOT', str(tmp_path / 'cache'))
    record = SimpleNamespace(usd_path=path, scene_id='room')
    config = None
    result = occupancy.Occupancy(record, device, config)
    assert len(result.positions)
    assert result.free(torch.tensor([[-1.5, 0.]], device=device)).item()
    assert not result.free(torch.tensor([[-1., 0.]], device=device)).item()
    assert not result.free(torch.tensor([[.25, 0.]], device=device)).item()
    assert not result.contains(torch.tensor([[float('nan'), 0.]], device=device)).item()


def test_cache_reuses_and_invalidates_referenced_geometry(tmp_path, monkeypatch):
    referenced = tmp_path / 'geometry.usda'
    stage = Usd.Stage.CreateNew(str(referenced))
    quad(stage, '/floor', [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    stage.GetRootLayer().Save()
    root = Usd.Stage.CreateNew(str(tmp_path / 'scene.usda'))
    root.DefinePrim('/Root').GetReferences().AddReference(str(referenced), '/floor')
    root.GetRootLayer().Save()
    source = tmp_path / 'scene.usda'
    occupancy.load_scene_occupancy(source)
    original = occupancy.read_collision_surfaces
    calls = []
    def read(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(occupancy, 'read_collision_surfaces', read)
    occupancy.load_scene_occupancy(source)
    assert calls == []
    UsdGeom.Mesh(stage.GetPrimAtPath('/floor')).GetPointsAttr().Set(
        [(-2, -1, 0), (1, -1, 0), (1, 1, 0), (-2, 1, 0)])
    stage.GetRootLayer().Save()
    occupancy.load_scene_occupancy(source)
    assert calls == [1]


def test_door_adapter_uses_identical_projection(tmp_path):
    from gr00t.rl.vlnverse_doors.candidate_catalog import build_candidate_grid
    path = room(tmp_path)
    stage = Usd.Stage.Open(str(path))
    quad(stage, '/Root/wall', [(-2, 1.5, 0), (0, 1.5, 0), (0, 1.5, 2), (-2, 1.5, 2)])
    stage.GetRootLayer().Save()
    record = dict(source_usd=str(path), source_prim='/Root/door', center=[0, 0, 0],
                  resolution_m=.02, collision_grid=str(tmp_path / 'door_grid.npz'))
    result = build_candidate_grid(record)
    points = read_collision_surfaces(path, excluded_prims=['/Root/door'])
    xy = points[:, :, :2].reshape(-1, 2)
    expected = CollisionGrid(xy.min(0) - .5, xy.max(0) + .5, .02)
    expected.paint(points, lower_z=.015, upper_z=1.60)
    np.testing.assert_array_equal(result.lower, expected.lower)
    np.testing.assert_array_equal(result.occupied, expected.occupied)


def test_shared_triangle_cache_separates_exclusions_and_heights(tmp_path, monkeypatch):
    path = room(tmp_path)
    monkeypatch.setenv('AUTO_OPEN_DERIVED_CACHE_ROOT', str(tmp_path / 'cache'))
    full = collision_triangles(path)
    again = collision_triangles(path)
    np.testing.assert_array_equal(full, again)
    excluded = collision_triangles(path, excluded_prims=['/Root/door'])
    assert len(full) > 0 and len(excluded) == 0
    collision_triangles(path, ground_z=.1)
    assert len(list((tmp_path / 'cache/scene_collision_triangles').glob('*.npz'))) == 3


def test_support_projection_clips_sloped_floor_to_height_band(tmp_path):
    path = tmp_path / 'sloped.usda'
    stage = Usd.Stage.CreateNew(str(path))
    quad(stage, '/Root/floor', [(-2,-2,-.1), (2,-2,.1), (2,2,.1), (-2,2,-.1)])
    stage.GetRootLayer().Save()
    grid, support = occupancy.load_scene_occupancy(path)
    x, y = grid.pixels([0., 0.])
    assert support[y, x]
    x, y = grid.pixels([1.5, 0.])
    assert not support[y, x]


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_floor_proposals_are_not_square_eroded(tmp_path, monkeypatch, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    path=room(tmp_path)
    monkeypatch.setenv('AUTO_OPEN_DERIVED_CACHE_ROOT',str(tmp_path/'cache'))
    result=occupancy.Occupancy(SimpleNamespace(usd_path=path,scene_id='room'),device,None)
    grid,support=occupancy.load_scene_occupancy(path)
    expected=support & ~grid.occupied.astype(bool)
    np.testing.assert_array_equal(result.free_mask.cpu().numpy(),expected)
    assert len(result.positions)==int(expected.sum())
    torch.testing.assert_close(result.positions,result.floor_positions)


def test_explicit_manual_reset_map_bounds_keep_local_obstacles_and_support(tmp_path):
    path = room(tmp_path)
    stage = Usd.Stage.Open(str(path))
    quad(stage, '/Root/large_ground',
         [(-1000, -1000, 0), (1000, -1000, 0), (1000, 1000, 0), (-1000, 1000, 0)])
    stage.GetRootLayer().Save()
    grid, support = occupancy.load_scene_occupancy(
        path, provider='manual', map_bounds=[[-3, -3], [3, 3]])
    assert grid.occupied.size < 200000
    assert occupied(grid, [-1, 0])
    x, y = grid.pixels([-1.5, 0])
    assert support[y, x]
    assert not grid.line_free([0, 0], [10, 0])
