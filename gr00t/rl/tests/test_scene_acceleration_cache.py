"""Acceleration eviction preserves owners and waits before releasing a mesh."""
import gc
import numpy as np
import pytest
import torch

from gr00t.rl.scene import resources


class Memory:
    def __init__(self):
        self.used = 0
        self.events = []


class Mesh:
    def __init__(self, memory, size):
        self.memory, self.size = memory, size
        memory.used += size
        memory.events.append('build')

    def __del__(self):
        self.memory.events.append('destroy')
        self.memory.used -= self.size


class Owner:
    def __init__(self, memory, size):
        self.memory, self.size = memory, size

    def _create_mesh(self):
        return Mesh(self.memory, self.size)


def cache_with_memory(monkeypatch, budget=70):
    memory = Memory()
    monkeypatch.setattr(resources, 'release_idle_torch_cache', lambda device: None)
    cache = resources.BoundedMeshCache('cpu', budget)
    cache._synchronize = lambda: memory.events.append('sync')
    cache._free_bytes = lambda: 1000 - memory.used
    return cache, memory


def test_eviction_rebuilds_and_reuses_exact_owner(monkeypatch):
    cache, memory = cache_with_memory(monkeypatch)
    a, b = Owner(memory, 40), Owner(memory, 30)
    cache.get(a)
    cache.get(b)  # Unknown size evicts first; subsequent misses have measured sizes.
    cache.get(a)
    assert cache.resident_bytes == memory.used == 70
    before = cache.builds
    cache.get(b)
    assert cache.builds == before
    assert list(cache._entries)[-1]() is b
    c = Owner(memory, 50)
    cache.get(c)
    assert cache.resident_bytes == memory.used == 50
    assert all(memory.events[i-1] == 'sync'
               for i, event in enumerate(memory.events) if event == 'destroy')
    cache.get(a)
    assert cache.resident_bytes == memory.used == 40
    assert cache.builds == 5


def test_cache_does_not_keep_episode_geometry_alive(monkeypatch):
    cache, memory = cache_with_memory(monkeypatch)
    owner = Owner(memory, 30)
    cache.get(owner)
    del owner
    gc.collect()
    assert not cache._entries
    assert cache.resident_bytes == memory.used == 0


def test_single_mesh_larger_than_budget_does_not_truncate_it(monkeypatch):
    cache, memory = cache_with_memory(monkeypatch)
    owner = Owner(memory, 100)
    cache.get(owner)
    assert cache.resident_bytes == memory.used == 100
    assert cache.get(owner).size == 100


def test_packed_query_pins_handles_before_the_first_mesh_is_built(monkeypatch):
    cache, memory = cache_with_memory(monkeypatch, 50)
    a, b = Owner(memory, 40), Owner(memory, 30)
    with cache.pin([a, b]):
        cache.get(a)
        cache.get(b)
        assert cache.resident_bytes == memory.used == 70
        assert cache.evictions == 0
    assert cache.resident_bytes == memory.used == 30
    assert not cache._pins


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_gpu_eviction_preserves_surface_distance_and_winding_queries():
    from scipy.spatial import ConvexHull
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts

    rng = np.random.default_rng(23)
    points = rng.normal(size=(80, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    hull = ConvexHull(points)
    triangles = points[hull.simplices].copy()
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    flip = (normals*hull.equations[:, :3]).sum(-1) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    cache = resources.BoundedMeshCache('cuda:0', 1)  # Force eviction on every switch.
    original = [TriangleCollision(triangles + i*2., 'cuda:0') for i in range(2)]
    managed = [TriangleCollision(triangles + i*2., 'cuda:0', acceleration_cache=cache)
               for i in range(2)]
    signs = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                          for z in (-1, 1)], device='cuda:0', dtype=torch.float64)
    centers = torch.tensor(rng.uniform(-1.2, 3.2, (32, 3)), device='cuda:0')
    centers[:2] = centers.new_tensor([[0., 0., 0.], [2., 2., 2.]])
    boxes = centers[:, None] + signs[None]*.08
    spec = ConvexParts([torch.tensor(points*.08, device='cuda:0')])
    hand = centers[:, None, None] + torch.tensor(points*.08, device='cuda:0')[None, None]
    for i in (0, 1, 0, 1):
        torch.testing.assert_close(managed[i].clear(boxes), original[i].clear(boxes), rtol=0, atol=0)
        margin = boxes.new_tensor([.02, .02, .01])
        torch.testing.assert_close(managed[i].clear_distance_margin(boxes, margin),
                                   original[i].clear_distance_margin(boxes, margin), rtol=0, atol=0)
        torch.testing.assert_close(spec.mesh_pairs(hand, managed[i], .003),
                                   spec.mesh_pairs(hand, original[i], .003), rtol=0, atol=0)
    assert cache.evictions >= 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_packed_red_boxes_refresh_evicted_room_handles():
    from types import SimpleNamespace
    from scipy.spatial import ConvexHull
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.vlnverse_doors.room_geometry import SharedRoomGeometry
    from gr00t.rl.auto_open.ee_red_boxes_gpu import PackedRedBoxScene

    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                      for z in (-1, 1)], dtype=np.float32)
    hull = ConvexHull(signs)
    tri = signs[hull.simplices].copy()
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    flip = (normals*hull.equations[:, :3]).sum(-1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    cache = resources.BoundedMeshCache('cuda:0', 1)
    def scene(managed):
        meshes = [TriangleCollision(tri*.2 + np.array([x, 0., 0.]), 'cuda:0',
                   acceleration_cache=cache if managed else None) for x in (0., .7, -.7)]
        rooms = [SharedRoomGeometry([meshes[0], meshes[i]]) for i in (1, 2)]
        room = MeshSceneCollision(rooms, torch.arange(2, device='cuda:0'),
                                  torch.zeros((2, 3), device='cuda:0'))
        return SimpleNamespace(room=room, mesh_groups=[], box_groups=[])
    owners = torch.tensor([1, 0, 1, 0], device='cuda:0')
    original = PackedRedBoxScene(scene(False), owners)
    managed = PackedRedBoxScene(scene(True), owners)
    assert cache.builds == 0  # Metadata packing cannot materialize unpinned IDs.
    positions = torch.tensor([[[0., 0., 0.], [.7, 0., 0.]],
                              [[-.7, 0., 0.], [.19, 0., 0.]],
                              [[0., .19, 0.], [1.2, 0., 0.]],
                              [[.7, .19, 0.], [-.19, 0., 0.]]], device='cuda:0', dtype=torch.float64)
    q = positions.new_zeros((4, 2, 4)); q[..., 0] = 1
    local = positions.new_zeros((4, 2, 1, 3))
    half = positions.new_full((4, 2, 1, 3), .03)
    expected = original.overlap(positions, q, local, half, [1., 0., 0., 0.])
    outsider = TriangleCollision(tri, 'cuda:0', acceleration_cache=cache)
    for _ in range(3):
        _ = outsider.mesh.id
        actual = managed.overlap(positions, q, local, half, [1., 0., 0., 0.])
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert cache.evictions >= 3
