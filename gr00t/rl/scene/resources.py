"""Allocator handoff at scene-query acceleration-structure construction boundaries."""

import torch
from gr00t.rl.startup_timing import startup_phase, get_startup_timing
from collections import OrderedDict
from contextlib import contextmanager
import weakref


@startup_phase('geometry.release_torch_allocator_cache')
def release_idle_torch_cache(device):
    """Let Warp use free PyTorch cache without releasing live scene tensors."""
    device = torch.device(device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


class BoundedMeshCache:
    """Bound resident immutable Warp BVHs, keeping their original input tensors.

    Queries execute sequentially on one simulation worker. Eviction waits for
    outstanding device work before destroying an acceleration structure. A miss
    rebuilds the same Warp mesh with the same vertices, indices and options.
    """

    def __init__(self, device, budget_bytes=6 * 1024**3):
        self.device = torch.device(device)
        self.budget_bytes = int(budget_bytes)
        if self.budget_bytes <= 0:
            raise ValueError('Acceleration cache budget must be positive')
        self._entries = OrderedDict()
        self._pins = {}
        self.resident_bytes = 0
        self.builds = 0
        self.evictions = 0

    @startup_phase('geometry.existing_bvh_cuda_synchronize')
    def _synchronize(self):
        torch.cuda.synchronize(self.device)

    def _free_bytes(self):
        return torch.cuda.mem_get_info(self.device)[0]

    @startup_phase('geometry.bvh_cache_evict')
    def _discard(self, key):
        self._synchronize()
        _, size = self._entries.pop(key)
        self.resident_bytes -= size
        self.evictions += 1

    def get(self, owner):
        key = weakref.ref(owner)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key][0]
        get_startup_timing().mark('bvh_cache',outcome='build',resident_bytes=self.resident_bytes,builds=self.builds,evictions=self.evictions,budget_bytes=self.budget_bytes)
        # First construction has no measured size yet. Empty the cache first,
        # rather than temporarily retaining an unbounded set while measuring it.
        size = getattr(owner, '_acceleration_bytes', None)
        self._make_room(size)
        self._synchronize()
        release_idle_torch_cache(self.device)
        before = self._free_bytes()
        mesh = owner._create_mesh()
        self._synchronize()
        size = max(1, before - self._free_bytes())
        owner._acceleration_bytes = size
        self._make_room(size)
        cache_ref = weakref.ref(self)

        def forget(ref):
            cache = cache_ref()
            if cache is not None and ref in cache._entries:
                cache._discard(ref)

        key = weakref.ref(owner, forget)
        self._entries[key] = (mesh, size)
        self.resident_bytes += size
        self.builds += 1
        return mesh

    def _make_room(self, size):
        while self._entries and (size is None or self.resident_bytes + size > self.budget_bytes):
            key = next((k for k in self._entries if not self._pins.get(k)), None)
            if key is None:
                break
            self._discard(key)

    @contextmanager
    def pin(self, owners):
        """Keep every handle in a packed GPU query alive through its last kernel.

        One query's working set is indivisible. If it exceeds the budget, keep
        it intact until completion instead of dropping a collider or handle.
        """
        keys = [weakref.ref(owner) for owner in owners]
        for key in keys:
            self._pins[key] = self._pins.get(key, 0) + 1
        try:
            yield
        finally:
            self._synchronize()
            for key in keys:
                self._pins[key] -= 1
                if not self._pins[key]:
                    del self._pins[key]
            while self.resident_bytes > self.budget_bytes and len(self._entries) > 1:
                key = next((k for k in self._entries if not self._pins.get(k)), None)
                if key is None:
                    break
                self._discard(key)
