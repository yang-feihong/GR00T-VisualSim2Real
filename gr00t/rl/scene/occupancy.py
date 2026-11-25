"""Runtime scene maps and device-resident sampling, independent of tasks."""
from concurrent.futures import Future, ThreadPoolExecutor
import math
from pathlib import Path
from threading import RLock

import numpy as np
import torch
import torch.nn.functional as F

from .collision_grid import CollisionGrid, project_collision_grid, read_collision_surfaces


class NoSafeRobotSpawn(ValueError):
    """No supported map cell satisfies the requested footprint clearance."""


_maps = {}
_pending = {}
_map_lock = RLock()


def _dependencies_current(dependencies):
    try:
        return all((info.st_mtime_ns, info.st_size) == (stamp, size)
                   for name, stamp, size in dependencies
                   for info in (Path(name).stat(),))
    except OSError:
        return False


def load_scene_occupancy(usd_path, *, excluded_prims=(), ground_z=0., resolution=.02,
                         provider='vlnverse'):
    """Generate once per scene configuration in this process; never read/write NPZ."""
    from gr00t.rl.simulator.isaacsim.scene_assets import resolve_scene_asset, vlnverse_map_bounds

    source = resolve_scene_asset(usd_path, provider=provider)
    excluded_prims = tuple(sorted(set(excluded_prims)))
    identity = (str(source), excluded_prims, ground_z, resolution, provider)
    # Only protect bookkeeping: independent scenes can be projected concurrently.
    with _map_lock:
        cached = _maps.get(identity)
        if cached is not None and _dependencies_current(cached[1]):
            return cached[0]
        owner = identity not in _pending
        future = _pending.setdefault(identity, Future())
    if not owner:
        return future.result()
    try:
        result = _generate_scene_occupancy(source, excluded_prims, ground_z, resolution,
                                          provider, vlnverse_map_bounds)
        with _map_lock:
            _maps[identity] = result
        future.set_result(result[0])
    except BaseException as error:
        future.set_exception(error)
        raise
    finally:
        with _map_lock:
            _pending.pop(identity, None)
    return result[0]


def prepare_scene_occupancies(requests, *, max_workers=4):
    """Prepare distinct scene variants concurrently; preserve per-scene failures."""
    def prepare(request):
        try:
            return load_scene_occupancy(**request)
        except Exception as error:
            return error
    requests = list(requests)
    if not requests:
        return []
    # USD 24 can deadlock if worker threads first initialize the schema
    # registry together: one holds the GIL while waiting on its singleton,
    # while the initializing thread needs the GIL to finish loading schemas.
    from pxr import Usd
    Usd.SchemaRegistry()
    with ThreadPoolExecutor(max_workers=min(max_workers, len(requests))) as pool:
        return list(pool.map(prepare, requests))


def _generate_scene_occupancy(source, excluded_prims, ground_z, resolution, provider, bounds):
    obstacles, support, dependencies = read_collision_surfaces(
        source, excluded_prims=excluded_prims, ground_z=ground_z, include_support=True)
    domain = np.concatenate((obstacles, support))
    if not len(domain):
        raise NoSafeRobotSpawn(f'Scene has no supported collision map: {source}')
    def fallback():
        if provider != 'vlnverse':
            raise ValueError('Scene collision grid exceeds safe cell limit')
        lower, upper = bounds(source)
        return lower - 1., upper + 1.
    grid = project_collision_grid(obstacles, resolution=resolution, ground_z=ground_z,
                                  domain=domain, fallback_bounds=fallback)
    floors = CollisionGrid(grid.lower, grid.lower, grid.resolution, np.zeros_like(grid.occupied))
    floors.paint(support, lower_z=ground_z - .05, upper_z=ground_z + .05)
    return (grid, floors.occupied.astype(bool)), dependencies


def clearance_mask(free, radius):
    """Separable device-side square erosion, with outside-map cells blocked."""
    if radius <= 0:
        return free.clone()
    blocked = (~free)[None, None].float()
    blocked = F.pad(blocked, (radius, radius, radius, radius), value=1.)
    blocked = F.max_pool2d(blocked, (2 * radius + 1, 1), stride=1)
    blocked = F.max_pool2d(blocked, (1, 2 * radius + 1), stride=1)
    return blocked[0, 0] == 0


class Occupancy:
    """Scene-local floor and footprint proposals; all repeated queries use torch."""
    def __init__(self, record, device, config):
        grid, supported = load_scene_occupancy(record.usd_path)
        self.scale = grid.resolution
        self.shape = grid.occupied.shape
        self.lower = torch.as_tensor(grid.lower, device=device, dtype=torch.float32)
        free = torch.as_tensor(supported & ~grid.occupied.astype(bool), device=device)
        self.spawn = clearance_mask(free, math.ceil(config.spawn_clearance_m / self.scale))
        self.station = clearance_mask(free, math.ceil(config.station_clearance_m / self.scale))
        def positions(mask):
            row, col = torch.where(mask)
            return torch.stack((col, row), -1).to(self.lower) * self.scale + self.lower
        self.floor_positions = positions(free)
        self.positions = positions(self.spawn)
        self.station_positions = positions(self.station)
        if not len(self.positions):
            raise NoSafeRobotSpawn(f'No safe robot spawn: {record.scene_id}')

    def _pixels(self, xy):
        return torch.round((xy - self.lower) / self.scale).long()

    def contains(self, xy):
        pixels = self._pixels(xy)
        size = pixels.new_tensor(self.shape[::-1])
        return torch.isfinite(xy).all(-1) & ((pixels >= 0) & (pixels < size)).all(-1)

    def free(self, xy, *, station=False):
        mask = self.station if station else self.spawn
        pixels = self._pixels(xy)
        return self.contains(xy) & mask[pixels[..., 1].clamp(0, self.shape[0] - 1),
                                        pixels[..., 0].clamp(0, self.shape[1] - 1)]
