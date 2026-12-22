"""Runtime scene maps and device-resident sampling, independent of tasks."""
from gr00t.rl.startup_timing import startup_phase, get_startup_timing
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import RLock

import numpy as np
import torch

from .collision_grid import CollisionGrid, project_collision_grid, read_collision_surfaces


class NoSafeRobotSpawn(ValueError):
    """No supported, unoccupied map cell is available."""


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


@startup_phase('occupancy.load_or_build')
def load_scene_occupancy(usd_path, *, excluded_prims=(), ground_z=0., resolution=.02,
                         provider='vlnverse', map_bounds=None):
    """Generate once per scene configuration in this process; never read/write NPZ."""
    from gr00t.rl.simulator.isaacsim.scene_assets import resolve_scene_asset, vlnverse_map_bounds

    source = resolve_scene_asset(usd_path, provider=provider)
    excluded_prims = tuple(sorted(set(excluded_prims)))
    map_bounds = None if map_bounds is None else tuple(tuple(float(x) for x in row) for row in map_bounds)
    identity = (str(source), excluded_prims, ground_z, resolution, provider, map_bounds)
    # Only protect bookkeeping: independent scenes can be projected concurrently.
    with _map_lock:
        cached = _maps.get(identity)
        if cached is not None and _dependencies_current(cached[1]):
            get_startup_timing().mark('occupancy_cache',outcome='memory_hit',asset=str(source))
            return cached[0]
        owner = identity not in _pending
        future = _pending.setdefault(identity, Future())
    if not owner:
        with get_startup_timing().phase('occupancy.wait_existing_build',asset=str(source)):
            return future.result()
    get_startup_timing().mark('occupancy_cache',outcome='build',reason='absent' if cached is None else 'dependencies_changed',asset=str(source))
    try:
        result = _generate_scene_occupancy(source, excluded_prims, ground_z, resolution,
                                          provider, vlnverse_map_bounds, map_bounds=map_bounds)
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


@startup_phase('occupancy.parallel_preparation')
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


@startup_phase('occupancy.build')
def _generate_scene_occupancy(source, excluded_prims, ground_z, resolution, provider, bounds, *, map_bounds=None):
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
    # Explicit map bounds limit raster allocation only, never scene collisions.
    if map_bounds is not None:
        lower, upper = np.asarray(map_bounds, dtype=float)
        if lower.shape != (2,) or upper.shape != (2,) or not np.isfinite([lower, upper]).all() or not (upper > lower).all():
            raise ValueError('Map bounds must be finite increasing XY corners')
        domain = np.array([[[*lower, ground_z], [*upper, ground_z], [*lower, ground_z]]])
    grid = project_collision_grid(obstacles, resolution=resolution, ground_z=ground_z,
                                  domain=domain, fallback_bounds=fallback)
    floors = CollisionGrid(grid.lower, grid.lower, grid.resolution, np.zeros_like(grid.occupied))
    floors.paint(support, lower_z=ground_z - .05, upper_z=ground_z + .05)
    return (grid, floors.occupied.astype(bool)), dependencies


class Occupancy:
    """Uninflated scene-local floor proposals; robot safety uses articulated colliders."""
    def __init__(self, record, device, config):
        grid, supported = load_scene_occupancy(record.usd_path)
        self.scale = grid.resolution
        self.shape = grid.occupied.shape
        self.lower = torch.as_tensor(grid.lower, device=device, dtype=torch.float32)
        free = torch.as_tensor(supported & ~grid.occupied.astype(bool), device=device)
        self.grid = grid
        self.free_mask = free
        def positions(mask):
            row, col = torch.where(mask)
            return torch.stack((col, row), -1).to(self.lower) * self.scale + self.lower
        self.floor_positions = positions(free)
        self.positions = self.floor_positions
        if not len(self.positions):
            raise NoSafeRobotSpawn(f'No safe robot spawn: {record.scene_id}')

    def _pixels(self, xy):
        return torch.round((xy - self.lower) / self.scale).long()

    def contains(self, xy):
        pixels = self._pixels(xy)
        size = pixels.new_tensor(self.shape[::-1])
        return torch.isfinite(xy).all(-1) & ((pixels >= 0) & (pixels < size)).all(-1)

    def free(self, xy):
        mask = self.free_mask
        pixels = self._pixels(xy)
        return self.contains(xy) & mask[pixels[..., 1].clamp(0, self.shape[0] - 1),
                                        pixels[..., 0].clamp(0, self.shape[1] - 1)]

    def segment_clear(self, start, end):
        from gr00t.rl.robot_control.initialization_safety import scene_segment_query
        return scene_segment_query(self.grid, self.lower.device).clear(start.reshape(-1,2),
            end.reshape(-1,2)).reshape(start.shape[:-1])
