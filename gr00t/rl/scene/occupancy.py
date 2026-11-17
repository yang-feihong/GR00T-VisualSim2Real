"""Cached collision maps and device-resident scene sampling, independent of tasks."""
import fcntl
import hashlib
import math
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from .collision_grid import CollisionGrid, project_collision_grid, read_collision_surfaces


class NoSafeRobotSpawn(ValueError):
    """No supported map cell satisfies the requested footprint clearance."""


def _read_cache(path):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            for name, stamp, size in zip(data['dependency_paths'], data['dependency_mtimes'],
                                         data['dependency_sizes'], strict=True):
                info = Path(str(name)).stat()
                if info.st_mtime_ns != stamp or info.st_size != size:
                    return None
            grid = CollisionGrid(data['lower'], data['lower'], float(data['resolution']), data['occupied'])
            support = data['supported'].astype(bool)
            if support.shape != grid.occupied.shape:
                return None
            return grid, support
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def load_scene_occupancy(usd_path, *, excluded_prims=(), ground_z=0., resolution=.02,
                         provider='vlnverse', cache_root=None):
    """Cache one scene variant across ranks; source navigation files are optional."""
    from gr00t.rl.simulator.isaacsim.scene_assets import resolve_scene_asset, vlnverse_map_bounds
    from gr00t.rl.apps.runtime_cache import derived_cache_directory

    source = resolve_scene_asset(usd_path, provider=provider)
    excluded_prims = tuple(sorted(set(excluded_prims)))
    identity = repr((str(source), source.stat().st_mtime_ns, source.stat().st_size,
                     excluded_prims, ground_z, resolution, 'supported-collision-grid-v1'))
    root = derived_cache_directory('scene_occupancy') if cache_root is None else Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (hashlib.sha256(identity.encode()).hexdigest() + '.npz')
    result = _read_cache(path)
    if result is not None:
        return result
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = _read_cache(path)
        if result is not None:
            return result
        obstacles, support, dependencies = read_collision_surfaces(
            source, excluded_prims=excluded_prims, ground_z=ground_z, include_support=True)
        domain = np.concatenate((obstacles, support))
        if not len(domain):
            raise NoSafeRobotSpawn(f'Scene has no supported collision map: {usd_path}')
        def fallback():
            if provider != 'vlnverse':
                raise ValueError('Scene collision grid exceeds safe cell limit')
            lower, upper = vlnverse_map_bounds(source)
            return lower - 1., upper + 1.
        grid = project_collision_grid(obstacles, resolution=resolution, ground_z=ground_z,
                                      domain=domain, fallback_bounds=fallback)
        floors = CollisionGrid(grid.lower, grid.lower, grid.resolution, np.zeros_like(grid.occupied))
        floors.paint(support, lower_z=ground_z - .05, upper_z=ground_z + .05)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=root, suffix='.npz', delete=False) as output:
                temporary = Path(output.name)
                np.savez(output, lower=grid.lower, resolution=grid.resolution, occupied=grid.occupied,
                         supported=floors.occupied.astype(bool),
                         dependency_paths=np.asarray([row[0] for row in dependencies], dtype=str),
                         dependency_mtimes=np.asarray([row[1] for row in dependencies], dtype=np.int64),
                         dependency_sizes=np.asarray([row[2] for row in dependencies], dtype=np.int64))
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return grid, floors.occupied.astype(bool)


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
