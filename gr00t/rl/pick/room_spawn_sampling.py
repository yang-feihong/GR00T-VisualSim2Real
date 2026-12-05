"""Pick-owned same-room spawn domain; no door or basket-only reset changes."""
import json

import torch

from gr00t.rl.scene.occupancy import NoSafeRobotSpawn


class RoomSpawnSampler:
    """Static room pools; candidate/point intersections run as GPU tensor batches."""

    def __init__(self, pools, region_rooms):
        self.pools = pools
        self.region_rooms = region_rooms

    def sample(self, target_xy, region, uniform, minimum, maximum, *, batch_size=128):
        shape = target_xy.shape[:-1]
        target = target_xy.reshape(-1, 2)
        room = self.region_rooms[region.reshape(-1)]
        draws = uniform.reshape(-1)
        result = torch.zeros_like(target)
        found = torch.zeros(len(target), device=target.device, dtype=torch.bool)
        # This loop is over static room pools and bounded tensor chunks, never environments.
        for index, positions in enumerate(self.pools):
            if not len(positions):
                continue
            columns = torch.where(room == index)[0]
            for active in columns.split(batch_size):
                if not len(active):
                    continue
                distance2 = ((target[active, None] - positions[None]) ** 2).sum(-1)
                eligible = (distance2 >= minimum ** 2) & (distance2 <= maximum ** 2)
                cumulative = eligible.cumsum(-1, dtype=torch.int32)
                count = cumulative[:, -1]
                rank = (draws[active] * count).long().clamp_min(0) + 1
                chosen = torch.searchsorted(cumulative, rank[:, None].to(cumulative.dtype), right=False)[:, 0]
                result[active] = positions[chosen.clamp_max(len(positions) - 1)]
                found[active] = count > 0
        return result.reshape(*shape, 2), found.reshape(shape)


def room_spawn_sampler(record, geometry, occupancy, catalog, config):
    """Rasterize maintained room polygons once on existing free-floor grid centers."""
    from shapely import contains_xy
    from shapely.geometry import shape
    from gr00t.rl.pick.semantic_assets import semantic_directory

    if not hasattr(geometry, 'pick_room_spawn_samplers'):
        geometry.pick_room_spawn_samplers = {}
    directory = semantic_directory(record, config.semantic_sampling)
    path = directory / 'rooms.json'
    key = (str(path), path.stat().st_mtime_ns, id(occupancy), id(catalog))
    if key not in geometry.pick_room_spawn_samplers:
        rooms = json.loads(path.read_text())['rooms']
        by_id = {r['id']: r for r in rooms}
        ids = list(dict.fromkeys(e['room_id'] for e in catalog.entries))
        if any(rid not in by_id for rid in ids):
            raise NoSafeRobotSpawn(f'Missing target room geometry: {record.scene_id}')
        xy = occupancy.floor_positions.detach().cpu().numpy()
        pools = []
        for rid in ids:
            mask = contains_xy(shape(by_id[rid]['geometry']), xy[:, 0], xy[:, 1])
            pools.append(occupancy.floor_positions[torch.as_tensor(mask, device=geometry.device)])
        region_rooms = torch.tensor([ids.index(e['room_id']) for e in catalog.entries],
                                    device=geometry.device, dtype=torch.long)
        geometry.pick_room_spawn_samplers[key] = RoomSpawnSampler(pools, region_rooms)
    return geometry.pick_room_spawn_samplers[key]


def sample_room_starts_batch(record, geometry, occupancy, catalog, target_xy, region, random, config):
    sampler = room_spawn_sampler(record, geometry, occupancy, catalog, config)
    start, found = sampler.sample(target_xy, region, random[..., 2],
                                  config.spawn_distance_min_m, config.spawn_distance_max_m)
    delta = target_xy - start
    heading = torch.atan2(delta[..., 1], delta[..., 0])
    yaw = heading + (random[..., 3] - .5) * (torch.pi / 5)
    return start, yaw, heading, found
