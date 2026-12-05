"""Read maintained scene semantics and cache the architectural extension once.

These are scene assets, never historical task episodes. Missing or stale assets
are explicit initialization failures; broad unlabelled floor is not a fallback.
"""
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from gr00t.rl.scene.occupancy import NoSafeRobotSpawn


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_region(directory, entry, width):
    with np.load(directory / entry['region_file'], allow_pickle=False) as region:
        shape = tuple(region['shape'])
        mask = np.unpackbits(region['mask_bits'], bitorder='little')[:np.prod(shape)].reshape(shape)
    y, x = np.nonzero(mask)
    y0, x0, _, _ = entry['bbox_grid_yx']
    return ((y+y0)*width+x+x0).astype(np.int64)


def semantic_directory(record, config):
    from gr00t.rl.simulator.isaacsim.scene_sources import original_scene_path
    source = original_scene_path(record.usd_path)
    if config.assets_root:
        root = Path(config.assets_root)
        choices = [root / record.scene_id, root / 'results' / record.scene_id]
    else:
        choices = [source.parent / 'support_semantics']
    directory = next((p for p in choices if (p/'semantic_index.json').is_file()), None)
    if directory is None:
        raise NoSafeRobotSpawn(f'Missing six-class scene semantic assets for {record.scene_id}; publish support_semantics beside the scene or configure assets_root')
    return directory


def load_scene_semantics(record, config):
    from gr00t.rl.simulator.isaacsim.scene_sources import original_scene_path
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    from gr00t.rl.scene import architectural_support_semantics as architecture
    source = original_scene_path(record.usd_path)
    directory = semantic_directory(record, config)
    index = json.loads((directory/'semantic_index.json').read_text())
    if index['scene'] != record.scene_id:
        raise NoSafeRobotSpawn('Semantic scene identity mismatch')
    metadata = json.loads((directory/'geometry'/f'{record.scene_id}.json').read_text())
    support = json.loads((directory/'support_grids'/f'{record.scene_id}.json').read_text())
    entities = json.loads((directory/'entities_geometry.json').read_text())
    source_sha = _hash(source)
    if source_sha != metadata['source_sha256'] or source_sha != support['source_sha256'] or source_sha != entities['source_sha256']:
        raise NoSafeRobotSpawn(f'Stale semantic source/cache version: {record.scene_id}')
    width = index['grid']['shape'][1]
    entries = index['semantics']
    cells = [_read_region(directory, e, width) for e in entries]
    with np.load(directory/'support_grids'/f'{record.scene_id}.npz', allow_pickle=False) as grid:
        owners, heights = grid['owners'], grid['heights']
    declared = json.loads((directory/'pilot_rules.json').read_text())['relations']
    extended = {'windowsill_on','beside_wall_floor','corner_floor'}
    if not extended.issubset(declared):
        names = ['semantic_index.json','entities_geometry.json','rooms.json','doors.json',
                 f'support_grids/{record.scene_id}.json',f'support_grids/{record.scene_id}.npz']
        key = hashlib.sha256((source_sha + _hash(architecture.__file__) + ''.join(_hash(directory/n) for n in names)).encode()).hexdigest()
        base = Path(config.cache_root) if config.cache_root else directory/'derived'
        cache = base/key
        try:
            cache.mkdir(parents=True,exist_ok=True)
        except OSError:
            if config.cache_root:
                raise
            cache=derived_cache_directory('support_semantics')/key
            cache.mkdir(parents=True,exist_ok=True)
        with (cache/'build.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (cache/'complete.json').is_file():
                rooms = json.loads((directory/'rooms.json').read_text())['rooms']
                doors = json.loads((directory/'doors.json').read_text())['doors']
                g = index['grid']
                candidates, issues = architecture.architectural_regions(entities['entities'],rooms,support,owners,heights,g['x0'],g['y0'],g['step_m'],doors)
                extra, arrays = [], {}
                for item in candidates:
                    y,x = np.nonzero(item['mask'])
                    if not len(y):
                        continue
                    anchor = item['anchor'];rid = item['room_id'];relation = item['relation']
                    ident = 'sem_'+hashlib.sha256('|'.join([record.scene_id,rid,anchor['id'],relation]).encode()).hexdigest()[:14]
                    extra.append(dict(id=ident,scene=record.scene_id,room_id=rid,room_label=next(r['label'] for r in rooms if r['id']==rid),anchor_id=anchor['id'],anchor_class=anchor['raw_class'],anchor_label=anchor['label'],relation=relation,label=next(r['label'] for r in rooms if r['id']==rid)+'的'+anchor['label'],rule=item['rule']))
                    arrays[ident] = (y*width+x).astype(np.int64)
                np.savez_compressed(cache/'regions.tmp.npz',**arrays)
                (cache/'regions.tmp.npz').replace(cache/'regions.npz')
                (cache/'complete.tmp.json').write_text(json.dumps(dict(entries=extra,issues=issues),ensure_ascii=False))
                (cache/'complete.tmp.json').replace(cache/'complete.json')
            extra = json.loads((cache/'complete.json').read_text())['entries']
            with np.load(cache/'regions.npz',allow_pickle=False) as arrays:
                cells.extend(arrays[e['id']].copy() for e in extra)
            entries = entries + extra
    if not entries:
        raise NoSafeRobotSpawn(f'No effective semantic regions: {record.scene_id}')
    return index['grid'], entries, cells, heights, source_sha
