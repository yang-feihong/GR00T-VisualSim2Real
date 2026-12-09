"""Read validated, offline-published six-class scene semantics.

These are scene assets, never historical task episodes. Missing or stale assets
are explicit initialization failures; broad unlabelled floor is not a fallback.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from gr00t.rl.scene.occupancy import NoSafeRobotSpawn


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_region(directory, entry, width, *, with_fixed=False):
    with np.load(directory / entry['region_file'], allow_pickle=False) as region:
        shape = tuple(region['shape'])
        mask = np.unpackbits(region['mask_bits'], bitorder='little')[:np.prod(shape)].reshape(shape)
        fixed = (np.unpackbits(region['fixed_center_bits'], bitorder='little')[:np.prod(shape)].reshape(shape)
                 if 'fixed_center_bits' in region else np.zeros(shape, dtype=bool))
        if (fixed.astype(bool) & ~mask.astype(bool)).any():
            raise NoSafeRobotSpawn('Fixed sampling centers must belong to their admitted region')
    y, x = np.nonzero(mask)
    y0, x0, _, _ = entry['bbox_grid_yx']
    cells = ((y+y0)*width+x+x0).astype(np.int64)
    if with_fixed:
        fy, fx = np.nonzero(fixed)
        return cells, ((fy+y0)*width+fx+x0).astype(np.int64)
    return cells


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
    from gr00t.rl.pick.semantic_sampling_config import RELATIONS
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
    rules = json.loads((directory/'pilot_rules.json').read_text())
    publication = json.loads((directory/'publication.json').read_text())
    schema = 'structured_support_semantics_architecture_v2'
    if (index.get('schema') != schema or rules.get('schema') != schema
            or publication.get('schema') != schema
            or set(rules.get('relations', [])) != set(RELATIONS)
            or set(publication.get('relations', [])) != set(RELATIONS)):
        raise NoSafeRobotSpawn(f'Six-class semantic assets require offline upgrade: {record.scene_id}')
    if publication.get('source_sha256') != source_sha:
        raise NoSafeRobotSpawn(f'Stale semantic publication version: {record.scene_id}')
    width = index['grid']['shape'][1]
    from gr00t.rl.scene.support_sampling_admission import admitted_entries
    try:
        entries = admitted_entries(directory, index, source_sha)
    except (ValueError, KeyError, OSError) as error:
        raise NoSafeRobotSpawn(f'Invalid semantic sampling admission: {record.scene_id}: {error}') from error
    cells = []
    for entry in entries:
        region_cells, fixed_cells = _read_region(directory, entry, width, with_fixed=True)
        entry['_fixed_center_cells'] = fixed_cells
        cells.append(region_cells)
    with np.load(directory/'support_grids'/f'{record.scene_id}.npz', allow_pickle=False) as grid:
        heights = grid['heights']
    if not entries:
        raise NoSafeRobotSpawn(f'No admitted semantic regions: {record.scene_id}')
    return {**index['grid'], 'support_width_m':float(support.get('support_width_m', .05))}, entries, cells, heights, source_sha
