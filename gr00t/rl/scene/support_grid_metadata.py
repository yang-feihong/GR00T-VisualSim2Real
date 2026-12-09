"""Install a freshly probed field into a private semantic rebuild directory."""

import hashlib
import json
from pathlib import Path
import numpy as np


def install_support_field(directory, field_directory, categories):
    """Regenerate owner statistics and invalidate all old sampling proofs.

    This does not publish an asset. All six semantic relations must be rebuilt
    against the returned grid, followed by independent consumer validation.
    """
    from .scene_geometry import surface_type
    from .support_semantics_publication import write_json
    from gr00t.rl.simulator.isaacsim.collision_mesh import support_reader_fingerprint
    directory, field_directory = Path(directory), Path(field_directory)
    read = lambda p: json.loads(p.read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result = read(field_directory/'field.json')
    evidence = result['evidence']
    index = read(directory/'semantic_index.json')
    scene = index['scene']
    support_path = directory/'support_grids'/(scene+'.json')
    support = read(support_path)
    entities_info = read(directory/'entities_geometry.json')
    entities = {e['id']: e for e in entities_info['entities']}
    if (result['scene'] != scene or support['source_sha256'] != evidence['source_sha256']
            or entities_info['source_sha256'] != evidence['source_sha256']
            or sha(field_directory/'field.npz') != result['field_sha256']
            or evidence['geometry_reader_sha256'] != support_reader_fingerprint()):
        raise ValueError('Stale complete support field')
    for name, digest in evidence['algorithm_dependencies'].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed support field algorithm: '+name)
    for name, digest in evidence.get('query_domain_inputs', {}).items():
        if name not in ('rooms.json', 'entities_geometry.json') or sha(directory/name) != digest:
            raise ValueError('Changed structured support query domain: '+name)
    with np.load(field_directory/'field.npz', allow_pickle=False) as data:
        owners, heights = data['owners'].copy(), data['heights'].copy()
    grid = result['grid']
    if (list(owners.shape) != grid['shape'] or owners.shape != heights.shape
            or np.any((owners >= 0) != np.isfinite(heights))):
        raise ValueError('Invalid complete support field arrays')
    identities = {v: k for k, v in evidence['owner_identities'].items()}
    if len(identities) != len(evidence['owner_identities']):
        raise ValueError('Duplicate support owner identity')
    valid = owners >= 0
    owned, values = owners[valid], heights[valid]
    order = np.argsort(owned, kind='stable')
    batches = np.split(order, np.flatnonzero(np.diff(owned[order]))+1) if len(order) else []
    objects, raw_stats, category_stats = [], {}, {}
    coarse = np.full(owners.shape, -1, np.int8)
    coarse_values = np.empty(len(owned), np.int8)
    for batch in batches:
        owner = int(owned[batch[0]])
        entity = entities[identities[owner]]
        kind = entity['raw_class']
        if kind not in categories:
            raise ValueError('Missing maintained support category: '+kind)
        labels = {surface_type(p) for p in entity['source_primitives']}
        if len(labels) != 1:
            raise ValueError('Ambiguous runtime surface labels: '+entity['id'])
        coarse_values[batch] = next(iter(labels))
        z = values[batch]
        area = len(batch)*grid['step_m']**2
        objects.append(dict(asset=entity['id'], owner_id=owner, raw_class=kind,
                            category=categories[kind], source_primitives=entity['source_primitives'],
                            height_min_m=float(z.min()), height_max_m=float(z.max()),
                            median_height_m=float(np.median(z)),
                            qualified_center_samples=len(batch), projected_area_m2=area))
        for key, stats in ((kind, raw_stats), (categories[kind], category_stats)):
            row = stats.setdefault(key, dict(assets=0, projection_m2=0.))
            row['assets'] += 1
            row['projection_m2'] += area
    coarse_values[(coarse_values == 5) & (values < .12)] = 0
    coarse[valid] = coarse_values
    output = directory/'support_grids'/(scene+'.npz')
    temporary = output.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, owners=owners, heights=heights, coarse=coarse)
    temporary.replace(output)
    support.update(objects=objects, candidate_asset_count=len(objects),
                   raw_class_stats=raw_stats, category_stats=category_stats,
                   runtime_projection_m2={str(int(k)): float(n*grid['step_m']**2)
                       for k, n in zip(*np.unique(coarse_values, return_counts=True))},
                   grid_shape=grid['shape'], grid_step_m=grid['step_m'],
                   grid_centers_tested=owners.size, qualified_center_samples=int(valid.sum()),
                   lower=evidence['source_lower_xy_m'], upper=evidence['source_upper_xy_m'],
                   physical_support_reprobed=True,
                   geometry_reader_sha256=evidence['geometry_reader_sha256'],
                   complete_source_support_domain=evidence['complete_source_domain'],
                   complete_structured_support_domain=True,
                   support_grid_allocation_scope=evidence.get('allocation_scope', 'all_upward_source_surfaces'),
                   support_grid_domain_evidence_sha256=sha(field_directory/'field.json'))
    index['grid'] = grid
    write_json(support_path, support)
    write_json(directory/'semantic_index.json', index)
    write_json(directory/'support_grid_domain_evidence.json', result)
    for name in ('sampling_geometry.json', 'sampling_exposure.json',
                 'sampling_clearance.json', 'sampling_extent.json', 'sampling_admission.json'):
        (directory/name).unlink(missing_ok=True)
    publication = read(directory/'publication.json')
    publication.update(maintenance_stage_only=True, final_acceptance_ready=False,
                       support_grid_rebuild_status='complete_field_semantic_rebuild_pending')
    write_json(directory/'publication.json', publication)
    return dict(scene=scene, grid=grid, objects=len(objects), qualified_centers=int(valid.sum()),
                semantic_rebuild_required=True, not_published=True)
