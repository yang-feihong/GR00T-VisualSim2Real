"""Spatial freedom of an already verified sampling domain.

This is independent of semantic identity and physical support. A witness is a
pair of legal positions whose existing reference footprints do not overlap;
it is not a minimum point count or a new minimum surface area. In particular,
a long single-row sill can have a witness while many colocated points cannot.
"""
import numpy as np
from scipy.ndimage import label, find_objects


VERSION = 'reference_position_diversity_v1'


def inspect_sampling_extent(mask, fixed, step, width):
    """Inspect every connected component, including certified cell jitter.

    Return local XY witnesses. Cell-jitter offsets stay strictly inside the
    certified cell, so no numerical boundary escape is needed by a consumer.
    A failure is an investigation/hold, never evidence of wrong semantics.
    """
    mask, fixed = np.asarray(mask, bool), np.asarray(fixed, bool)
    if (mask.ndim != 2 or fixed.shape != mask.shape or (fixed & ~mask).any()
            or step <= 0 or width <= 0):
        raise ValueError('Invalid verified sampling domain')
    labels, count = label(mask, structure=np.ones((3, 3), dtype=np.int8))
    components = []
    for number, slices in enumerate(find_objects(labels), 1):
        yy, xx = np.nonzero(labels[slices] == number)
        yy += slices[0].start
        xx += slices[1].start
        xy = np.column_stack((xx, yy)).astype(float)*step
        freedom_units = np.where(fixed[yy, xx], 0., .5)
        reference_units = width/step
        witness = None
        spans = []
        for axis in (0, 1):
            coordinate_units = np.column_stack((xx, yy))[:, axis].astype(float)
            lower, upper = coordinate_units-freedom_units, coordinate_units+freedom_units
            lo, hi = int(np.argmin(lower)), int(np.argmax(upper))
            span_units = float(upper[hi]-lower[lo])
            span = span_units*step
            spans.append(span)
            moving_ends = int(freedom_units[lo]>0)+int(freedom_units[hi]>0)
            # Integer/half-integer grid coordinates avoid cancellation at
            # large local offsets. Open jitter-cell endpoints have zero draw
            # probability: equality is a witness only for two fixed centers.
            separated = span_units > reference_units if moving_ends else span_units >= reference_units
            if witness is None and separated:
                a, b = xy[lo].copy(), xy[hi].copy()
                inset = min(step/4, (span-width)/(2*moving_ends)) if moving_ends else 0.
                a[axis] -= step/2-inset if freedom_units[lo] else 0.
                b[axis] += step/2-inset if freedom_units[hi] else 0.
                witness = dict(positions_local_xy_m=[a.tolist(), b.tolist()],
                    separating_axis='xy'[axis], separation_m=float(b[axis]-a[axis]),
                    construction='interior_jitter_positions' if moving_ends else 'two_fixed_centers',
                    cell_indices_yx=[[int(yy[lo]), int(xx[lo])], [int(yy[hi]), int(xx[hi])]])
        components.append(dict(component=number, centers=len(xx),
            fixed_center_centers=int(fixed[yy, xx].sum()),
            span_with_certified_jitter_xy_m=spans,
            has_reference_separated_positions=witness is not None, witness=witness))
    return dict(version=VERSION, reference_width_m=float(width), step_m=float(step),
        components=components, connected_components=count,
        components_without_position_diversity=sum(not c['has_reference_separated_positions'] for c in components),
        has_reference_separated_positions=any(c['has_reference_separated_positions'] for c in components),
        scope='spatial extent only; does not establish semantic identity or physical support')


def prepare_sampling_extent(directory):
    """Record each component's freedom; retain raw masks and both prior proofs."""
    import hashlib
    import json
    from pathlib import Path
    import shapely
    from shapely.geometry import mapping
    from .collision_semantics_refresh import _mask_polygon
    from .support_semantics_publication import write_json
    from .support_sampling_admission import _sampling_rows, _clearance, _apply_subsets
    directory = Path(directory)
    def read(name):
        return json.loads((directory/name).read_text())
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    index = read('semantic_index.json')
    reference = read('sampling_geometry.json')
    exposure = read('sampling_exposure.json')
    base = _sampling_rows({r['id']: r for r in reference['regions']},
                          {r['id']: r for r in exposure['regions']})
    clearance = _clearance(directory,index,reference['source_sha256'],base)
    if not (directory/'sampling_clearance.json').is_file():
        raise ValueError('Missing reference base clearance before region extent check')
    base = _apply_subsets(base,clearance)
    grid, scene = index['grid'], index['scene']
    width = float(read(f'support_grids/{scene}.json').get('support_width_m', .05))
    with np.load(directory/'support_grids'/f'{scene}.npz', allow_pickle=False) as data:
        heights = data['heights']
    folder = directory/'sampling_extent_regions'
    folder.mkdir(exist_ok=True)
    rows = []
    for entry in index['semantics']:
        old = base[entry['id']]
        if digest(directory/old['region_file']) != old['region_sha256']:
            raise ValueError('Changed verified region before extent check')
        with np.load(directory/old['region_file'], allow_pickle=False) as data:
            dimensions = tuple(data['shape'])
            size = int(np.prod(dimensions))
            mask = np.unpackbits(data['mask_bits'], bitorder='little')[:size].reshape(dimensions).astype(bool)
            fixed = np.unpackbits(data['fixed_center_bits'], bitorder='little')[:size].reshape(dimensions).astype(bool)
        evidence = inspect_sampling_extent(mask, fixed, grid['step_m'], width)
        labels, _ = label(mask, structure=np.ones((3, 3), dtype=np.int8))
        selected = np.array([c['component'] for c in evidence['components'] if c['has_reference_separated_positions']], dtype=int)
        accepted = np.isin(labels, selected) & mask
        final_fixed = fixed & accepted
        inherited = np.array_equal(mask, accepted)
        row = dict(id=entry['id'], input_region_file=old['region_file'],
            input_region_sha256=old['region_sha256'], input_centers=int(mask.sum()),
            qualified_centers=int(accepted.sum()), fixed_center_centers=int(final_fixed.sum()),
            full_jitter_centers=int((accepted & ~final_fixed).sum()),
            withheld_centers=int((mask & ~accepted).sum()), inherits_verified_mask=inherited,
            extent=evidence, withholding_reason='component_has_no_reference_separated_legal_positions' if not inherited else None)
        if inherited:
            row.update(region_file=old['region_file'], region_sha256=old['region_sha256'])
        else:
            relative = 'sampling_extent_regions/'+entry['id']+'.npz'
            target = directory/relative
            temporary = target.with_suffix('.tmp.npz')
            a, b, _, _ = entry['bbox_grid_yx']
            np.savez_compressed(temporary, mask_bits=np.packbits(accepted, bitorder='little'),
                fixed_center_bits=np.packbits(final_fixed, bitorder='little'),
                shape=np.asarray(mask.shape), offset_yx=np.asarray([a, b]))
            temporary.replace(target)
            row.update(region_file=relative, region_sha256=digest(target))
            if accepted.any():
                geometry = _mask_polygon(accepted, grid['x0']+b*grid['step_m'],
                    grid['y0']+a*grid['step_m'], grid['step_m'])
                yy, xx = np.nonzero(accepted)
                row['entry_overrides'] = dict(region_file=relative, qualified_centers=int(accepted.sum()),
                    center_cell_area_m2=float(accepted.sum()*grid['step_m']**2),
                    sampling_has_fixed_centers=bool(final_fixed.any()),
                    height_min_m=float(heights[yy+a, xx+b].min()), height_max_m=float(heights[yy+a, xx+b].max()),
                    geometry=mapping(geometry), geometry_hash=hashlib.sha256(shapely.to_wkb(geometry)).hexdigest())
        rows.append(row)
    result = dict(version=VERSION, scene=scene,
        index_sha256=digest(directory/'semantic_index.json'),
        reference_geometry_sha256=digest(directory/'sampling_geometry.json'),
        exposure_sha256=digest(directory/'sampling_exposure.json'),
        clearance_sha256=digest(directory/'sampling_clearance.json'),
        algorithm_sha256=digest(Path(__file__)), regions=rows)
    write_json(directory/'sampling_extent.json', result)
    return result
