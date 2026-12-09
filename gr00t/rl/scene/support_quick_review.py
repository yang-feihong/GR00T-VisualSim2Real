"""Cheap component rejection: bad fragments never invalidate a good patch."""
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi

VERSION = 'component_quick_review_v1'


def repeated_strip_pattern(mask, step, reference_width):
    """Recognize a comb of parallel residual strips, using the support scale.

    Three separate slender patches must overlap along their long direction.
    Separate ordinary blocks and a normal block with stray pixels do not
    satisfy this pattern. No positions are joined or filled.
    """
    labels, _ = ndi.label(mask, np.ones((3, 3)))
    strips = {0: [], 1: []}
    for slices in ndi.find_objects(labels):
        lengths = np.array([s.stop-s.start for s in slices])*step
        axis = int(np.argmax(lengths))
        if lengths[1-axis] <= 4*reference_width and lengths[axis] >= 3*lengths[1-axis]:
            strips[axis].append((slices[axis].start*step, slices[axis].stop*step))
    for intervals in strips.values():
        for start, stop in intervals:
            if sum(min(stop, b)-max(start, a) >= reference_width for a,b in intervals) >= 3:
                return True
    return False


def select_components(mask, groups, relation, step, reference_width):
    """Keep dense ordinary patches or evidenced, continuous native narrow ones.

    The patch scale is the existing support reference, not a minimum point
    count. Each component is judged separately; a two-point speck beside a
    large patch must not remove that patch.
    """
    labels, count = ndi.label(mask, np.ones((3, 3)))
    surviving_groups = [g for g in groups if g['keep']]
    # A physically joined narrow group can still consist of disconnected pixel
    # chains. This quick path deliberately does not repair or join those chains.
    owners = {i: g for g in surviving_groups for i in g['original_grid_components']}
    by_component = {k: owners[i] for k, i in enumerate(sorted(owners), 1)}
    if count != len(by_component):
        raise ValueError('Position group and effective component mismatch')
    side = max(1, int(np.ceil(reference_width/step)))
    if side % 2 == 0:
        side += 1
    selected = np.zeros_like(mask, dtype=bool)
    rows = []
    repeated = repeated_strip_pattern(mask, step, reference_width)
    for k in range(1, count+1):
        component = labels == k
        g = by_component[k]
        dense = ndi.minimum_filter(component, size=side, mode='constant', cval=0)
        native = g.get('native_geometry') or {}
        if repeated:
            keep, reason = False, 'repeated_parallel_residual_strips'
        elif len(g['original_grid_components']) != 1:
            keep, reason = False, 'discontinuous_point_chain'
        elif dense.any():
            keep, reason = True, 'normal_dense_position_patch'
        elif (relation in ('on', 'windowsill_on') and native.get('native_narrow')
              and native.get('has_longitudinal_freedom') and native.get('confirmed')):
            keep, reason = True, 'continuous_evidenced_native_narrow_patch'
        else:
            keep, reason = False, 'fragment_without_normal_position_space'
        if keep:
            selected |= component
        rows.append(dict(component=k, centers=int(component.sum()), keep=keep, reason=reason))
    return selected, rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _mask(directory, row):
    with np.load(directory/row['region_file'], allow_pickle=False) as data:
        dims=tuple(data['shape']); size=int(np.prod(dims))
        mask=np.unpackbits(data['mask_bits'],bitorder='little')[:size].reshape(dims).astype(bool)
        fixed=np.unpackbits(data['fixed_center_bits'],bitorder='little')[:size].reshape(dims).astype(bool)
    return mask, fixed


def prepare_quick_review(directory, effective_rows):
    from .collision_semantics_refresh import _mask_polygon
    from .support_semantics_publication import write_json
    import shapely
    from shapely.geometry import mapping
    directory=Path(directory);index=_read(directory/'semantic_index.json');grid=index['grid']
    support=_read(directory/'support_grids'/(index['scene']+'.json'))
    position=_read(directory/'sampling_position_groups.json')
    groups={r['id']:r['groups'] for r in position['regions']}
    with np.load(directory/'support_grids'/(index['scene']+'.npz')) as data:heights=data['heights']
    rows=[];folder=directory/'sampling_quick_regions';folder.mkdir(exist_ok=True)
    for entry in index['semantics']:
        key=entry['id'];base=effective_rows[key];mask,fixed=_mask(directory,base)
        accepted,decisions=select_components(mask,groups[key],entry['relation'],grid['step_m'],support['support_width_m'])
        final_fixed=fixed&accepted;inherited=np.array_equal(mask,accepted)
        row=dict(id=key,input_region_file=base['region_file'],input_region_sha256=base['region_sha256'],
                 input_centers=int(mask.sum()),qualified_centers=int(accepted.sum()),
                 fixed_center_centers=int(final_fixed.sum()),full_jitter_centers=int((accepted&~final_fixed).sum()),
                 inherits_verified_mask=inherited,components=decisions)
        if inherited:
            row.update(region_file=base['region_file'],region_sha256=base['region_sha256'])
        else:
            relative='sampling_quick_regions/'+key+'.npz';target=directory/relative
            a,b,_,_=entry['bbox_grid_yx']
            np.savez_compressed(target,mask_bits=np.packbits(accepted,bitorder='little'),fixed_center_bits=np.packbits(final_fixed,bitorder='little'),shape=np.asarray(mask.shape),offset_yx=np.asarray([a,b]))
            row.update(region_file=relative,region_sha256=sha(target))
            if accepted.any():
                y,x=np.nonzero(accepted);geometry=_mask_polygon(accepted,grid['x0']+b*grid['step_m'],grid['y0']+a*grid['step_m'],grid['step_m'])
                row['entry_overrides']=dict(region_file=relative,qualified_centers=int(accepted.sum()),
                    center_cell_area_m2=float(accepted.sum()*grid['step_m']**2),sampling_has_fixed_centers=bool(final_fixed.any()),
                    height_min_m=float(heights[y+a,x+b].min()),height_max_m=float(heights[y+a,x+b].max()),
                    geometry=mapping(geometry),geometry_hash=hashlib.sha256(shapely.to_wkb(geometry)).hexdigest())
        rows.append(row)
    result=dict(version=VERSION,scene=index['scene'],source_sha256=position['source_sha256'],
                index_sha256=sha(directory/'semantic_index.json'),position_sha256=sha(directory/'sampling_position_groups.json'),
                algorithm_sha256=sha(__file__),regions=rows)
    write_json(directory/'sampling_quick_review.json',result)
    return result


def quick_rows(directory, index, effective_rows):
    from .support_sampling_admission import _validate_subsets, OVERRIDE_KEYS
    directory=Path(directory);proof=_read(directory/'sampling_quick_review.json')
    if (proof['version']!=VERSION or proof['scene']!=index['scene']
            or proof['source_sha256']!=_read(directory/'publication.json')['source_sha256']
            or proof['index_sha256']!=sha(directory/'semantic_index.json')
            or proof['position_sha256']!=sha(directory/'sampling_position_groups.json')
            or proof['algorithm_sha256']!=sha(__file__)):
        raise ValueError('Stale component quick review')
    rows={r['id']:r for r in proof['regions']}
    if len(rows)!=len(proof['regions']) or set(rows)!=set(effective_rows):
        raise ValueError('Incomplete component quick review')
    for key,row in rows.items():
        base=effective_rows[key];path=Path(row['region_file'])
        if (row['input_region_file']!=base['region_file'] or row['input_region_sha256']!=base['region_sha256']
                or row['input_centers']!=base['qualified_centers']
                or sum(r['centers'] for r in row['components'])!=row['input_centers']
                or sum(r['centers'] for r in row['components'] if r['keep'])!=row['qualified_centers']
                or path.is_absolute() or '..' in path.parts):
            raise ValueError('Invalid component quick review context')
        if row['inherits_verified_mask']:
            if any(row[k]!=base[k] for k in ('region_file','region_sha256','qualified_centers','fixed_center_centers')):
                raise ValueError('Changed inherited quick review mask')
        elif path.parts[0]!='sampling_quick_regions':
            raise ValueError('Invalid component quick review path')
        elif row['qualified_centers']:
            if set(row['entry_overrides'])!=OVERRIDE_KEYS or row['entry_overrides']['region_file']!=row['region_file'] or row['entry_overrides']['qualified_centers']!=row['qualified_centers']:
                raise ValueError('Invalid component quick review overrides')
    _validate_subsets(directory,effective_rows,rows,'component quick review')
    return rows
