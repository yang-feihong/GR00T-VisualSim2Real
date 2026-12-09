"""Position freedom grouped by physical support, not pixel connectivity.

Only independently certified native narrow sources may join disconnected grid
components. Broad-source remnants and ground regions never borrow freedom
from another component, semantic entry, source instance or room.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import mapping, shape

from .support_native_shape import source_strip_certificate, runtime_bindings
from .support_position_freedom import configuration_freedom, native_window_sill_domain

VERSION = 'source_geometry_position_groups_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def code_bindings():
    return dict(native_geometry=runtime_bindings(),
                group_algorithm_sha256=sha(Path(__file__)))


def reference_component_groups(cells_yx, heights, component_ids, native_components,
                               step, width, flatness):
    """Join native components whose verified reference footprints overlap.

    Call within ONE semantic/source/room entry. Height continuity uses the
    existing flatness tolerance; the radius is the existing reference width.
    No unverified intermediate point is added to a sampling mask.
    """
    ids = np.asarray(component_ids, int)
    parent = {int(i):int(i) for i in np.unique(ids)}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    selected = np.flatnonzero(np.isin(ids, list(native_components)))
    links = set()
    if len(selected) > 1:
        coordinates = np.asarray(cells_yx, float)[selected]
        coordinates -= coordinates.min(axis=0)
        pairs = cKDTree(coordinates).query_pairs(width/step, output_type='ndarray')
        pairs = selected[pairs]
        for a,b in pairs:
            ca,cb = int(ids[a]),int(ids[b])
            if ca == cb or abs(float(heights[a])-float(heights[b])) >= flatness:
                continue
            links.add(tuple(sorted((ca,cb))))
            ra,rb = root(ca),root(cb)
            if ra != rb:
                parent[max(ra,rb)] = min(ra,rb)
    groups = {}
    for i in sorted(parent):
        groups.setdefault(root(i),[]).append(i)
    return list(groups.values()), [list(pair) for pair in sorted(links)]


def extent_witness(cells_yx, fixed, step, width):
    """Attained reference-separated positions, without relabelling pixels."""
    cells = np.asarray(cells_yx, int)
    xy = (cells[:, ::-1]-cells[:, ::-1].min(0)).astype(float)
    moving = ~np.asarray(fixed, bool)
    margin = np.where(moving,.5,0.)
    spans, witness = [], None
    for axis in (0,1):
        lower,upper = xy[:,axis]-margin,xy[:,axis]+margin
        low,high = int(lower.argmin()),int(upper.argmax())
        span = float(upper[high]-lower[low])
        spans.append(span*step)
        separated = span > width/step if moving[low] or moving[high] else span >= width/step
        if separated and witness is None:
            witness = dict(axis='xy'[axis], endpoint_cells_yx=cells[[low,high]].tolist(),
                           span_with_certified_jitter_m=span*step)
    return dict(has_reference_separated_positions=witness is not None,
                span_with_certified_jitter_xy_m=spans, witness=witness)


def _native_backing(check, entry, xy, z):
    from .support_sampling_geometry import NUMERICAL_TOLERANCE_M
    from .window_sill_geometry import room_side
    allowed = {entry['anchor_id']}
    if entry['relation'] == 'windowsill_on':
        allowed.update(k for k,e in check.entities.items() if e['raw_class'] in ('wall','windowsill','window_sill'))
    backing = check.backing(allowed,float(z.min()-check.flatness),float(z.max()+check.flatness))
    if entry['relation'] == 'windowsill_on':
        rule = entry['rule'];room = shape(check.rooms[entry['room_id']]['geometry'])
        sign = room_side(rule['window_body'],room,rule['room_link_max_m']+rule['window_body'].get('room_connection_extra_m',0.))
        if sign != rule['room_interior_side'] or sign not in (-1,1):
            raise ValueError('Window native support has inconsistent room side')
        backing = native_window_sill_domain(backing,rule['window_body'],sign,rule['room_link_max_m'])
    backing = backing.buffer(NUMERICAL_TOLERANCE_M)
    points = shapely.points(xy)
    parts = [p for p in shapely.get_parts(backing) if shapely.intersects(p,points).any()]
    if len(parts) != 1 or not shapely.intersects(parts[0],points).all():
        return None, dict(confirmed=False,investigation=True,
                          reason='native_support_is_not_one_unambiguous_connected_surface',matching_parts=len(parts))
    return parts[0], None


def native_geometry(backing, xy, fixed, step, width):
    """Certify a strip or a uniformly thin curved source, before occupancy."""
    from .support_sampling_geometry import NUMERICAL_TOLERANCE_M
    strip = source_strip_certificate(backing,xy,fixed,step,width,
                                     topology_padding_m=NUMERICAL_TOLERANCE_M)
    if not strip['confirmed']:
        return strip
    narrow = (strip['reference_center_normal_span_upper_bound_m'] <=
              width+strip['whole_cell_certification_loss_bound_m'])
    result = dict(confirmed=True,investigation=False,native_narrow=narrow,
                  width_scale_m=strip['physical_strip_width_m'],
                  has_longitudinal_freedom=strip['has_longitudinal_freedom'],strip=strip,
                  source_bounds_xy_m=list(backing.bounds),
                  source_geometry_sha256=hashlib.sha256(shapely.to_wkb(backing)).hexdigest())
    if not narrow and hasattr(shapely,'maximum_inscribed_circle'):
        circle = shapely.maximum_inscribed_circle(backing,tolerance=NUMERICAL_TOLERANCE_M)
        diameter_upper = 2*(circle.length+NUMERICAL_TOLERANCE_M)
        if diameter_upper < 2*width:
            result.update(native_narrow=True,width_scale_m=diameter_upper,
                          curved_source_diameter_upper_bound_m=diameter_upper,
                          inscribed_circle_tolerance_m=NUMERICAL_TOLERANCE_M)
            witness = extent_witness(np.rint((xy-xy.min(0))/step).astype(int)[:,::-1],fixed,step,
                                      max(width,diameter_upper))
            result['has_longitudinal_freedom'] = witness['has_reference_separated_positions']
    return result


def _group_statistics(mask, fixed, cells_yx, step, width):
    return dict(actual=configuration_freedom(mask,fixed,step,width),
                extent=extent_witness(cells_yx,fixed[mask],step,width))


def prepare_position_groups(directory, source):
    from .support_sampling_geometry import SceneSamplingCheck
    from .support_sampling_admission import _geometry,_exposure,_sampling_rows,_clearance,_apply_subsets
    from .support_semantics_publication import write_json
    from .collision_semantics_refresh import _mask_polygon
    directory = Path(directory)
    index = read(directory/'semantic_index.json');scene = index['scene'];grid = index['grid']
    source_sha = sha(source)
    geometry = _geometry(directory,index,source_sha)
    exposure = _exposure(directory,index,source_sha,geometry)
    continuous = _sampling_rows(geometry,exposure)
    base = _apply_subsets(continuous,_clearance(directory,index,source_sha,continuous))
    bindings = code_bindings();check = None;rows = []
    with np.load(directory/'support_grids'/(scene+'.npz')) as data:
        heights = data['heights']
    width = float(read(directory/'support_grids'/(scene+'.json'))['support_width_m'])
    flatness = float(read(directory/'support_grids'/(scene+'.json'))['flatness_m'])
    for entry in index['semantics']:
        old = base[entry['id']]
        if sha(directory/old['region_file']) != old['region_sha256']:
            raise ValueError('Changed continuous input before physical grouping')
        with np.load(directory/old['region_file']) as data:
            dimensions = tuple(data['shape']);size = int(np.prod(dimensions))
            mask = np.unpackbits(data['mask_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
            fixed = np.unpackbits(data['fixed_center_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
        labels,count = ndi.label(mask,structure=np.ones((3,3)))
        yy,xx = np.nonzero(mask);a,b,_,_ = entry['bbox_grid_yx']
        cells = np.column_stack((yy,xx));global_yx = cells+[a,b]
        xy = np.column_stack((grid['x0']+global_yx[:,1]*grid['step_m'],
                              grid['y0']+global_yx[:,0]*grid['step_m']))
        z = heights[global_yx[:,0],global_yx[:,1]]
        ids = labels[yy,xx];native = {};polygons = {};eligible = set()
        if entry['relation'] in ('on','windowsill_on'):
            for number in range(1,count+1):
                selected = ids==number
                component_mask = labels == number
                # Broad verified domains need no expensive native-width query.
                # Native geometry is only an exception for a narrow domain.
                if configuration_freedom(component_mask, fixed & component_mask,
                        grid['step_m'], width)['has_two_directional_reference_freedom']:
                    continue
                if check is None:
                    check = SceneSamplingCheck(directory,source)
                polygon,error = _native_backing(check,entry,xy[selected],z[selected])
                info = error or native_geometry(polygon,xy[selected],fixed[yy[selected],xx[selected]],grid['step_m'],width)
                native[number],polygons[number] = info,polygon
                if info.get('native_narrow'):
                    eligible.add(number)
        groups,links = reference_component_groups(cells,z,ids,eligible,grid['step_m'],width,flatness)
        # A transitive chain may reach another level/shape. Its combined native
        # source must still certify narrow geometry; otherwise retain the
        # original components and decide each independently.
        resolved = []
        for members in groups:
            if len(members)>1:
                selected = np.isin(ids,members)
                polygon,error = _native_backing(check,entry,xy[selected],z[selected])
                info = error or native_geometry(polygon,xy[selected],fixed[yy[selected],xx[selected]],grid['step_m'],width)
                if info.get('native_narrow'):
                    resolved.append((members,info,polygon))
                else:
                    resolved.extend(([number],native[number],polygons[number]) for number in members)
            else:
                number = members[0]
                resolved.append((members,native.get(number),polygons.get(number)))
        accepted = np.zeros_like(mask);decisions = []
        for number,(members,info,polygon) in enumerate(resolved,1):
            selected = np.isin(ids,members)
            local_mask = np.zeros_like(mask);local_mask[yy[selected],xx[selected]] = True
            statistics = _group_statistics(local_mask,fixed&local_mask,cells[selected],grid['step_m'],width)
            actual,extent = statistics['actual'],statistics['extent']
            investigation = False
            if actual['has_two_directional_reference_freedom']:
                keep,reason = True,'verified_two_directional_position_domain'
            elif not extent['has_reference_separated_positions']:
                keep,reason = False,'no_reference_separated_positions_on_this_source_group'
            elif entry['relation'] not in ('on','windowsill_on'):
                keep,reason = False,'ground_semantic_fragment_lacks_two_directional_freedom'
            elif not info['confirmed']:
                keep,reason,investigation = False,info['reason'],True
            elif info['native_narrow'] and info['has_longitudinal_freedom']:
                keep,reason = True,'verified_native_narrow_source_position_group'
            else:
                keep,reason = False,('broad_source_leaves_only_narrow_remainder' if not info['native_narrow']
                                    else 'short_remaining_fragment_of_native_source')
            if keep:
                accepted |= local_mask
            decision = dict(group=number,original_grid_components=members,centers=int(selected.sum()),
                            keep=keep,reason=reason,investigation=investigation,**statistics)
            if info is not None:
                decision['native_geometry'] = info
                if keep and info.get('native_narrow'):
                    decision['native_source_geometry'] = mapping(polygon)
            decisions.append(decision)
        final_fixed = fixed&accepted;inherited = np.array_equal(mask,accepted)
        row = dict(id=entry['id'],input_region_file=old['region_file'],input_region_sha256=old['region_sha256'],
                   input_centers=int(mask.sum()),qualified_centers=int(accepted.sum()),
                   fixed_center_centers=int(final_fixed.sum()),full_jitter_centers=int((accepted&~final_fixed).sum()),
                   inherits_verified_mask=inherited,groups=decisions,candidate_component_links=links,
                   investigations=sum(g['investigation'] for g in decisions))
        if inherited:
            row.update(region_file=old['region_file'],region_sha256=old['region_sha256'])
        else:
            relative = 'sampling_group_regions/'+entry['id']+'.npz';target = directory/relative
            target.parent.mkdir(exist_ok=True);temporary = target.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,mask_bits=np.packbits(accepted,bitorder='little'),
                fixed_center_bits=np.packbits(final_fixed,bitorder='little'),shape=np.asarray(mask.shape),offset_yx=np.array([a,b]))
            temporary.replace(target);row.update(region_file=relative,region_sha256=sha(target))
            if accepted.any():
                polygon = _mask_polygon(accepted,grid['x0']+b*grid['step_m'],grid['y0']+a*grid['step_m'],grid['step_m'])
                ay,ax = np.nonzero(accepted)
                row['entry_overrides'] = dict(region_file=relative,qualified_centers=int(accepted.sum()),
                    center_cell_area_m2=float(accepted.sum()*grid['step_m']**2),sampling_has_fixed_centers=bool(final_fixed.any()),
                    height_min_m=float(heights[ay+a,ax+b].min()),height_max_m=float(heights[ay+a,ax+b].max()),
                    geometry=mapping(polygon),geometry_hash=hashlib.sha256(shapely.to_wkb(polygon)).hexdigest())
        rows.append(row)
    if code_bindings()!=bindings:
        raise ValueError('Physical position grouping code changed during preparation')
    result = dict(version=VERSION,scene=scene,source_sha256=source_sha,
                  index_sha256=sha(directory/'semantic_index.json'),
                  geometry_sha256=sha(directory/'sampling_geometry.json'),
                  exposure_sha256=sha(directory/'sampling_exposure.json'),
                  clearance_sha256=sha(directory/'sampling_clearance.json'),
                  runtime_bindings=bindings,regions=rows,
                  investigations=sum(r['investigations'] for r in rows),
                  scope='subset of continuously verified centers; native-source reference groups replace pixel-component extent filtering')
    write_json(directory/'sampling_position_groups.json',result)
    return result


def position_rows(directory, index, sampling_rows):
    """Load source-bound, reject-only position groups for shared sampling."""
    from .support_sampling_admission import OVERRIDE_KEYS, _validate_subsets
    directory = Path(directory)
    path = directory/'sampling_position_groups.json'
    if not path.exists():
        return {}
    proof = read(path)
    expected = {'index_sha256': 'semantic_index.json',
                'geometry_sha256': 'sampling_geometry.json',
                'exposure_sha256': 'sampling_exposure.json',
                'clearance_sha256': 'sampling_clearance.json'}
    if (proof['version'] != VERSION or proof['scene'] != index['scene']
            or proof['source_sha256'] != read(directory/'publication.json')['source_sha256']
            or proof['runtime_bindings'] != code_bindings()
            or any(proof[key] != sha(directory/name) for key, name in expected.items())):
        raise ValueError('Stale physical position grouping evidence')
    rows = {r['id']: r for r in proof['regions']}
    if len(rows) != len(proof['regions']) or set(rows) != set(sampling_rows):
        raise ValueError('Incomplete physical position groups')
    for key, row in rows.items():
        base = sampling_rows[key]
        relative = Path(row['region_file'])
        groups = row['groups']
        components = [i for g in groups for i in g['original_grid_components']]
        if (row['input_region_file'] != base['region_file']
                or row['input_region_sha256'] != base['region_sha256']
                or row['input_centers'] != base['qualified_centers']
                or sum(g['centers'] for g in groups) != row['input_centers']
                or sum(g['centers'] for g in groups if g['keep']) != row['qualified_centers']
                or len(components) != len(set(components))
                or any(g['keep'] and g['investigation'] for g in groups)
                or row['fixed_center_centers'] + row['full_jitter_centers'] != row['qualified_centers']
                or relative.is_absolute() or '..' in relative.parts):
            raise ValueError('Invalid physical position group context: '+key)
        if row['inherits_verified_mask']:
            if any(row[k] != base[k] for k in ('region_file', 'region_sha256',
                                             'qualified_centers', 'fixed_center_centers')):
                raise ValueError('Invalid inherited physical position mask')
        elif relative.parts[0] != 'sampling_group_regions':
            raise ValueError('Invalid physical position subset path')
        elif row['qualified_centers']:
            overrides = row['entry_overrides']
            if (set(overrides) != OVERRIDE_KEYS or overrides['region_file'] != row['region_file']
                    or overrides['qualified_centers'] != row['qualified_centers']
                    or overrides['sampling_has_fixed_centers'] != bool(row['fixed_center_centers'])):
                raise ValueError('Invalid physical position subset metadata')
    _validate_subsets(directory, sampling_rows, rows, 'physical position groups')
    return rows
