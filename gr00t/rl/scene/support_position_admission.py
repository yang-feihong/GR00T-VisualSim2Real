"""Reject-only position-freedom admission with independently traced causes.

Geometric backing, source identity and exposure are prerequisites. This stage
distinguishes an intrinsically narrow exterior support from a narrow remainder
of a broader source, without a point-count or support-area threshold.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import mapping
from scipy.ndimage import label, find_objects

from .support_position_freedom import configuration_freedom

VERSION = 'source_explained_position_freedom_v2'
NON_FLOOR = ('on', 'windowsill_on')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def code_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in
            ('support_position_admission.py', 'support_position_freedom.py',
             'support_component_audit.py', 'support_native_shape.py')}


def component_decision(relation, actual, cause=None, native_shape=None):
    if actual['has_two_directional_reference_freedom']:
        return dict(keep=True, reason='verified_two_directional_position_domain', investigation=False)
    if cause is None:
        raise ValueError('Missing independent cause trace for narrow component')
    native = cause['native_reference_domain']
    if cause['independent_legal_outside_raw']:
        return dict(keep=False, reason='independent_predicate_finds_unrepresented_positions', investigation=True)
    if not native['covers_actual_component']:
        return dict(keep=False, reason='source_context_does_not_cover_verified_component', investigation=True)
    if relation in NON_FLOOR and not native['has_two_directional_reference_freedom']:
        if native_shape is None:
            raise ValueError('Missing physical native-source shape certificate')
        if not native_shape['confirmed']:
            return dict(keep=False, reason=native_shape['reason'], investigation=True)
        if native_shape['intrinsically_narrow']:
            return dict(keep=True, reason='intrinsically_narrow_exterior_source_on_same_lattice', investigation=False)
        return dict(keep=False, investigation=False,
                    reason='exposed_rim_of_broad_source_surface' if native_shape['reason']=='source_itself_is_broad'
                    else 'short_remaining_fragment_of_native_strip')
    return dict(keep=False, investigation=False,
                reason='narrow_remainder_of_broader_exterior_source' if native['has_two_directional_reference_freedom']
                else 'intrinsically_narrow_ground_semantic_sliver')


def unpack(path):
    with np.load(path, allow_pickle=False) as data:
        shape = tuple(data['shape'])
        size = int(np.prod(shape))
        mask = np.unpackbits(data['mask_bits'], bitorder='little')[:size].reshape(shape).astype(bool)
        fixed = np.unpackbits(data['fixed_center_bits'], bitorder='little')[:size].reshape(shape).astype(bool)
    return mask, fixed


def native_shape_rows(directory, index, cause, previous):
    from .support_native_shape import VERSION as SHAPE_VERSION, runtime_bindings
    directory = Path(directory)
    proof = read(directory/'sampling_native_source_shapes.json')
    if (proof['version'] != SHAPE_VERSION or proof['scene'] != index['scene']
            or proof['source_sha256'] != previous['source_sha256']
            or proof['index_sha256'] != sha(directory/'semantic_index.json')
            or proof['extent_sha256'] != sha(directory/'sampling_extent.json')
            or proof['cause_report_sha256'] != sha(directory/'sampling_component_causes.json')
            or proof['runtime_bindings'] != runtime_bindings()):
        raise ValueError('Stale physical native-source shape certificate')
    rows = {(r['id'],r['component']):r for r in proof['rows']}
    expected = {(r['id'],r['component']):r for r in cause['rows']
                if r['relation'] in NON_FLOOR and not r['native_reference_domain']['has_two_directional_reference_freedom']}
    if len(rows) != len(proof['rows']) or set(rows) != set(expected):
        raise ValueError('Incomplete physical native-source shape evidence')
    if any(row['component_centers'] != expected[key]['component_centers'] for key,row in rows.items()):
        raise ValueError('Native-source shape/cause component mismatch')
    return {key:row['certificate'] for key,row in rows.items()}


def prepare_position_admission(directory, cause_report, diagnostic_report):
    """Materialize source-explained subsets after all continuous checks."""
    from .collision_semantics_refresh import _mask_polygon
    from .support_semantics_publication import write_json
    directory = Path(directory)
    prior_path = directory/'sampling_position_admission.json'
    if prior_path.exists():
        prior = read(prior_path)
        if prior['version'] != VERSION or prior['algorithm_dependencies'] != code_hashes():
            history = directory/'position_proof_history'/sha(prior_path)[:16]
            history.mkdir(parents=True, exist_ok=True)
            for name in ('sampling_position_admission.json','sampling_admission.json',
                         'publication.json','region_quality.json'):
                path = directory/name
                if path.exists() and not (history/name).exists():
                    (history/name).write_bytes(path.read_bytes())
            write_json(history/'mask_references.json',
                       {row['region_file']:row['region_sha256'] for row in prior['regions']})
    index = read(directory/'semantic_index.json')
    cause = read(cause_report)
    diagnostic = read(diagnostic_report)
    if (sha(diagnostic_report) != cause['diagnostic_sha256']
            or diagnostic['freedom_algorithm_sha256'] != code_hashes()['support_position_freedom.py']
            or diagnostic['extent_sha256'] != sha(directory/'sampling_extent.json')):
        raise ValueError('Stale position diagnostic or freedom predicate')
    archive = directory/'sampling_continuous_admission.json'
    if not archive.exists():
        value = (directory/'sampling_admission.json').read_bytes()
        if hashlib.sha256(value).hexdigest() != cause['admission_sha256']:
            raise ValueError('Cause trace belongs to another continuous admission')
        archive.write_bytes(value)
    if sha(archive) != cause['admission_sha256'] or cause['index_sha256'] != sha(directory/'semantic_index.json'):
        raise ValueError('Stale cause/continuous admission binding')
    if cause['algorithm_sha256'] != code_hashes()['support_component_audit.py']:
        raise ValueError('Changed independent component audit algorithm')
    previous = read(archive)
    for file, key in [('sampling_geometry.json', 'sampling_geometry_sha256'),
                      ('sampling_exposure.json', 'sampling_exposure_sha256'),
                      ('sampling_clearance.json', 'sampling_clearance_sha256'),
                      ('sampling_extent.json', 'sampling_extent_sha256')]:
        if sha(directory/file) != previous[key]:
            raise ValueError('Changed continuous input since cause trace: '+file)
    # Preserve producer bytes: the cause report binds the exact diagnostic
    # digest, not a reserialized copy of the same JSON object.
    (directory/'sampling_component_causes.json').write_bytes(Path(cause_report).read_bytes())
    (directory/'sampling_position_diagnostic.json').write_bytes(Path(diagnostic_report).read_bytes())
    shapes = native_shape_rows(directory,index,cause,previous)
    old_rows = {r['id']: r for r in read(directory/'sampling_extent.json')['regions']}
    decisions = {r['id']: r for r in previous['regions']}
    traces = {(r['id'], r['component']): r for r in cause['rows']}
    if len(traces) != len(cause['rows']):
        raise ValueError('Duplicate component cause trace')
    grid, scene = index['grid'], index['scene']
    width = float(read(directory/'support_grids'/(scene+'.json'))['support_width_m'])
    with np.load(directory/'support_grids'/(scene+'.npz'), allow_pickle=False) as data:
        heights = data['heights']
    rows = []
    for entry in index['semantics']:
        old = old_rows[entry['id']]
        if sha(directory/old['region_file']) != old['region_sha256']:
            raise ValueError('Changed extent mask before position admission')
        mask, fixed = unpack(directory/old['region_file'])
        labels, _ = label(mask, structure=np.ones((3, 3)))
        accepted = np.zeros_like(mask)
        components = []
        for number, slices in enumerate(find_objects(labels), 1):
            part = labels[slices] == number
            actual = configuration_freedom(part, fixed[slices] & part, grid['step_m'], width)
            trace = traces.get((entry['id'], number))
            if trace is not None and trace['component_centers'] != int(part.sum()):
                raise ValueError('Cause component differs from actual mask')
            if decisions[entry['id']]['status'] != 'admitted':
                decision = dict(keep=False, reason='already_withheld_by_continuous_admission', investigation=False)
            else:
                decision = component_decision(entry['relation'], actual, trace, shapes.get((entry['id'],number)))
            if decision['keep']:
                accepted[slices] |= part
            components.append(dict(component=number, centers=int(part.sum()), actual=actual, **decision))
        final_fixed = fixed & accepted
        inherited = np.array_equal(mask, accepted)
        row = dict(id=entry['id'], input_region_file=old['region_file'],
                   input_region_sha256=old['region_sha256'], input_centers=int(mask.sum()),
                   qualified_centers=int(accepted.sum()), fixed_center_centers=int(final_fixed.sum()),
                   full_jitter_centers=int((accepted & ~final_fixed).sum()),
                   inherits_verified_mask=inherited, components=components,
                   investigations=sum(c['investigation'] for c in components))
        if inherited:
            row.update(region_file=old['region_file'], region_sha256=old['region_sha256'])
        else:
            relative = 'sampling_position_regions_v2/'+entry['id']+'.npz'
            target = directory/relative
            target.parent.mkdir(exist_ok=True)
            temporary = target.with_suffix('.tmp.npz')
            a, b, _, _ = entry['bbox_grid_yx']
            np.savez_compressed(temporary, mask_bits=np.packbits(accepted, bitorder='little'),
                                fixed_center_bits=np.packbits(final_fixed, bitorder='little'),
                                shape=np.asarray(mask.shape), offset_yx=np.asarray([a, b]))
            temporary.replace(target)
            row.update(region_file=relative, region_sha256=sha(target))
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
                  index_sha256=sha(directory/'semantic_index.json'),
                  continuous_admission_sha256=sha(archive),
                  component_causes_sha256=sha(directory/'sampling_component_causes.json'),
                  diagnostic_sha256=sha(directory/'sampling_position_diagnostic.json'),
                  native_shapes_sha256=sha(directory/'sampling_native_source_shapes.json'),
                  extent_sha256=sha(directory/'sampling_extent.json'),
                  algorithm_dependencies=code_hashes(), regions=rows,
                  investigations=sum(r['investigations'] for r in rows))
    write_json(directory/'sampling_position_admission.json', result)
    return result


def position_rows(directory, index, base):
    """Validate complete bindings and all reject-only component decisions."""
    directory = Path(directory)
    path = directory/'sampling_position_admission.json'
    if not path.is_file():
        return {}
    proof = read(path)
    if (proof['version'] != VERSION or proof['scene'] != index['scene']
            or proof['index_sha256'] != sha(directory/'semantic_index.json')
            or proof['extent_sha256'] != sha(directory/'sampling_extent.json')
            or proof['continuous_admission_sha256'] != sha(directory/'sampling_continuous_admission.json')
            or proof['component_causes_sha256'] != sha(directory/'sampling_component_causes.json')
            or proof['diagnostic_sha256'] != sha(directory/'sampling_position_diagnostic.json')
            or proof['native_shapes_sha256'] != sha(directory/'sampling_native_source_shapes.json')
            or proof['algorithm_dependencies'] != code_hashes()):
        raise ValueError('Stale source-explained position admission')
    previous = read(directory/'sampling_continuous_admission.json')
    cause = read(directory/'sampling_component_causes.json')
    diagnostic = read(directory/'sampling_position_diagnostic.json')
    if (cause['admission_sha256'] != proof['continuous_admission_sha256']
            or cause['index_sha256'] != proof['index_sha256']
            or cause['algorithm_sha256'] != code_hashes()['support_component_audit.py']
            or cause['diagnostic_sha256'] != proof['diagnostic_sha256']):
        raise ValueError('Changed independent position cause context')
    if (diagnostic['freedom_algorithm_sha256'] != code_hashes()['support_position_freedom.py']
            or diagnostic['extent_sha256'] != proof['extent_sha256']
            or diagnostic['admission_sha256'] != proof['continuous_admission_sha256']):
        raise ValueError('Changed position diagnostic context')
    shapes = native_shape_rows(directory,index,cause,previous)
    for file, key in [('sampling_geometry.json', 'sampling_geometry_sha256'),
                      ('sampling_exposure.json', 'sampling_exposure_sha256'),
                      ('sampling_clearance.json', 'sampling_clearance_sha256'),
                      ('sampling_extent.json', 'sampling_extent_sha256')]:
        if sha(directory/file) != previous[key]:
            raise ValueError('Changed continuous physics since position cause tracing')
    rows = {r['id']: r for r in proof['regions']}
    entries = {e['id']: e for e in index['semantics']}
    if len(rows) != len(proof['regions']) or set(rows) != set(base) or set(rows) != set(entries):
        raise ValueError('Incomplete position component admission')
    traces = {(r['id'], r['component']): r for r in cause['rows']}
    if len(traces) != len(cause['rows']):
        raise ValueError('Duplicate position cause component')
    previous_decisions = {r['id']: r for r in previous['regions']}
    for key, row in rows.items():
        old = base[key]
        if (row['input_region_file'] != old['region_file']
                or row['input_region_sha256'] != old['region_sha256']
                or row['input_centers'] != old['qualified_centers']
                or not 0 <= row['qualified_centers'] <= row['input_centers']
                or row['fixed_center_centers']+row['full_jitter_centers'] != row['qualified_centers']):
            raise ValueError('Position input/subset mismatch: '+key)
        components = row['components']
        if (len({c['component'] for c in components}) != len(components)
                or [c['component'] for c in components] != list(range(1, len(components)+1))
                or sum(c['centers'] for c in components) != row['input_centers']
                or sum(c['centers'] for c in components if c['keep']) != row['qualified_centers']
                or row['investigations'] != sum(c['investigation'] for c in components)):
            raise ValueError('Invalid position component totals: '+key)
        for component in components:
            trace = traces.get((key, component['component']))
            if trace is not None and trace['component_centers'] != component['centers']:
                raise ValueError('Position cause/mask component mismatch')
            expected = (component_decision(entries[key]['relation'], component['actual'], trace,
                                            shapes.get((key,component['component'])))
                        if previous_decisions[key]['status'] == 'admitted' else
                        dict(keep=False, reason='already_withheld_by_continuous_admission', investigation=False))
            if any(component[name] != value for name, value in expected.items()):
                raise ValueError('Invalid source-explained component decision: '+key)
        relative = Path(row['region_file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid position subset path')
        if row['inherits_verified_mask']:
            if any(row[name] != old[name] for name in
                   ('region_file', 'region_sha256', 'qualified_centers', 'fixed_center_centers')):
                raise ValueError('Changed inherited position subset')
        elif relative.parts[0] != 'sampling_position_regions_v2':
            raise ValueError('Invalid position subset directory')
        elif row['qualified_centers']:
            from .support_sampling_admission import OVERRIDE_KEYS
            if (set(row['entry_overrides']) != OVERRIDE_KEYS
                    or row['entry_overrides']['region_file'] != row['region_file']
                    or row['entry_overrides']['qualified_centers'] != row['qualified_centers']):
                raise ValueError('Invalid position subset overrides')
    if proof['investigations'] != sum(r['investigations'] for r in rows.values()):
        raise ValueError('Invalid position investigation totals')
    return rows
