"""Certify intrinsically narrow source surfaces independently of exposure cuts."""

import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import shape
from scipy.ndimage import label

VERSION = 'native_source_strip_geometry_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_bindings():
    from . import support_sampling_geometry as geometry
    from gr00t.rl.simulator.isaacsim.collision_mesh import support_reader_fingerprint
    # The native-boundary change adds only a metadata dependency to this
    # module. Bind every actual geometric predicate, not its hash-list writer.
    tree = ast.parse(Path(geometry.__file__).read_text())
    nodes = [n for n in tree.body if getattr(n, 'name', None) in
             ('SceneSamplingCheck', 'square_coverage', 'close_floor_seams')]
    return dict(geometry_predicate_ast_sha256=hashlib.sha256(
        ''.join(ast.dump(n, include_attributes=False) for n in nodes).encode()).hexdigest(),
        geometry_reader_sha256=support_reader_fingerprint(),
        numerical_tolerance_m=geometry.NUMERICAL_TOLERANCE_M,
        algorithms={name: sha(Path(__file__).with_name(name)) for name in
                    ('support_native_shape.py', 'support_position_freedom.py',
                     'semantic_obstacle_geometry.py', 'window_sill_geometry.py')})


def source_strip_certificate(backing, component_xy, fixed, step, reference_width, *, topology_padding_m=0.):
    """Necessary strip geometry plus attained longitudinal position freedom.

    The physical source itself must fit a narrow strip. A wide source whose
    exposed remainder is a thin line cannot pass. Project the existing world
    square onto the strip normal, including the conservative two-cell bound on
    whole-cell certification loss; no point-count or area threshold is used.
    """
    hull = backing.convex_hull
    if hull.geom_type != 'Polygon' or hull.is_empty:
        return dict(confirmed=False, investigation=True, reason='no_polygonal_native_source')
    vertices = np.asarray(hull.exterior.coords)[:-1]
    edges = np.roll(vertices,-1,axis=0)-vertices
    lengths = np.linalg.norm(edges,axis=1)
    directions = edges[lengths>0]/lengths[lengths>0,None]
    normals = np.column_stack((-directions[:,1],directions[:,0]))
    widths = np.ptp(vertices@normals.T,axis=0)
    selected = int(widths.argmin())
    normal, tangent = normals[selected], directions[selected]
    width = max(0.,float(widths[selected])-2*topology_padding_m)
    projected_reference = float(reference_width*np.abs(normal).sum())
    if width+2*topology_padding_m < projected_reference:
        return dict(confirmed=False, investigation=True,
                    reason='native_strip_cannot_contain_the_verified_reference',
                    physical_strip_width_m=width, reference_projection_m=projected_reference)
    whole_cell_loss = float(2*step*np.abs(normal).sum())
    native_center_span_bound = max(0.,width-projected_reference)
    # Translation before projection prevents large scene coordinates from
    # creating artificial travel or losing a real displacement at equality.
    positions = np.asarray(component_xy,float)
    positions = positions-positions[0]
    moving = ~np.asarray(fixed,bool)
    margin = np.where(moving,step/2*np.abs(tangent).sum(),0.)
    projected = positions@tangent
    lower, upper = projected-margin, projected+margin
    low, high = int(lower.argmin()), int(upper.argmax())
    travel = float(upper[high]-lower[low])
    required = max(width, reference_width)
    longitudinal = travel > required if moving[low] or moving[high] else travel >= required
    narrow = native_center_span_bound <= reference_width+whole_cell_loss
    return dict(confirmed=True, investigation=False,
                intrinsically_narrow=bool(narrow and longitudinal),
                physical_strip_width_m=width, strip_normal_xy=normal.tolist(),
                topology_padding_m=topology_padding_m,
                reference_projection_m=projected_reference,
                reference_center_normal_span_upper_bound_m=native_center_span_bound,
                whole_cell_certification_loss_bound_m=whole_cell_loss,
                attained_longitudinal_span_with_jitter_m=travel,
                required_longitudinal_span_m=required,
                has_longitudinal_freedom=bool(longitudinal),
                reason='native_narrow_source_with_longitudinal_freedom' if narrow and longitudinal else
                       'source_itself_is_broad' if not narrow else 'remaining_native_strip_has_insufficient_longitudinal_freedom',
                scope='source geometry strip and actual certified travel; hull interior is never certified')


def prepare_native_shape_report(directory, source, cause_report):
    from .support_sampling_geometry import SceneSamplingCheck, NUMERICAL_TOLERANCE_M
    from .support_position_freedom import native_window_sill_domain
    from .window_sill_geometry import room_side
    from .support_semantics_publication import write_json
    directory = Path(directory)
    read = lambda p: json.loads(Path(p).read_text())
    causes = read(cause_report)
    index = read(directory/'semantic_index.json')
    if causes['index_sha256'] != sha(directory/'semantic_index.json'):
        raise ValueError('Native-shape cause/index mismatch')
    bindings = runtime_bindings()
    entries = {e['id']:e for e in index['semantics']}
    extent = {r['id']:r for r in read(directory/'sampling_extent.json')['regions']}
    check, masks, rows = None, {}, []
    for cause in causes['rows']:
        if (cause['relation'] not in ('on','windowsill_on')
                or cause['native_reference_domain']['has_two_directional_reference_freedom']):
            continue
        if check is None:
            check = SceneSamplingCheck(directory, source)
        entry = entries[cause['id']]
        if entry['id'] not in masks:
            proof = extent[entry['id']]
            if sha(directory/proof['region_file']) != proof['region_sha256']:
                raise ValueError('Changed native-shape component mask')
            with np.load(directory/proof['region_file']) as data:
                dimensions = tuple(data['shape']);size = int(np.prod(dimensions))
                mask = np.unpackbits(data['mask_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
                fixed = np.unpackbits(data['fixed_center_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
            masks[entry['id']] = (label(mask,structure=np.ones((3,3)))[0],fixed)
        labels,fixed = masks[entry['id']]
        yy,xx = np.nonzero(labels == cause['component'])
        if len(yy) != cause['component_centers']:
            raise ValueError('Native-shape component differs from cause trace')
        is_fixed = fixed[yy,xx]
        a,b,_,_ = entry['bbox_grid_yx'];yy,xx = yy+a,xx+b
        z = check.heights[yy,xx]
        xy = np.column_stack((check.grid['x0']+xx*check.step,check.grid['y0']+yy*check.step))
        allowed = {entry['anchor_id']}
        if entry['relation'] == 'windowsill_on':
            allowed.update(k for k,e in check.entities.items() if e['raw_class'] in ('wall','windowsill','window_sill'))
        backing = check.backing(allowed,float(z.min()-check.flatness),float(z.max()+check.flatness))
        if entry['relation'] == 'windowsill_on':
            rule = entry['rule'];room = shape(check.rooms[entry['room_id']]['geometry'])
            sign = room_side(rule['window_body'],room,rule['room_link_max_m']+rule['window_body'].get('room_connection_extra_m',0.))
            if sign != rule['room_interior_side'] or sign not in (-1,1):
                raise ValueError('Inconsistent native-window room side')
            backing = native_window_sill_domain(backing,rule['window_body'],sign,rule['room_link_max_m'])
        # Match the existing continuous check's numerical seam tolerance.
        backing = backing.buffer(NUMERICAL_TOLERANCE_M)
        points = shapely.points(xy)
        parts = [p for p in shapely.get_parts(backing) if shapely.intersects(p,points).any()]
        if len(parts) != 1 or not shapely.intersects(parts[0],points).all():
            certificate = dict(confirmed=False,investigation=True,
                               reason='native_source_is_not_one_unambiguous_connected_surface',matching_parts=len(parts))
        else:
            certificate = source_strip_certificate(parts[0],xy,is_fixed,check.step,check.width,
                                                   topology_padding_m=NUMERICAL_TOLERANCE_M)
            certificate.update(source_bounds_xy_m=list(parts[0].bounds), source_area_m2=parts[0].area,
                               source_height_band_m=[float(z.min()-check.flatness),float(z.max()+check.flatness)])
        rows.append(dict(id=entry['id'],component=cause['component'],component_centers=len(yy),certificate=certificate))
    if runtime_bindings() != bindings:
        raise ValueError('Native source-shape predicates changed during proof')
    result = dict(version=VERSION,scene=index['scene'],source_sha256=sha(source),
                  index_sha256=sha(directory/'semantic_index.json'),
                  extent_sha256=sha(directory/'sampling_extent.json'),
                  cause_report_sha256=sha(cause_report), runtime_bindings=bindings,
                  rows=rows,investigations=sum(r['certificate']['investigation'] for r in rows),not_published=True)
    write_json(directory/'sampling_native_source_shapes.json',result)
    return result
