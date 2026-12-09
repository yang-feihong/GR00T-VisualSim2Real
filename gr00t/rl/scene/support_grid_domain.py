"""Cover physical support surfaces without clipping them to floor/map bounds."""

import math
from pathlib import Path
import numpy as np


def support_grid_domain(grid, lower_xy, upper_xy, *, probe_shape=(9, 9),
                        maximum_cells=16_000_000):
    """Expand an existing lattice to cover source surfaces and the probe halo.

    Preserve the old cells' lattice indices through an explicit offset. Bounds
    describe actual upward collision surfaces, not room polygons or a rendered
    page. A size limit reports failure; it must never silently crop a support.
    """
    step = float(grid['step_m'])
    origin = np.array([grid['x0'], grid['y0']], dtype=float)
    lower, upper = np.asarray(lower_xy, float), np.asarray(upper_xy, float)
    shape = np.asarray(grid['shape'], dtype=int)
    probe = np.asarray(probe_shape, dtype=int)
    if (step <= 0 or shape.shape != (2,) or np.any(shape <= 0)
            or probe.shape != (2,) or np.any(probe <= 0) or np.any(probe % 2 != 1)
            or lower.shape != (2,) or upper.shape != (2,)
            or not np.isfinite(np.r_[origin, lower, upper]).all()
            or np.any(upper < lower)):
        raise ValueError('Invalid physical support grid domain')
    # XY bounds, YX array shape and probe shape.
    halo = (probe[::-1]-1)//2
    first = np.minimum(0, np.floor((lower-origin)/step).astype(np.int64)-halo)
    last = np.maximum(shape[::-1]-1,
                      np.ceil((upper-origin)/step).astype(np.int64)+halo)
    expanded_shape = (last-first+1)[::-1]
    cells = math.prod(int(v) for v in expanded_shape)
    if cells > maximum_cells:
        raise ValueError(f'Complete physical support grid requires {cells} cells; '
                         'tile the domain instead of clipping it to floor bounds')
    result = dict(grid)
    new_origin = origin+first*step
    result.update(x0=float(new_origin[0]), y0=float(new_origin[1]),
                  shape=expanded_shape.tolist())
    return result, dict(old_grid_offset_yx=(-first[::-1]).tolist(),
                        probe_halo_yx=((probe-1)//2).tolist(),
                        source_lower_xy_m=lower.tolist(), source_upper_xy_m=upper.tolist(),
                        complete_source_domain=True, cells=cells)


def structured_query_bounds(rooms, entities, window_room_link_max_m):
    """An envelope containing every possible center of the six room semantics.

    Ground/furniture centers must be inside a confirmed room. Window candidates
    additionally use the generator's finite window-footprint crop. This bounds
    allocation only: it never adds a support or removes a collision mesh.
    """
    import shapely
    from shapely.geometry import shape, box
    room_polys = [shape(r['geometry']) for r in rooms if r['type_confirmed']]
    if not room_polys or window_room_link_max_m <= 0:
        raise ValueError('Missing confirmed semantic query domain')
    pieces = list(room_polys)
    for entity in entities:
        if entity['raw_class'] != 'window':
            continue
        footprint = shape(entity['footprint'])
        if any(room.distance(footprint) <= window_room_link_max_m for room in room_polys):
            xmin, ymin, xmax, ymax = footprint.bounds
            reach = window_room_link_max_m
            pieces.append(box(xmin-reach, ymin-reach, xmax+reach, ymax+reach))
    bounds = shapely.union_all(pieces).bounds
    return np.asarray(bounds[:2]), np.asarray(bounds[2:])


def reprobe_support_field(directory, source, *, device='cpu', maximum_cells=16_000_000):
    """Recompute the complete physical field; return data without publishing.

    The caller must rebuild semantic masks, metadata and source-bound proofs.
    Existing qualified masks are never padded/interpolated into new support.
    """
    import hashlib
    import scipy.ndimage as ndi
    import warp as wp
    from .support_sampling_geometry import SceneSamplingCheck
    from .collision_semantics_refresh import _support_heights
    from gr00t.rl.simulator.isaacsim.collision_mesh import support_reader_fingerprint

    dependency_names = ('support_grid_domain.py', 'support_sampling_geometry.py',
                        'collision_semantics_refresh.py', 'collision_grid.py')
    dependencies = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in dependency_names}
    reader = support_reader_fingerprint()

    check = SceneSamplingCheck(directory, source)
    probe_shape = tuple(check.support.get('probe_shape', (9, 9)))
    if (probe_shape != (9, 9)
            or not np.isclose(8*check.step, check.width, rtol=0., atol=1e-12)):
        raise ValueError('Physical support probe and grid spacing do not match the maintained 9x9 rule')
    catalog = check.read('geometry/'+check.index['scene']+'.json')['mesh_catalog']
    identities = {}
    for row in catalog:
        identities.setdefault(row['asset'], len(identities))
    for obj in check.support['objects']:
        if identities.get(obj['asset']) != obj['owner_id']:
            raise ValueError('Support owner identity differs from source catalog')
    parts, owned, bounds = [], [], []
    for key, entity in check.entities.items():
        if entity['max_xyz'][2] < -.2 or entity['min_xyz'][2] > 1.35:
            continue
        triangles = check.upward_triangles(key)
        if not len(triangles):
            continue
        triangles = triangles[(triangles[:, :, 2].max(1) >= -.2)
                              & (triangles[:, :, 2].min(1) <= 1.35)]
        if not len(triangles):
            continue
        owner = identities.setdefault(key, len(identities))
        parts.append(triangles)
        owned.append(np.full(len(triangles), owner, np.int32))
        eligible = ((triangles[:, :, 2].max(1) >= -.02)
                    & (triangles[:, :, 2].min(1) <= 1.05))
        if eligible.any():
            bounds.append(triangles[eligible, :, :2].reshape(-1, 2))
    if not bounds:
        raise ValueError('Source has no upward collision surfaces in support height range')
    xy = np.concatenate(bounds)
    try:
        grid, evidence = support_grid_domain(check.grid, xy.min(0), xy.max(0),
                                             probe_shape=probe_shape,
                                             maximum_cells=maximum_cells)
        evidence['allocation_scope'] = 'all_upward_source_surfaces'
    except ValueError as error:
        if not str(error).startswith('Complete physical support grid requires'):
            raise
        # Detached source fragments can be hundreds of metres away without
        # any room/semantic association. Do not allocate their entire bounding
        # rectangle or fall back to the old floor-only rectangle. Cover the
        # complete structured query envelope, retaining all source colliders.
        from .architectural_support_semantics import ArchitecturalRules
        reach = ArchitecturalRules().window_room_link_max_m
        lower, upper = structured_query_bounds(check.rooms.values(), check.entities.values(), reach)
        grid, evidence = support_grid_domain(check.grid, lower, upper,
                                             probe_shape=probe_shape,
                                             maximum_cells=maximum_cells)
        evidence.update(allocation_scope='complete_confirmed_room_and_linked_window_query_envelope',
                        complete_source_domain=False, complete_semantic_query_domain=True,
                        full_source_allocation_diagnostic=str(error),
                        full_source_lower_xy_m=xy.min(0).tolist(),
                        full_source_upper_xy_m=xy.max(0).tolist(),
                        window_room_link_max_m=reach,
                        query_domain_inputs={name: hashlib.sha256((Path(directory)/name).read_bytes()).hexdigest()
                            for name in ('rooms.json', 'entities_geometry.json')})
        name = 'architectural_support_semantics.py'
        dependencies[name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    triangles = np.concatenate(parts).astype(np.float32)
    face_owners = np.concatenate(owned)
    mesh = wp.Mesh(points=wp.array(triangles.reshape(-1, 3), dtype=wp.vec3, device=device),
                   indices=wp.array(np.arange(triangles.size//3, dtype=np.int32),
                                    dtype=wp.int32, device=device))
    height, width = grid['shape']
    z_out = wp.empty(height*width, dtype=float, device=device)
    hit_out = wp.empty(height*width, dtype=int, device=device)
    wp.launch(_support_heights, dim=height*width,
              inputs=[mesh.id, width, grid['x0'], grid['y0'], grid['step_m'], z_out, hit_out],
              device=device)
    z = z_out.numpy().reshape(height, width)
    hit = hit_out.numpy().reshape(height, width)
    valid = hit >= 0
    minimum = ndi.minimum_filter(np.where(valid, z, -np.inf), size=9,
                                 mode='constant', cval=-np.inf)
    maximum = ndi.maximum_filter(np.where(valid, z, np.inf), size=9,
                                 mode='constant', cval=np.inf)
    valid &= ((z >= -.02) & (z <= 1.05)
              & (maximum-z < check.flatness) & (z-minimum < check.flatness))
    owners = np.full((height, width), -1, np.int32)
    owners[valid] = face_owners[hit[valid]]
    heights = np.where(valid, z, np.nan).astype(np.float32)
    evidence.update(source_sha256=check.source_sha, old_grid=check.grid,
                    owner_identities=identities,
                    support_width_m=check.width, probe_shape=list(probe_shape), flatness_m=check.flatness,
                    algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    algorithm_dependencies=dependencies, geometry_reader_sha256=reader,
                    not_published=True)
    if (reader != support_reader_fingerprint()
            or any(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest
                   for name, digest in dependencies.items())):
        raise ValueError('Support geometry code changed during reprobe')
    return grid, owners, heights, evidence
