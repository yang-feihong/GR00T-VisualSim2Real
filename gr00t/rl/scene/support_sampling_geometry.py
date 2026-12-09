"""Offline sampling checks beyond reproducing a diagnostic center mask.

Check continuous source triangles under the reference square, including the
sampler's half-cell XY jitter. Inspect all cells, not just small regions. Keep
valid components regardless of their area or point count. Task-specific object
footprint, reachability and robot admission remain task checks.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import shapely
from shapely.geometry import shape, mapping


VERSION = 'continuous_support_sampling_v1'
NUMERICAL_TOLERANCE_M = 2e-6


def input_files(scene):
    return ('semantic_index.json', 'rooms.json', 'entities_geometry.json',
            'doors.json', 'obstacle_geometry.json',
            f'support_grids/{scene}.json', f'support_grids/{scene}.npz')


def algorithm_hashes():
    folder = Path(__file__).parent
    paths = [folder/name for name in ('support_sampling_geometry.py', 'semantic_obstacle_geometry.py',
        'collision_grid.py', 'window_sill_geometry.py', 'base_support_semantics.py',
        'architectural_support_semantics.py','room_boundary_correspondence.py')]
    paths.append(folder.parent/'simulator/isaacsim/collision_mesh.py')
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def square_coverage(geometry, xy, half_width, *, tolerance=NUMERICAL_TOLERANCE_M):
    """Fast interior test, exact square coverage near edges and holes."""
    xy = np.asarray(xy)
    if not len(xy) or geometry.is_empty:
        return np.zeros(len(xy), bool)
    geometry = geometry.buffer(tolerance)
    shapely.prepare(geometry)
    points = shapely.points(xy)
    inside = shapely.intersects_xy(geometry, xy[:, 0], xy[:, 1])
    distance = shapely.distance(points, geometry.boundary)
    result = inside & (distance >= half_width * np.sqrt(2))
    near = np.flatnonzero(inside & ~result)
    for start in range(0, len(near), 8192):
        ix = near[start:start+8192]
        p = xy[ix]
        result[ix] = shapely.covers(geometry, shapely.box(
            p[:, 0]-half_width, p[:, 1]-half_width,
            p[:, 0]+half_width, p[:, 1]+half_width))
    return result


def close_floor_seams(geometry, step):
    """Treat coplanar floor seams below the maintained raster scale as seams.

    Closing preserves the outside envelope instead of expanding a platform.
    This is only used for floor groups; furniture and sills use raw triangles.
    Wider gaps remain gaps. Runtime still checks each actual object's support.
    """
    closed = geometry.buffer(step/2, join_style='mitre').buffer(-step/2, join_style='mitre')
    # Finite-precision buffer operations can lose entire disjoint components
    # in detailed authored floors. A seam repair must be extensive: it may
    # fill sub-cell seams, but must never remove any original support.
    return shapely.union_all([geometry, closed])


class SceneSamplingCheck:
    def __init__(self, directory, source):
        from pxr import Usd, UsdGeom
        self.directory, self.source = Path(directory), Path(source)
        self.index = self.read('semantic_index.json')
        self.grid = self.index['grid']
        self.step = self.grid['step_m']
        self.support = self.read('support_grids/' + self.index['scene'] + '.json')
        self.width = float(self.support.get('support_width_m', .05))
        self.flatness = float(self.support.get('flatness_m', .006))
        with np.load(self.directory/'support_grids'/(self.index['scene']+'.npz')) as grid:
            self.heights = grid['heights']
        self.entities = {e['id']: e for e in self.read('entities_geometry.json')['entities']}
        self.rooms = {r['id']: r for r in self.read('rooms.json')['rooms']}
        self.obstacles = {k: shape(v) for k, v in self.read('obstacle_geometry.json')['footprints'].items()}
        self.obstacle_keys = list(self.obstacles)
        self.tree = shapely.STRtree(list(self.obstacles.values()))
        self.doors = {d['source_asset']: d for d in self.read('doors.json')['doors']}
        self.stage = Usd.Stage.Open(str(self.source))
        self.xcache = UsdGeom.XformCache()
        self.triangles = {}
        self.projections = {}
        self.closed_projections = {}
        self.source_sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        for info in (self.support, self.read('entities_geometry.json'), self.read('publication.json')):
            if info['source_sha256'] != self.source_sha:
                raise ValueError('Stale source for sampling geometry')

    def read(self, name):
        return json.loads((self.directory/name).read_text())

    def upward_triangles(self, key):
        from pxr import Usd, UsdGeom, UsdPhysics
        from .collision_grid import oriented_mesh_triangles
        if key not in self.triangles:
            parts, seen = [], set()
            for path in self.entities[key]['source_primitives']:
                root = self.stage.GetPrimAtPath(path)
                if not root:
                    raise ValueError('Missing source primitive: ' + path)
                for prim in Usd.PrimRange(root):
                    name = str(prim.GetPath())
                    if name in seen or not prim.IsA(UsdGeom.Mesh):
                        continue
                    seen.add(name)
                    if not (prim.HasAPI(UsdPhysics.CollisionAPI)
                            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                        continue
                    triangles = oriented_mesh_triangles(prim, self.xcache)
                    n = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
                    keep = n[:, 2] > .97*np.linalg.norm(n, axis=1)
                    parts.append(triangles[keep])
            self.triangles[key] = np.concatenate(parts) if parts else np.empty((0, 3, 3))
        return self.triangles[key]

    def backing(self, allowed, lower, upper):
        from .semantic_obstacle_geometry import project_height_band
        key = (tuple(sorted(allowed)), float(lower), float(upper))
        if key not in self.projections:
            pieces = []
            for asset in key[0]:
                entity = self.entities[asset]
                if entity['max_xyz'][2] < lower or entity['min_xyz'][2] > upper:
                    continue
                t = self.upward_triangles(asset)
                if len(t):
                    pieces.append(project_height_band(t, lower, upper))
            self.projections[key] = shapely.union_all(pieces)
        return self.projections[key]

    def source_coverage(self, entry, xy, z, *, jitter=True):
        # Floor backing depends on the physical cell, not on how many semantic
        # labels include it. Cache only exact grid centers with matching Z;
        # room/range predicates are still evaluated independently per region.
        if entry['relation'] in ('on', 'windowsill_on'):
            return self._source_coverage(entry, xy, z, jitter=jitter)
        xy, z = np.asarray(xy), np.asarray(z)
        cells = np.rint((xy-np.array([self.grid['x0'], self.grid['y0']]))/self.step).astype(int)
        x, y = cells[:, 0], cells[:, 1]
        if (np.any(x < 0) or np.any(y < 0) or np.any(x >= self.heights.shape[1])
                or np.any(y >= self.heights.shape[0])
                or not np.allclose(xy, np.column_stack((self.grid['x0']+x*self.step,
                    self.grid['y0']+y*self.step)), rtol=0., atol=1e-9)
                or not np.array_equal(z, self.heights[y, x])):
            return self._source_coverage(entry, xy, z, jitter=jitter)
        if not hasattr(self, '_floor_backing_cache'):
            self._floor_backing_cache = {}
        if jitter not in self._floor_backing_cache:
            self._floor_backing_cache[jitter] = np.full(self.heights.shape, -1, np.int8)
        cache = self._floor_backing_cache[jitter]
        missing = cache[y, x] < 0
        allowed = sorted(k for k, e in self.entities.items() if e['raw_class']=='floor')
        if missing.any():
            verified, allowed = self._source_coverage(entry, xy[missing], z[missing], jitter=jitter)
            cache[y[missing], x[missing]] = verified
        return cache[y, x].astype(bool), allowed

    def _source_coverage(self, entry, xy, z, *, jitter=True):
        relation = entry['relation']
        if relation == 'on':
            allowed = {entry['anchor_id']}
        elif relation == 'windowsill_on':
            allowed = {k for k, e in self.entities.items()
                       if e['raw_class'] in ('wall', 'windowsill', 'window_sill')}
            allowed.add(entry['anchor_id'])
        else:
            allowed = {k for k, e in self.entities.items() if e['raw_class'] == 'floor'}
        result = np.zeros(len(xy), bool)
        # A band shared by close heights must satisfy the tolerance for every
        # member. Failed groups are refined to individual heights, so binning
        # is only a speed optimization, never a reason to discard a cell.
        bins = np.floor(z/(self.flatness/8)).astype(np.int64)
        half = (self.width+(self.step if jitter else 0.))/2
        def accepted(geometry, points):
            if relation not in ('on', 'windowsill_on'):
                key = id(geometry)
                if key not in self.closed_projections:
                    self.closed_projections[key] = close_floor_seams(geometry, self.step)
                geometry = self.closed_projections[key]
            return square_coverage(geometry, points, half)
        for value in np.unique(bins):
            ix = np.flatnonzero(bins == value)
            lower, upper = z[ix].max()-self.flatness, z[ix].min()+self.flatness
            geometry = self.backing(allowed, lower, upper)
            result[ix] = accepted(geometry, xy[ix])
            failed = ix[~result[ix]]
            if len(failed) and np.ptp(z[ix]) > 1e-8:
                for height in np.unique(z[failed]):
                    part = failed[z[failed] == height]
                    geometry = self.backing(allowed, height-self.flatness, height+self.flatness)
                    result[part] = accepted(geometry, xy[part])
        return result, sorted(allowed)

    def semantic_coverage(self, entry, xy, z, *, jitter=True):
        """Whole-cell room/range check and nine jitter-position relation checks."""
        from .window_sill_geometry import interior_sill_points
        room_info = self.rooms.get(entry['room_id'])
        if not room_info or not room_info['type_confirmed']:
            return np.zeros(len(xy), bool), ['unconfirmed_room']
        room = shape(room_info['geometry'])
        target = shape(entry['anchor_geometry'])
        relation, rule = entry['relation'], entry['rule']
        anchor = self.entities.get(entry['anchor_id'])
        if relation in ('on', 'beside_floor'):
            if (anchor is None or anchor['authored_room_id'] != entry['room_id']
                    or anchor['raw_class'] != entry['anchor_class']):
                return np.zeros(len(xy), bool), ['furniture_identity_or_room_mismatch']
        if relation == 'windowsill_on' and (not anchor or anchor['raw_class'] != 'window'):
            return np.zeros(len(xy), bool), ['window_identity_mismatch']
        if relation in ('beside_wall_floor', 'corner_floor'):
            source_walls = rule.get('source_wall_ids', [])
            if not source_walls or any(k not in self.entities or self.entities[k]['raw_class'] != 'wall'
                                       for k in source_walls):
                return np.zeros(len(xy), bool), ['wall_source_unconfirmed']
        if relation == 'beside_door_floor' and entry['anchor_id'] not in self.doors:
            return np.zeros(len(xy), bool), ['door_source_unconfirmed']
        result = np.ones(len(xy), bool)
        if relation != 'windowsill_on':
            result &= square_coverage(room, xy, self.step/2 if jitter else 0., tolerance=0.)
        if relation == 'on':
            return result, []
        radius = rule.get('max_distance_m', .5)
        competitors = []
        if relation == 'beside_floor':
            from .base_support_semantics import REFERENCE_CLASSES
            competitors = [shape(e['footprint']) for k, e in self.entities.items()
                if k != entry['anchor_id'] and e['authored_room_id'] == entry['room_id']
                and e['raw_class'] in REFERENCE_CLASSES]
        elif relation == 'beside_door_floor':
            from .semantic_obstacle_geometry import door_assembly
            competitors = [door_assembly(d, list(self.entities.values()), self.obstacles)[0]
                for k, d in self.doors.items() if k != entry['anchor_id']]
        own = set(rule.get('own_assembly_assets', [entry['anchor_id']]))
        base = relation in ('beside_floor', 'beside_door_floor')
        near = target.buffer(radius+self.step)
        parts = []
        if relation != 'windowsill_on':
            for i in self.tree.query(near, predicate='intersects'):
                key = self.obstacle_keys[i]
                entity = self.entities[key]
                if base and key in own:
                    continue
                if not base and (entity['raw_class'] == 'floor'
                        or entity['min_xyz'][2] >= 1.05 or entity['max_xyz'][2] <= .12):
                    continue
                parts.append(self.obstacles[key].intersection(near))
        obstacle = shapely.union_all(parts)
        physical_parts = [self.obstacles[self.obstacle_keys[i]] for i in
            self.tree.query(target.buffer(radius+self.width+self.step), predicate='intersects')
            if self.entities[self.obstacle_keys[i]]['raw_class'] != 'floor'] if relation != 'windowsill_on' else []
        physical_obstacle = shapely.union_all(physical_parts)
        shapely.prepare(physical_obstacle)
        if base:
            obstacle = obstacle.difference(target.buffer(1e-7))
        shapely.prepare(obstacle)
        visible = room.buffer(.001)
        shapely.prepare(visible)
        offsets = (-.5, 0., .5) if jitter else (0.,)
        for dx in offsets:
            for dy in offsets:
                ix = np.flatnonzero(result)
                if not len(ix):
                    break
                p = xy[ix] + self.step*np.array([dx, dy])
                if relation == 'windowsill_on':
                    valid, side = interior_sill_points(rule['window_body'], room,
                        p[:, 0], p[:, 1], z[ix], support_width=self.width,
                        room_reach=rule['room_link_max_m'], height_tolerance=rule['height_tolerance_m'])
                    valid &= side == rule['room_interior_side']
                else:
                    points = shapely.points(p)
                    distance = shapely.distance(points, target)
                    valid = (distance > 1e-8) & (distance <= radius)
                    if relation == 'beside_wall_floor':
                        from .architectural_support_semantics import alongside_segment
                        valid &= alongside_segment(p, target)
                    if relation == 'corner_floor':
                        for line in rule['incident_wall_geometries']:
                            valid &= shapely.distance(points, shape(line)) <= radius
                    if relation == 'beside_door_floor':
                        door = self.doors[entry['anchor_id']]
                        side = (p-np.asarray(door['center'])) @ np.asarray(door['normal'])
                        valid &= np.logical_or.reduce([side*v > 0 for v in rule['door_sides']])
                    nearest = distance.copy()
                    for competitor in competitors:
                        nearest = np.minimum(nearest, shapely.distance(points, competitor))
                    valid &= distance <= rule.get('competition_ratio', 1.15)*nearest+1e-9
                    lines = shapely.shortest_line(points, target)
                    valid &= shapely.covers(visible, lines)
                    if relation in ('corner_floor', 'beside_wall_floor'):
                        valid &= ~shapely.intersects(obstacle, points)
                    else:
                        valid &= ~shapely.intersects(obstacle, lines)
                    from .architectural_support_semantics import reference_footprint_free
                    valid &= reference_footprint_free(physical_obstacle, p, self.width)
                result[ix] &= valid
        return result, []

    def check(self, entry, mask):
        started = time.monotonic()
        y, x = np.nonzero(mask)
        a, b, _, _ = entry['bbox_grid_yx']
        z = self.heights[y+a, x+b]
        xy = np.column_stack((self.grid['x0']+(x+b)*self.step,
                              self.grid['y0']+(y+a)*self.step))
        semantic, concerns = self.semantic_coverage(entry, xy, z)
        source = np.zeros(len(xy), bool)
        allowed = []
        if semantic.any():
            source[semantic], allowed = self.source_coverage(entry, xy[semantic], z[semantic])
        valid = semantic & source
        full_jitter = valid.copy()
        fixed_center = np.zeros(len(xy), bool)
        # Preserve verified positions at narrow boundaries without proposing
        # random offsets for which no backing/domain evidence was established.
        pending = np.flatnonzero(~valid)
        if len(pending):
            exact_semantic, exact_concerns = self.semantic_coverage(entry, xy[pending], z[pending], jitter=False)
            eligible = pending[exact_semantic]
            if len(eligible):
                exact_source, allowed = self.source_coverage(entry, xy[eligible], z[eligible], jitter=False)
                fixed_center[eligible[exact_source]] = True
            concerns = sorted(set(concerns + exact_concerns))
        valid |= fixed_center
        output = np.zeros_like(mask)
        output[y[valid], x[valid]] = True
        evidence = dict(version=VERSION, scene=self.index['scene'], id=entry['id'],
            source_sha256=self.source_sha, input_centers=len(xy),
            after_semantic_jitter_check=int(semantic.sum()),
            full_jitter_centers=int(full_jitter.sum()),
            fixed_center_centers=int(fixed_center.sum()),
            after_continuous_source_check=int(valid.sum()),
            support_width_m=self.width, jitter_half_width_m=self.step/2,
            flatness_m=self.flatness, numerical_tolerance_m=NUMERICAL_TOLERANCE_M,
            reference_envelope='world-axis square, support width plus one complete sampling cell',
            relation_jitter_offsets_per_axis=[-.5, 0., .5],
            concerns=concerns, allowed_source_assets=allowed,
            floor_seam_closing_radius_m=self.step/2 if entry['relation'] not in ('on', 'windowsill_on') else 0.,
            elapsed_s=time.monotonic()-started,
            scope='continuous reference-square backing and room/range/jitter relation checks; actual object footprint and task feasibility remain runtime checks')
        fixed_mask = np.zeros_like(mask)
        fixed_mask[y[fixed_center], x[fixed_center]] = True
        return output, fixed_mask, evidence


def prepare_sampling_geometry(directory, source, *, progress=None):
    """Write verified sampling subsets while retaining all diagnostic inputs."""
    from .support_semantics_publication import read_mask, write_json
    from .collision_semantics_refresh import _mask_polygon
    directory = Path(directory)
    check = SceneSamplingCheck(directory, source)
    folder = directory/'sampling_regions'
    folder.mkdir(exist_ok=True)
    rows = []
    for entry in check.index['semantics']:
        mask, fixed_mask, evidence = check.check(entry, read_mask(directory, entry))
        a, b, _, _ = entry['bbox_grid_yx']
        relative = 'sampling_regions/' + entry['id'] + '.npz'
        path = directory/relative
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, mask_bits=np.packbits(mask, bitorder='little'),
            fixed_center_bits=np.packbits(fixed_mask, bitorder='little'),
            shape=np.asarray(mask.shape), offset_yx=np.asarray([a, b]))
        temporary.replace(path)
        evidence.update(region_file=relative, region_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            input_region_sha256=hashlib.sha256((directory/entry['region_file']).read_bytes()).hexdigest())
        if mask.any():
            geometry = _mask_polygon(mask, check.grid['x0']+b*check.step,
                check.grid['y0']+a*check.step, check.step)
            y, x = np.nonzero(mask)
            evidence['entry_overrides'] = dict(region_file=relative,
                qualified_centers=int(mask.sum()), center_cell_area_m2=float(mask.sum()*check.step**2),
                sampling_has_fixed_centers=bool(fixed_mask.any()),
                height_min_m=float(check.heights[y+a, x+b].min()),
                height_max_m=float(check.heights[y+a, x+b].max()),
                geometry=mapping(geometry),
                geometry_hash=hashlib.sha256(shapely.to_wkb(geometry)).hexdigest())
        rows.append(evidence)
        if progress is not None:
            progress(evidence, len(rows), len(check.index['semantics']))
    report = dict(version=VERSION, scene=check.index['scene'], source_sha256=check.source_sha,
        algorithm_dependencies=algorithm_hashes(),
        inputs_sha256={name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                       for name in input_files(check.index['scene'])},
        algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), regions=rows)
    write_json(directory/'sampling_geometry.json', report)
    return report
