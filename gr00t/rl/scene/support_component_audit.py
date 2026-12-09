"""Independent local cause tracing for suspicious support components.

No sampling masks are changed here. A missing independent legal center is a
counterexample to investigate, not permission to extend a published region.
"""

from pathlib import Path
import hashlib
import numpy as np
import scipy.ndimage as ndi
import shapely
import warp as wp
from shapely.geometry import shape, box


@wp.kernel
def _global_patch_heights(mesh: wp.uint64, width: int, first_x: int, first_y: int,
                          x0: float, y0: float, step: float,
                          height: wp.array(dtype=float), face: wp.array(dtype=int)):
    i = wp.tid()
    # Keep the SAME global integer arithmetic as the original field kernel.
    # Shifting the float origin to a patch origin can change edge ray hits.
    origin = wp.vec3(x0+float(first_x+i % width)*step,
                     y0+float(first_y+i // width)*step, 1.35)
    query = wp.mesh_query_ray(mesh, origin, wp.vec3(0., 0., -1.), 1.55)
    height[i] = -100.
    face[i] = -1
    if query.result and query.normal[2] > .97:
        height[i] = 1.35-query.t
        face[i] = query.face


class ComponentAudit:
    def __init__(self, directory, source):
        from .support_sampling_geometry import SceneSamplingCheck
        self.check = SceneSamplingCheck(directory, source)
        self.directory = Path(directory)
        with np.load(self.directory/'support_grids'/(self.check.index['scene']+'.npz')) as data:
            self.owners = data['owners'].copy()
        identities = {}
        for row in self.check.read('geometry/'+self.check.index['scene']+'.json')['mesh_catalog']:
            identities.setdefault(row['asset'], len(identities))
        parts, owners = [], []
        for key, entity in self.check.entities.items():
            if entity['max_xyz'][2] < -.2 or entity['min_xyz'][2] > 1.35:
                continue
            tri = self.check.upward_triangles(key)
            if not len(tri):
                continue
            tri = tri[(tri[:, :, 2].max(1) >= -.2) & (tri[:, :, 2].min(1) <= 1.35)]
            if len(tri):
                parts.append(tri)
                owners.append(np.full(len(tri), identities.setdefault(key, len(identities)), np.int32))
        tri = np.concatenate(parts).astype(np.float32)
        self.face_owners = np.concatenate(owners)
        self.identities = {v: k for k, v in identities.items()}
        self.mesh = wp.Mesh(points=wp.array(tri.reshape(-1, 3), dtype=wp.vec3, device='cpu'),
                            indices=wp.array(np.arange(tri.size//3, dtype=np.int32),
                                             dtype=wp.int32, device='cpu'))
        self.exposure, self.colliders = {}, {}

    def raw_patch(self, first_yx, last_yx):
        """Reconstruct all ray hits, including those rejected by flatness."""
        c = self.check
        first = np.maximum(0, np.asarray(first_yx)-4)
        last = np.minimum(self.owners.shape, np.asarray(last_yx)+4)
        height, width = last-first
        z_out = wp.empty(int(height*width), dtype=float, device='cpu')
        hit_out = wp.empty(int(height*width), dtype=int, device='cpu')
        wp.launch(_global_patch_heights, dim=int(height*width),
                  inputs=[self.mesh.id, int(width), int(first[1]), int(first[0]),
                          c.grid['x0'], c.grid['y0'], c.step, z_out, hit_out], device='cpu')
        z, hit = z_out.numpy().reshape(height, width), hit_out.numpy().reshape(height, width)
        ray = hit >= 0
        lower = ndi.minimum_filter(np.where(ray, z, -np.inf), size=9, mode='constant', cval=-np.inf)
        upper = ndi.maximum_filter(np.where(ray, z, np.inf), size=9, mode='constant', cval=np.inf)
        valid = ray & (z >= -.02) & (z <= 1.05) & (upper-z < c.flatness) & (z-lower < c.flatness)
        owner = np.full(hit.shape, -1, np.int32)
        owner[ray] = self.face_owners[hit[ray]]
        inner = tuple(slice(int(a-b), int(d-b)) for a, d, b in zip(first_yx, last_yx, first))
        valid_inner, z_inner, owner_inner = valid[inner], z[inner], owner[inner]
        original = tuple(slice(int(a), int(b)) for a, b in zip(first_yx, last_yx))
        if (not np.array_equal(valid_inner, self.owners[original] >= 0)
                or not np.array_equal(z_inner[valid_inner], c.heights[original][valid_inner])
                or not np.array_equal(owner_inner[valid_inner], self.owners[original][valid_inner])):
            raise ValueError('Independent local ray/flatness reconstruction differs from physical field')
        return dict(height=z_inner, ray_hit=ray[inner], owner=owner_inner, valid=valid_inner,
                    stencil_min=lower[inner], stencil_max=upper[inner])

    def clear(self, xyz):
        from .support_surface_exposure import collider_triangles
        from .support_reference_clearance import reference_geometry, reference_colliders_free
        if not len(xyz):
            return np.ones(0, bool), []
        c = self.check
        half = c.width/2
        envelope = box(xyz[:, 0].min()-half, xyz[:, 1].min()-half,
                       xyz[:, 0].max()+half, xyz[:, 1].max()+half)
        geometries, tested = [], []
        for key, entity in c.entities.items():
            if (entity['max_xyz'][2] < xyz[:, 2].min()+c.flatness+2e-6
                    or entity['min_xyz'][2] > xyz[:, 2].max()+c.flatness+6e-6
                    or not shape(entity['footprint']).intersects(envelope)):
                continue
            if key not in self.colliders:
                try:
                    triangles = collider_triangles(c.stage, c.xcache, entity)
                except ValueError as error:
                    if not str(error).startswith('No collision geometry for exposure source:'):
                        raise
                    triangles = []
                self.colliders[key] = reference_geometry(triangles) if len(triangles) else None
            if self.colliders[key] is not None:
                geometries.append(self.colliders[key])
                tested.append(key)
        return reference_colliders_free(geometries, xyz, half, c.flatness), tested

    def inspect(self, entry, component_yx, *, padding_cells=None):
        """Retest an existing-field neighbourhood independently of raw masks."""
        from .support_surface_exposure import SourceExposure, collider_triangles
        c = self.check
        cells = np.asarray(component_yx, int)
        padding = int(np.ceil(c.width/c.step)) if padding_cells is None else int(padding_cells)
        first = np.maximum(0, cells.min(0)-padding)
        last = np.minimum(self.owners.shape, cells.max(0)+padding+1)
        patch = self.raw_patch(first, last)
        yy, xx = np.indices(patch['valid'].shape)
        yy, xx = (yy+first[0]).ravel(), (xx+first[1]).ravel()
        physical = patch['valid'].ravel()
        xy = np.column_stack((c.grid['x0']+xx*c.step, c.grid['y0']+yy*c.step))
        z = c.heights[yy, xx]
        # Compare actual and pre-occupancy freedom on the SAME lattice. A
        # source only just wider than two reference widths can have a narrower
        # center domain after discretization; its native physical AABB alone
        # must not turn a genuine narrow sill into a rejected remnant.
        native_z = np.full(len(xx), float(np.median(c.heights[cells[:, 0], cells[:, 1]])))
        at_component = (cells[:, 0]-first[0])*patch['valid'].shape[1]+cells[:, 1]-first[1]
        native_z[at_component] = c.heights[cells[:, 0], cells[:, 1]]
        native_source = c._source_coverage(entry, xy, native_z, jitter=False)[0]
        native_jitter_source = c._source_coverage(entry, xy, native_z, jitter=True)[0]
        original_tree = c.tree
        try:
            c.tree = shapely.STRtree([])
            native_semantic = c.semantic_coverage(entry, xy, native_z, jitter=False)[0]
            native_jitter_semantic = c.semantic_coverage(entry, xy, native_z, jitter=True)[0]
        finally:
            c.tree = original_tree
        native_centers = native_source & native_semantic
        native_full = native_centers & native_jitter_source & native_jitter_semantic
        own = {entry['anchor_id']} if entry['relation'] == 'on' else {
            key for key, entity in c.entities.items() if entity['raw_class'] == 'floor'}
        if entry['relation'] == 'windowsill_on':
            own = {entry['anchor_id']} | {key for key, e in c.entities.items()
                                        if e['raw_class'] in ('wall', 'windowsill', 'window_sill')}
        allowed = {owner for owner, key in self.identities.items() if key in own}
        source_owner = np.isin(self.owners[yy, xx], list(allowed))
        candidates = np.flatnonzero(physical & source_owner)
        valid = np.zeros(len(xx), bool)
        source_ok, semantic_ok = np.zeros_like(valid), np.zeros_like(valid)
        if len(candidates):
            source_ok[candidates] = c._source_coverage(entry, xy[candidates], z[candidates], jitter=False)[0]
            semantic_ok[candidates] = c.semantic_coverage(entry, xy[candidates], z[candidates], jitter=False)[0]
            valid = physical & source_owner & source_ok & semantic_ok
        source_semantic_count = int(valid.sum())
        if entry['relation'] == 'on' and valid.any():
            key = entry['anchor_id']
            if key not in self.exposure:
                entity = c.entities[key]
                self.exposure[key] = SourceExposure(collider_triangles(c.stage, c.xcache, entity),
                                                    shape(entity['footprint']), device='cpu')
            ids = np.flatnonzero(valid)
            valid[ids] &= self.exposure[key].exposed(np.column_stack((xy[ids], z[ids])),
                                                    np.full(len(ids), c.width/2), c.flatness)[0]
        if entry['relation'] == 'on' and native_centers.any():
            key = entry['anchor_id']
            if key not in self.exposure:
                entity = c.entities[key]
                self.exposure[key] = SourceExposure(collider_triangles(c.stage, c.xcache, entity),
                                                    shape(entity['footprint']), device='cpu')
            ids = np.flatnonzero(native_centers)
            native_centers[ids] &= self.exposure[key].exposed(np.column_stack((xy[ids], native_z[ids])),
                                                            np.full(len(ids), c.width/2), c.flatness)[0]
            ids = np.flatnonzero(native_full & native_centers)
            native_full[ids] &= self.exposure[key].exposed(np.column_stack((xy[ids], native_z[ids])),
                                                         np.full(len(ids), (c.width+c.step)/2), c.flatness)[0]
            native_full &= native_centers
        exposure_count = int(valid.sum())
        tested = []
        if entry['relation'] in ('on', 'windowsill_on') and valid.any():
            ids = np.flatnonzero(valid)
            clear, tested = self.clear(np.column_stack((xy[ids], z[ids])))
            valid[ids] &= clear
        with np.load(self.directory/entry['region_file'], allow_pickle=False) as data:
            dimensions = tuple(data['shape'])
            mask = np.unpackbits(data['mask_bits'], bitorder='little')[:int(np.prod(dimensions))].reshape(dimensions).astype(bool)
        a, b, d, e = entry['bbox_grid_yx']
        inside = (yy >= a) & (yy < d) & (xx >= b) & (xx < e)
        raw = np.zeros(len(xx), bool)
        raw[inside] = mask[yy[inside]-a, xx[inside]-b]
        missing = valid & ~raw
        hit_owners = patch['owner'].ravel()
        top_sources = []
        for owner, count in zip(*np.unique(hit_owners[hit_owners >= 0], return_counts=True)):
            key = self.identities[int(owner)]
            top_sources.append(dict(source_asset=key, raw_class=c.entities[key]['raw_class'], centers=int(count)))
        from .support_position_freedom import configuration_freedom
        native_shape = patch['valid'].shape
        native_domain = configuration_freedom(native_centers.reshape(native_shape),
            (native_centers & ~native_full).reshape(native_shape), c.step, c.width)
        native_domain.update(centers=int(native_centers.sum()),
                             covers_actual_component=bool(native_centers[at_component].all()),
                             actual_component_omissions=int((~native_centers[at_component]).sum()),
                             height_model='component median, exact local height at each actual center',
                             scope='source-backed, source-exposed pre-occupancy hypothesis in the same local lattice; semantic competition and room/range retained')
        return dict(id=entry['id'], component_centers=len(cells), patch_first_yx=first.tolist(),
                    patch_last_yx=last.tolist(), patch_centers=len(xx), independent_field_exact=True,
                    no_upward_ray=int((~patch['ray_hit']).sum()),
                    ray_but_failed_physical_flatness=int((patch['ray_hit'] & ~patch['valid']).sum()),
                    physical_centers=int(physical.sum()), allowed_owner_centers=int((physical & source_owner).sum()),
                    source_and_semantic_centers=source_semantic_count, exposed_centers=exposure_count,
                    independently_legal_centers=int(valid.sum()), independent_legal_outside_raw=int(missing.sum()),
                    missing_examples_xy_m=xy[missing][:16].tolist(),
                    raw_centers_in_patch=int(raw.sum()), top_sources=top_sources,
                    native_reference_domain=native_domain,
                    complete_collision_sources=tested,
                    disposition='investigate_raw_domain_incompleteness' if missing.any() else 'no_local_raw_domain_omission_found',
                    scope='reference-width neighbourhood and exact physical reconstruction; no semantic approval or sampling mask edit',
                    source_sha256=c.source_sha,
                    algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
