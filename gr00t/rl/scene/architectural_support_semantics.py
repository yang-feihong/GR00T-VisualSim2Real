"""Offline window-sill, wall-side floor and interior-corner semantic candidates.

This module runs during offline asset publication. Room floor polygons need not
include wall thickness; windowsill regions require measured window-body evidence
and a connection into the window interior side of their own room.
"""
from dataclasses import dataclass
import hashlib

import numpy as np
import shapely
from shapely.geometry import LineString, Point, shape, mapping
from shapely.geometry.polygon import orient
from gr00t.rl.scene.window_sill_geometry import interior_sill_points, WINDOW_SILL_VERSION


@dataclass(frozen=True)
class ArchitecturalRules:
    near_max_m: float = .50
    wall_evidence_tolerance_m: float = .03
    boundary_simplification_m: float = .02
    minimum_wall_length_m: float = .25
    minimum_corner_angle_deg: float = 45.
    maximum_corner_angle_deg: float = 135.
    window_room_link_max_m: float = .35
    window_sill_height_tolerance_m: float = .15


def _parts(geometry, kind):
    if geometry.is_empty:
        return []
    if geometry.geom_type == kind:
        return [geometry]
    return [p for g in getattr(geometry, 'geoms', []) for p in _parts(g, kind)]


def _identity(prefix, room_id, geometry):
    digest = hashlib.sha256(room_id.encode() + shapely.to_wkb(
        shapely.set_precision(geometry, 1e-5))).hexdigest()[:16]
    return prefix + '_' + digest


def reference_footprint_free(obstacles, xy, width):
    """Test the existing reference footprint, without an extra safety margin.

    A center ray can thread a curtain fold while the supported footprint
    overlaps the fabric. Ground backing alone cannot detect that collision.
    """
    xy = np.asarray(xy)
    if obstacles.is_empty:
        return np.ones(len(xy), dtype=bool)
    half = width / 2
    footprints = shapely.box(xy[:, 0]-half, xy[:, 1]-half,
                            xy[:, 0]+half, xy[:, 1]+half)
    return ~shapely.intersects(obstacles, footprints)



def alongside_segment(xy, segment):
    """Finite wall-side strip; an endpoint disk is not the wall's side."""
    ends = np.asarray(segment.coords)[[0, -1]]
    delta = ends[1]-ends[0]
    coordinate = (np.asarray(xy)-ends[0]) @ delta
    length_squared = float(delta @ delta)
    return (coordinate >= 0.) & (coordinate <= length_squared)

def architectural_regions(entities, rooms, support, owners, heights, x0, y0,
                          step, doors=(), rules=ArchitecturalRules(), window_bodies=None,
                          obstacle_footprints=None):
    """Return candidate dictionaries, masks, source references and data issues.

    Wall sides are straight room-boundary portions backed by actual wall
    collision projections. Door footprints are removed before wall splitting.
    Corners require two evidenced sides and a convex interior room angle.
    All floor candidates use qualified floor owners; no clearance is added.
    """
    valid_rooms = [r for r in rooms if r['type_confirmed']]
    room_polys = {r['id']: shape(r['geometry']) for r in valid_rooms}
    visibility = {rid: poly.buffer(.001) for rid,poly in room_polys.items()}
    for poly in [*room_polys.values(),*visibility.values()]:
        shapely.prepare(poly)
    polys = {e['id']: shape(e['footprint']) for e in entities}
    obstacle_polys = polys if obstacle_footprints is None else obstacle_footprints
    walls = [e for e in entities if e['raw_class'] == 'wall'
             and e['id'] in obstacle_polys and not obstacle_polys[e['id']].is_empty]
    wall_buffers = [obstacle_polys[e['id']].buffer(rules.wall_evidence_tolerance_m)
                    for e in walls]
    wall_tree = shapely.STRtree(wall_buffers)
    wall_union = shapely.union_all([obstacle_polys[e['id']] for e in walls])
    wall_evidence = wall_union.buffer(rules.wall_evidence_tolerance_m)
    door_union = shapely.union_all([shape(d['footprint']) for d in doors])
    door_cut = door_union.buffer(.01) if not door_union.is_empty else door_union
    floor_ids = [o['owner_id'] for o in support['objects'] if o['raw_class'] == 'floor']
    floor = np.isin(owners, floor_ids) & (owners >= 0) & (heights >= -.02) & (heights < .12)
    yy, xx = np.nonzero(floor)
    xs, ys = x0 + xx * step, y0 + yy * step
    room_point_masks = {rid: shapely.contains_xy(poly, xs, ys)
                        for rid, poly in room_polys.items()}
    # Project actual obstacles without inflating them; omit walls at the target.
    blockers = shapely.union_all([obstacle_polys[e['id']] for e in entities
        if e['raw_class'] != 'floor'
        and e['id'] in obstacle_polys])
    shapely.prepare(blockers)
    # A floor location can belong to several wall/corner semantics. Its
    # footprint collision is task-independent and must only be computed once.
    reference_free = np.full(len(xs), -1, dtype=np.int8)
    from .room_boundary_correspondence import native_room_boundary_path
    candidates, issues = [], []

    def anchor(rid, label, kind, geom, sources):
        return dict(id=_identity(kind, rid, geom), room_id=rid, label=label,
                    raw_class=kind, geometry=mapping(geom),
                    source_primitives=sorted({p for s in sources for p in s['source_primitives']}),
                    source_entity_ids=sorted(s['id'] for s in sources))

    def floor_mask(rid, target, second=None, return_counts=False, corner=False):
        xmin, ymin, xmax, ymax = target.bounds
        radius = rules.near_max_m
        positions = np.flatnonzero(room_point_masks[rid] & (xs >= xmin-radius)
            & (xs <= xmax+radius) & (ys >= ymin-radius) & (ys <= ymax+radius))
        points = shapely.points(xs[positions], ys[positions])
        distance = shapely.distance(points, target)
        keep = (distance > 1e-8) & (distance <= radius)
        if not corner:
            keep &= alongside_segment(np.column_stack((xs[positions], ys[positions])), target)
        if second is not None:
            keep &= shapely.distance(points, second) <= radius
        positions, points = positions[keep], points[keep]
        counts = dict(range_centers=len(positions))
        lines = shapely.shortest_line(points, target)
        okay = shapely.covers(visibility[rid], lines)
        counts['after_room_line'] = int(okay.sum())
        if not blockers.is_empty:
            # Structural neighbourhood describes the placement, not a ray
            # through furniture to the mathematical wall/corner anchor.
            okay &= ~shapely.intersects(blockers, points)
            counts['after_relation_obstruction'] = int(okay.sum())
            live = np.flatnonzero(okay)
            unknown = positions[live[reference_free[positions[live]] < 0]]
            if len(unknown):
                reference_free[unknown] = reference_footprint_free(blockers,
                    np.column_stack((xs[unknown], ys[unknown])),
                    float(support.get('support_width_m', .05)))
            okay[live] &= reference_free[positions[live]].astype(bool)
        counts['after_reference_footprint'] = int(okay.sum())
        result = np.zeros_like(floor)
        result[yy[positions[okay]], xx[positions[okay]]] = True
        counts['after_obstruction'] = int(okay.sum())
        return (result, counts) if return_counts else result

    def source_walls(line):
        # Stable entity order preserves anchor identities. Buffer each wall
        # once, and only intersect overlapping envelopes on detailed scenes.
        return [walls[i] for i in sorted(wall_tree.query(line))
                if line.intersection(wall_buffers[i]).length >= .05]

    for room in valid_rooms:
        rid = room['id']; wall_number = corner_number = 0
        simple = room_polys[rid].simplify(rules.boundary_simplification_m, preserve_topology=True)
        for polygon in _parts(simple, 'Polygon'):
            coords = np.asarray(orient(polygon, sign=1).exterior.coords)[:-1]
            sides = [LineString([coords[i], coords[(i+1) % len(coords)]]) for i in range(len(coords))]
            evidenced = []
            for side in sides:
                backed = side.intersection(wall_evidence).difference(door_cut)
                simplified_pieces = [p for p in _parts(backed, 'LineString') if p.length >= rules.minimum_wall_length_m]
                pieces, correspondence = [], {}
                for simplified_piece in simplified_pieces:
                    native = native_room_boundary_path(room_polys[rid], simplified_piece,
                        rules.boundary_simplification_m)
                    if native is None:
                        issues.append(dict(kind='unconfirmed_room_boundary_correspondence',
                            room_id=rid, simplified_wall_geometry=mapping(simplified_piece)))
                        continue
                    # Reapply evidence and door cuts on the actual boundary;
                    # correspondence must not restore a removed door opening.
                    for part in _parts(native.intersection(wall_evidence).difference(door_cut), 'LineString'):
                        if part.length >= rules.minimum_wall_length_m:
                            pieces.append(part)
                            correspondence[shapely.to_wkb(part)] = mapping(simplified_piece)
                evidenced.append(shapely.union_all(pieces))
                for piece in sorted(pieces, key=lambda p: tuple(p.bounds)):
                    sources = source_walls(piece)
                    if not sources:
                        continue
                    wall_number += 1
                    ref = anchor(rid, f'墙段{wall_number}', 'wall_side', piece, sources)
                    mask, counts = floor_mask(rid, piece, return_counts=True)
                    candidates.append(dict(anchor=ref, room_id=rid, relation='beside_wall_floor',
                        mask=mask, rule=dict(max_distance_m=rules.near_max_m, selection_counts=counts,
                        definition='reference-footprint-free floor alongside the finite evidenced room-side wall segment; no endpoint caps or obstacle ray to the wall; door openings removed; no added gap',
                        source_wall_ids=ref['source_entity_ids'], no_added_clearance=True,
                        boundary_correspondence=dict(kind='native_room_boundary_path',
                            simplified_anchor_geometry=correspondence[shapely.to_wkb(piece)],
                            maximum_deviation_m=rules.boundary_simplification_m))))
            for i, vertex in enumerate(coords):
                previous = coords[(i-1) % len(coords)] - vertex
                following = coords[(i+1) % len(coords)] - vertex
                if min(np.linalg.norm(previous), np.linalg.norm(following)) < rules.minimum_wall_length_m:
                    continue
                # CCW outer ring: interior convex turns have cross(incoming,outgoing)>0.
                cross = -previous[0]*following[1] + previous[1]*following[0]
                angle = float(np.degrees(np.arccos(np.clip(np.dot(previous, following) /
                    (np.linalg.norm(previous)*np.linalg.norm(following)), -1, 1))))
                point = Point(vertex)
                if cross <= 0 or not rules.minimum_corner_angle_deg <= angle <= rules.maximum_corner_angle_deg:
                    continue
                a, b = evidenced[(i-1) % len(coords)], evidenced[i]
                if a.is_empty or b.is_empty or max(point.distance(a), point.distance(b)) > .001:
                    continue
                sources = source_walls(sides[(i-1) % len(coords)]) + source_walls(sides[i])
                sources = list({s['id']: s for s in sources}.values())
                corner_number += 1
                ref = anchor(rid, f'墙角{corner_number}', 'wall_corner', point, sources)
                mask, counts = floor_mask(rid, point, return_counts=True, corner=True)
                # Both incident wall segments must also be within the cap.
                py, px = np.nonzero(mask)
                pp = shapely.points(x0 + px*step, y0 + py*step)
                keep = (shapely.distance(pp, a) <= rules.near_max_m) & (shapely.distance(pp, b) <= rules.near_max_m)
                mask[py[~keep], px[~keep]] = False
                counts['after_incident_walls'] = int(mask.sum())
                candidates.append(dict(anchor=ref, room_id=rid, relation='corner_floor', mask=mask,
                    rule=dict(max_distance_m=rules.near_max_m, interior_angle_deg=angle, selection_counts=counts,
                        definition='reference-footprint-free floor within 0.50m of a convex meeting of two evidenced walls; room line retained, no obstacle visibility route to the exact vertex required',
                    incident_wall_geometries=[mapping(a), mapping(b)], source_wall_ids=ref['source_entity_ids'], no_added_clearance=True)))

    # Window-frame tops are not sills. Candidate supports may instead belong
    # to the wall below the opening or a separately authored sill instance.
    window_bodies = window_bodies or {}
    structural_ids = [o['owner_id'] for o in support['objects']
                      if o['raw_class'] in ('wall', 'window', 'windowsill', 'window_sill')]
    sy, sx = np.nonzero(np.isin(owners, structural_ids) & (heights > .12))
    support_width = support.get('support_width_m', .05)
    window_count = {r['id']: 0 for r in valid_rooms}
    for entity in sorted(entities, key=lambda e:e['id']):
        if entity['raw_class'] != 'window':
            continue
        body = window_bodies.get(entity['id'])
        if body is None:
            issues.append(dict(kind='window_body_unresolved', anchor_id=entity['id']))
            continue
        linked = [rid for rid, poly in room_polys.items()
                  if poly.distance(polys[entity['id']]) <= rules.window_room_link_max_m]
        if not linked:
            issues.append(dict(kind='window_room_unresolved', anchor_id=entity['id']))
            continue
        # Crop early: no per-window full-scene support-point computation.
        xmin,ymin,xmax,ymax = polys[entity['id']].bounds
        reach = rules.window_room_link_max_m
        xs, ys = x0+sx*step, y0+sy*step
        local = (xs>=xmin-reach)&(xs<=xmax+reach)&(ys>=ymin-reach)&(ys<=ymax+reach)
        y,x = sy[local],sx[local]
        # Never borrow a different window's rail or an unrelated item of furniture.
        allowed = [o['owner_id'] for o in support['objects']
                   if o['raw_class'] in ('wall','windowsill','window_sill') or o['asset']==entity['id']]
        local = np.isin(owners[y,x], allowed)
        y,x = y[local],x[local]
        published = False
        for rid in linked:
            accepted, side = interior_sill_points(body, room_polys[rid], x0+x*step, y0+y*step,
                heights[y,x], support_width=support_width,
                room_reach=reach, height_tolerance=rules.window_sill_height_tolerance_m)
            if not accepted.any():
                continue
            published = True
            window_count[rid] += 1
            source_assets = {o['asset'] for o in support['objects']
                             if o['owner_id'] in np.unique(owners[y[accepted],x[accepted]])}
            sources = [e for e in entities if e['id'] in source_assets]
            ref = dict(id=entity['id'], room_id=rid, label=f'窗台{window_count[rid]}',
                raw_class='windowsill', geometry=entity['footprint'],
                source_primitives=sorted({p for e in sources for p in e['source_primitives']}))
            mask = np.zeros_like(floor); mask[y[accepted], x[accepted]] = True
            candidates.append(dict(anchor=ref, room_id=rid, relation='windowsill_on', mask=mask,
                rule=dict(definition='qualified structural support beside the lower window body, outside its frame on the locally evidenced room interior side',
                    windowsill_version=WINDOW_SILL_VERSION, window_body=body,
                    room_interior_side=side, support_probe_width_m=support_width,
                    height_tolerance_m=rules.window_sill_height_tolerance_m,
                    room_link_max_m=reach, source_window_id=entity['id'],
                    support_source_assets=sorted(source_assets),
                    room_binding='same-side normal connection into the specific room; opposite side excluded')))
        if not published:
            issues.append(dict(kind='window_has_no_interior_sill',anchor_id=entity['id'],linked_room_ids=linked))
    return candidates, issues
