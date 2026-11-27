"""Offline window-sill, wall-side floor and interior-corner semantic candidates.

The shared sampler may build and cache this extension on first scene use. Room
polygons describe floor domains: window support may sit outside those domains,
but its source instance and nearest adjacent room remain explicitly recorded.
"""
from dataclasses import dataclass
import hashlib

import numpy as np
import shapely
from shapely.geometry import LineString, Point, shape, mapping
from shapely.geometry.polygon import orient


@dataclass(frozen=True)
class ArchitecturalRules:
    near_max_m: float = .50
    wall_evidence_tolerance_m: float = .03
    boundary_simplification_m: float = .02
    minimum_wall_length_m: float = .25
    minimum_corner_angle_deg: float = 45.
    maximum_corner_angle_deg: float = 135.
    window_room_link_max_m: float = .35
    window_room_tie_m: float = .01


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


def architectural_regions(entities, rooms, support, owners, heights, x0, y0,
                          step, doors=(), rules=ArchitecturalRules()):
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
    walls = [e for e in entities if e['raw_class'] == 'wall' and not polys[e['id']].is_empty]
    wall_union = shapely.union_all([polys[e['id']] for e in walls])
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
    blockers = shapely.union_all([polys[e['id']] for e in entities
        if e['raw_class'] not in ('wall', 'floor')
        and e['min_xyz'][2] < 1.05 and e['max_xyz'][2] > .12])
    shapely.prepare(blockers)
    candidates, issues = [], []

    def anchor(rid, label, kind, geom, sources):
        return dict(id=_identity(kind, rid, geom), room_id=rid, label=label,
                    raw_class=kind, geometry=mapping(geom),
                    source_primitives=sorted({p for s in sources for p in s['source_primitives']}),
                    source_entity_ids=sorted(s['id'] for s in sources))

    def floor_mask(rid, target, second=None):
        xmin, ymin, xmax, ymax = target.bounds
        radius = rules.near_max_m
        positions = np.flatnonzero(room_point_masks[rid] & (xs >= xmin-radius)
            & (xs <= xmax+radius) & (ys >= ymin-radius) & (ys <= ymax+radius))
        points = shapely.points(xs[positions], ys[positions])
        distance = shapely.distance(points, target)
        keep = (distance > 1e-8) & (distance <= radius)
        if second is not None:
            keep &= shapely.distance(points, second) <= radius
        positions, points = positions[keep], points[keep]
        lines = shapely.shortest_line(points, target)
        okay = shapely.covers(visibility[rid], lines)
        if not blockers.is_empty:
            okay &= ~shapely.intersects(blockers, lines)
        result = np.zeros_like(floor)
        result[yy[positions[okay]], xx[positions[okay]]] = True
        return result

    def source_walls(line):
        return [e for e in walls if line.intersection(
            polys[e['id']].buffer(rules.wall_evidence_tolerance_m)).length >= .05]

    for room in valid_rooms:
        rid = room['id']; wall_number = corner_number = 0
        simple = room_polys[rid].simplify(rules.boundary_simplification_m, preserve_topology=True)
        for polygon in _parts(simple, 'Polygon'):
            coords = np.asarray(orient(polygon, sign=1).exterior.coords)[:-1]
            sides = [LineString([coords[i], coords[(i+1) % len(coords)]]) for i in range(len(coords))]
            evidenced = []
            for side in sides:
                backed = side.intersection(wall_evidence).difference(door_cut)
                pieces = [p for p in _parts(backed, 'LineString') if p.length >= rules.minimum_wall_length_m]
                evidenced.append(shapely.union_all(pieces))
                for piece in sorted(pieces, key=lambda p: tuple(p.bounds)):
                    sources = source_walls(piece)
                    if not sources:
                        continue
                    wall_number += 1
                    ref = anchor(rid, f'墙段{wall_number}', 'wall_side', piece, sources)
                    candidates.append(dict(anchor=ref, room_id=rid, relation='beside_wall_floor',
                        mask=floor_mask(rid, piece), rule=dict(max_distance_m=rules.near_max_m,
                        definition='qualified floor beside an evidenced straight room-side wall segment; door openings removed; no minimum gap',
                        source_wall_ids=ref['source_entity_ids'], no_added_clearance=True)))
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
                mask = floor_mask(rid, point)
                # Both incident wall segments must also be within the cap.
                py, px = np.nonzero(mask)
                pp = shapely.points(x0 + px*step, y0 + py*step)
                keep = (shapely.distance(pp, a) <= rules.near_max_m) & (shapely.distance(pp, b) <= rules.near_max_m)
                mask[py[~keep], px[~keep]] = False
                candidates.append(dict(anchor=ref, room_id=rid, relation='corner_floor', mask=mask,
                    rule=dict(max_distance_m=rules.near_max_m, interior_angle_deg=angle,
                    definition='qualified floor within 0.50m Euclidean distance of a convex meeting of two evidenced walls; not a square extending 0.71m diagonally',
                    incident_wall_geometries=[mapping(a), mapping(b)], source_wall_ids=ref['source_entity_ids'], no_added_clearance=True)))

    support_by_asset = {o['asset']: o for o in support['objects']}
    window_count = {r['id']: 0 for r in valid_rooms}
    for entity in sorted(entities, key=lambda e:e['id']):
        if entity['raw_class'] not in ('window', 'windowsill', 'window_sill'):
            continue
        record = support_by_asset.get(entity['id'])
        if record is None:
            issues.append(dict(kind='window_has_no_qualified_support', anchor_id=entity['id']))
            continue
        y, x = np.nonzero(owners == record['owner_id'])
        pts = shapely.points(x0+x*step, y0+y*step)
        linked = [rid for rid, poly in room_polys.items()
                  if poly.distance(polys[entity['id']]) <= rules.window_room_link_max_m]
        if not linked:
            issues.append(dict(kind='window_room_unresolved', anchor_id=entity['id']))
            continue
        distances = np.stack([shapely.distance(pts, room_polys[rid]) for rid in linked])
        nearest = distances.min(0)
        for rid, distance in zip(linked, distances):
            accepted = distance <= nearest + rules.window_room_tie_m
            if not accepted.any():
                continue
            window_count[rid] += 1
            ref = dict(id=entity['id'], room_id=rid, label=f'窗台{window_count[rid]}',
                raw_class=entity['raw_class'], geometry=entity['footprint'],
                source_primitives=entity['source_primitives'])
            mask = np.zeros_like(floor); mask[y[accepted], x[accepted]] = True
            candidates.append(dict(anchor=ref, room_id=rid, relation='windowsill_on', mask=mask,
                rule=dict(definition='qualified exposed support on the exact window asset; nearest adjacent known room, without clipping away structural support outside its floor domain',
                    source_owner_id=record['owner_id'], room_binding='nearest adjacent room per qualified center; ties retained',
                    room_link_max_m=rules.window_room_link_max_m, room_tie_m=rules.window_room_tie_m,
                    linked_room_ids=linked, max_room_distance_m=float(distance[accepted].max()),
                    support_source_identity_preserved=True)))
    return candidates, issues
