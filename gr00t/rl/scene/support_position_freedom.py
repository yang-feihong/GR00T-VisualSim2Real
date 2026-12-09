"""Distinguish native narrow supports from one-directional occupied remnants.

This describes configuration-space freedom, separately from physical backing
and semantic identity. Existing support reference width sets the displacement
scale; there is no region point-count or area threshold.
"""
import numpy as np
import shapely
from shapely.geometry import MultiPoint


def minimum_directional_width(points):
    """An upper bound on the width of the actual configuration domain.

    Convexification may bridge holes; it is only used to prove insufficient
    width when even this superset is narrow. It never certifies its interior.
    """
    points=np.asarray(points,dtype=np.float64)
    if not len(points):return 0.
    hull=MultiPoint(points).convex_hull
    if hull.geom_type!='Polygon':return 0.
    vertices=np.asarray(hull.exterior.coords)[:-1]
    edges=np.roll(vertices,-1,axis=0)-vertices
    lengths=np.linalg.norm(edges,axis=1);edges=edges[lengths>0]/lengths[lengths>0,None]
    normals=np.column_stack((-edges[:,1],edges[:,0]))
    return float(np.ptp(vertices@normals.T,axis=0).min())


def configuration_freedom(mask,fixed,step,reference_width):
    """Measure actual certified centers plus their existing jitter freedom."""
    mask,fixed=np.asarray(mask,bool),np.asarray(fixed,bool)
    if mask.shape!=fixed.shape or (fixed&~mask).any() or step<=0 or reference_width<=0:
        raise ValueError('Invalid configuration-domain evidence')
    yy,xx=np.nonzero(mask)
    if not len(xx):return dict(minimum_directional_width_m=0.,has_two_directional_reference_freedom=False)
    # Subtract integer offsets before any floating operation. Translation of
    # the scene must not turn a degenerate grid line into a wider domain.
    points=np.column_stack((xx-xx.min(),yy-yy.min())).astype(float)
    moving=~fixed[yy,xx];vertices=[points]
    for dx,dy in [(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)]:
        vertices.append(points[moving]+[dx,dy])
    width_units=minimum_directional_width(np.concatenate(vertices));width=width_units*step
    return dict(minimum_directional_width_m=width,
        has_two_directional_reference_freedom=bool(width_units>=reference_width/step),
        scope='width upper bound of certified position domain, not support area or a convex-hull interior certificate')


def native_support_freedom(backing,reference_width):
    """Classify native backing before occupancy, using positive certificates.

    A 2-reference-wide square supports independent reference displacements.
    Conversely, a long backing wholly in a strip narrower than two references
    is naturally narrow. Uncertain shapes remain explicitly unconfirmed.
    Caller must provide the height-matched, connected backing under the region.
    """
    from .support_sampling_geometry import square_coverage
    if backing.is_empty:return dict(kind='unconfirmed',reason='missing_native_backing')
    # Height-band clipping can leave line fragments alongside polygons. Those
    # fragments cannot back a placement and GEOS's inscribed-circle operation
    # does not accept a mixed GeometryCollection.
    pending=[backing];polygons=[]
    while pending:
        part=pending.pop()
        if part.geom_type=='Polygon':polygons.append(part)
        elif hasattr(part,'geoms'):pending.extend(part.geoms)
    backing=shapely.union_all(polygons)
    if backing.is_empty:return dict(kind='unconfirmed',reason='no_polygonal_native_backing')
    candidates=[backing.representative_point(),backing.centroid]
    if hasattr(shapely,'maximum_inscribed_circle'):
        circle=shapely.maximum_inscribed_circle(backing)
        candidates.append(shapely.Point(circle.coords[0]))
    xy=np.array([[p.x,p.y] for p in candidates])
    accepted=square_coverage(backing,xy,reference_width)
    if accepted.any():
        return dict(kind='two_directional',native_witness_center_xy_m=xy[np.flatnonzero(accepted)[0]].tolist(),
            native_witness_square_width_m=2*reference_width)
    hull=backing.convex_hull
    boundary=np.asarray(hull.exterior.coords) if hull.geom_type=='Polygon' else np.asarray(hull.coords)
    short=minimum_directional_width(boundary)
    # An AABB diagonal is an upper bound and cannot prove that two native
    # points are separated. Use an attained pair distance instead.
    start=int(np.linalg.norm(boundary-boundary.mean(axis=0),axis=1).argmax())
    diameter=float(np.linalg.norm(boundary-boundary[start],axis=1).max())
    if short<2*reference_width and diameter>=2*reference_width:
        return dict(kind='naturally_narrow',native_strip_width_m=short,native_extent_m=diameter)
    return dict(kind='unconfirmed',reason='neither_positive_broad_support_nor_native_narrow_strip_certificate')


def assess_position_freedom(mask,fixed,step,reference_width,native_backing):
    actual=configuration_freedom(mask,fixed,step,reference_width)
    if actual['has_two_directional_reference_freedom']:
        return dict(disposition='continue_existing_checks',actual=actual,
            scope='directional width alone does not establish semantic or geometric correctness')
    native=native_support_freedom(native_backing,reference_width)
    if native['kind']=='naturally_narrow':
        return dict(disposition='continue_existing_length_and_source_checks',actual=actual,native=native)
    return dict(disposition='hold_pending_normal_sampling',actual=actual,native=native,
        reason='broad_native_support_reduced_to_narrow_configuration_remnant' if native['kind']=='two_directional'
            else 'native_support_freedom_unconfirmed')


def native_window_sill_domain(backing,body,room_side,room_reach):
    """Native height-matched backing on the already evidenced room side.

    This clips physical support, before occupancy, to the existing window-body
    rule. It does not infer a sill from an asset name or approve room ownership.
    The caller must independently verify the room-side evidence.
    """
    from shapely.geometry import Polygon,shape
    if room_side not in (-1,1) or room_reach<=0:
        raise ValueError('Missing window room-side evidence')
    axis,normal=np.asarray(body['axis']),np.asarray(body['normal'])
    edge=body['depth_max_m'] if room_side>0 else body['depth_min_m']
    reach=room_reach+body.get('room_connection_extra_m',0.)
    lo,hi=sorted((edge,edge+room_side*reach))
    along_lo=body.get('interior_along_min_m',body['along_min_m'])
    along_hi=body.get('interior_along_max_m',body['along_max_m'])
    domain=Polygon([axis*a+normal*b for a,b in
        [(along_lo,lo),(along_hi,lo),(along_hi,hi),(along_lo,hi)]])
    if 'upright_exclusion_geometry' in body:
        domain=domain.difference(shape(body['upright_exclusion_geometry']))
    return backing.intersection(domain)
