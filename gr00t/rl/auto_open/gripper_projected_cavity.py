"""Asset-only construction of the reviewed XZ cavity, extruded through Y.

The definition is shared by drawings and the runtime soft-cost cache. It does
not change physical solids or any grasp-target admission test.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import distance_transform_edt

STEP = .001
INNER_EXTRA = .001
LOWER = np.array([-.115, -.055])
SHAPE = (246, 191)


@lru_cache(maxsize=512)
def _edges(data, shape):
    hull = ConvexHull(np.frombuffer(data, dtype=np.float64).reshape(shape))
    return np.unique(np.sort(np.concatenate([hull.simplices[:, [0, 1]],
        hull.simplices[:, [1, 2]], hull.simplices[:, [2, 0]]]), axis=1), axis=0)


def section(points, y):
    points = np.asarray(points, dtype=np.float64)
    edges = _edges(points.tobytes(), points.shape)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    da, db = a[:, 1]-y, b[:, 1]-y
    hit = da*db < 0
    out = a[hit]+(b[hit]-a[hit])*(da[hit]/(da[hit]-db[hit]))[:, None]
    out = np.concatenate([out, points[np.abs(points[:, 1]-y) < 1.e-9]])
    out = np.unique(np.round(out[:, [0, 2]], 11), axis=0)
    if len(out) < 3:
        return None
    try:
        return out[ConvexHull(out).vertices]
    except Exception:
        return None


def lip(parts, y, moving):
    polygons = [p for part in parts if (p := section(part, y)) is not None]
    if not polygons:
        return None
    v = np.concatenate(polygons)
    nose = v[v[:, 0] >= v[:, 0].max()-.010]
    height = nose[:, 1].min() if moving else nose[:, 1].max()
    inner = nose[np.abs(nose[:, 1]-height) < 1.e-7]
    return inner[np.argmax(inner[:, 0])].copy()


def protected_mask(fixed, moving, rotation, pivot, *, lower=LOWER, shape=SHAPE, step=STEP):
    """Reproduce the reviewed raster definition, including bounded side cavities.

    rotation maps the original moving collision parts into TCP coordinates.
    Both lips continue along their own jaw. Only the internal exemption gets
    the extra millimetre; outer surfaces and physical solids remain unchanged.
    """
    from shapely.geometry import Polygon, LineString
    from shapely.ops import unary_union
    from shapely import contains_xy, prepare
    def contains(geometry, x, z):
        prepare(geometry)
        return contains_xy(geometry, x, z)
    fixed = [np.asarray(p, np.float64) for p in fixed]
    moving = [np.asarray(p, np.float64) for p in moving]
    turned = [p@rotation.T+pivot for p in moving]
    xx, zz = np.meshgrid(lower[0]+np.arange(shape[0])*step,
        lower[1]+np.arange(shape[1])*step, indexing='ij')
    profiles = [Polygon(p[:, [0, 2]][ConvexHull(p[:, [0, 2]]).vertices])
                for p in fixed+turned]
    silhouette = unary_union(profiles)
    eps = 1.e-5

    def holes(surface, f, m):
        line = LineString([f, m])
        sealed = unary_union([surface.buffer(eps), line.buffer(10*eps, cap_style=3)])
        components = list(sealed.geoms) if hasattr(sealed, 'geoms') else [sealed]
        return [Polygon(r) for p in components for r in getattr(p, 'interiors', [])
                if r.distance(line) < 20*eps]

    f = lip(fixed, 0., False)
    m0 = lip(moving, 0., True)
    if f is None or m0 is None:
        raise ValueError('Cannot identify the two actual inner lips')
    m = (rotation@np.array([m0[0], 0., m0[1]])+pivot)[[0, 2]]
    projected_holes = holes(silhouette, f, m)
    inner = contains(unary_union(projected_holes).buffer(2*eps), xx, zz)
    delta = m-f
    normal = np.array([delta[1], -delta[0]])
    if normal[0] < 0:
        normal = -normal
    forward = (xx-f[0])*normal[0]+(zz-f[1])*normal[1]
    direction = (rotation@np.array([1., 0., 0.]))[[0, 2]]
    mouth = ((zz > f[1]+1.e-10) &
        (direction[0]*(zz-m[1])-direction[1]*(xx-m[0]) < -1.e-10) &
        (forward >= -20*eps))
    projected_solid = contains(silhouette.buffer(1.e-9), xx, zz)
    bounded = np.zeros(shape, bool)
    # Cross-sections are preparation only, never evaluated during planning.
    for y in np.arange(-.055, .055+step*.5, step):
        f = lip(fixed, y, False)
        m0 = lip(moving, y, True)
        if f is None or m0 is None:
            continue
        m = (rotation@np.array([m0[0], y, m0[1]])+pivot)[[0, 2]]
        delta = m-f
        if np.linalg.norm(delta) < step*.5:
            continue
        n = np.array([delta[1], -delta[0]])/np.linalg.norm(delta)
        if n[0] < 0:
            n = -n
        polygons = [Polygon(p) for part in fixed+turned
                    if (p := section(part, y)) is not None]
        surface = unary_union(polygons)
        enclosed = holes(surface, f, m)
        if not enclosed:
            continue
        kept = contains(unary_union(enclosed).buffer(2*eps), xx, zz)
        channel = ((zz >= min(f[1], m[1])-1.e-10) &
                   (zz <= max(f[1], m[1])+1.e-10) &
                   ((xx-f[0])*n[0]+(zz-f[1])*n[1] >= -20*eps))
        solid = contains(surface.buffer(1.e-10), xx, zz)
        bounded |= kept & ~channel & ~solid
    protected = bounded | ((inner | mouth) & ~projected_solid)
    return distance_transform_edt(~protected, sampling=step) <= INNER_EXTRA+1.e-12
