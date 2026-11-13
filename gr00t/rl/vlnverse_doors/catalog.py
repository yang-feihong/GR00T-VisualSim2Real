"""Offline source-door measurements and conservative horizontal sweep checks.

All poses are in original scene coordinates, in metres, with Z up. Source USD
files are never edited. Unknown or multi-leaf mechanisms are rejected explicitly.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

SCHEMA = "vlnverse_doorways_v1"


def mesh_triangles(prim, cache):
    from pxr import UsdGeom
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    if not len(points):
        return np.empty((0, 3, 3))
    xf = np.asarray(cache.GetLocalToWorldTransform(prim))
    points = points @ xf[:3, :3] + xf[3, :3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    if not len(counts):
        return np.empty((0, 3, 3))
    if np.all(counts == 3):
        return points[indices.reshape(-1, 3)]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    faces = []
    for j in range(1, int(counts.max()) - 1):
        s = starts[counts > j + 1]
        faces.append(np.stack([indices[s], indices[s + j], indices[s + j + 1]], 1))
    return points[np.concatenate(faces)] if faces else np.empty((0, 3, 3))


def clip_height(poly, counts, z, above):
    out = np.zeros((len(poly), 6, 3))
    lengths = np.zeros(len(poly), dtype=int)
    rows = np.arange(len(poly))
    for j in range(poly.shape[1]):
        valid = j < counts
        a = poly[rows, (j - 1) % np.maximum(counts, 1)]
        b = poly[:, j]
        inside_a = a[:, 2] >= z if above else a[:, 2] <= z
        inside_b = b[:, 2] >= z if above else b[:, 2] <= z
        cross = valid & (inside_a != inside_b)
        r = rows[cross]
        t = (z - a[cross, 2]) / (b[cross, 2] - a[cross, 2])
        out[r, lengths[r]] = a[cross] + t[:, None] * (b[cross] - a[cross])
        lengths[r] += 1
        r = rows[valid & inside_b]
        out[r, lengths[r]] = b[r]
        lengths[r] += 1
    return out, lengths


class CollisionGrid:
    """Source collision projection; outside the finite map is always blocked."""
    def __init__(self, lower, upper, resolution=0.02, occupied=None):
        self.lower = np.asarray(lower, dtype=float)
        self.resolution = float(resolution)
        size = np.ceil((np.asarray(upper) - self.lower) / resolution).astype(int) + 1
        self.occupied = np.zeros((size[1], size[0]), np.uint8) if occupied is None else occupied

    def pixels(self, xy):
        return np.rint((np.asarray(xy) - self.lower) / self.resolution).astype(np.int32)

    def paint(self, triangles, lower_z=0.08, upper_z=1.60, canvas=None):
        import cv2
        canvas = self.occupied if canvas is None else canvas
        select = (triangles[:, :, 2].max(1) >= lower_z) & (triangles[:, :, 2].min(1) <= upper_z)
        t = triangles[select]
        if not len(t):
            return
        # Bound temporary clipping arrays for detailed room meshes. Chunking
        # preserves polygon order and the exact same OpenCV occupancy pixels.
        for offset in range(0, len(t), 32768):
            chunk = t[offset:offset + 32768]
            p, c = clip_height(chunk, np.full(len(chunk), 3), lower_z, True)
            p, c = clip_height(p, c, upper_z, False)
            pixels = self.pixels(p[:, :, :2])
            valid = c >= 3
            # A convex integer polygon confined to a 2x2 pixel block fills
            # exactly its vertex pixels: every edge has length <=1 per axis,
            # leaving no additional interior lattice point. Batch these dense
            # CAD projections instead of issuing millions of OpenCV calls.
            vertices = np.arange(pixels.shape[1])[None] < c[:, None]
            bounded = np.where(vertices[:, :, None], pixels, pixels[:, :1])
            small = ((bounded.max(1) - bounded.min(1)) <= 1).all(-1) & valid
            points = pixels[small][vertices[small]]
            inside = ((points >= 0).all(-1) & (points[:, 0] < canvas.shape[1])
                      & (points[:, 1] < canvas.shape[0]))
            points = points[inside]
            canvas[points[:, 1], points[:, 0]] = 1
            remaining = valid & ~small
            for polygon, count in zip(pixels[remaining], c[remaining]):
                cv2.fillConvexPoly(canvas, polygon[:count], 1)

    def blocked(self, polygon, occupied=None):
        import cv2
        p = self.pixels(polygon)
        low, high = p.min(0), p.max(0)
        canvas = self.occupied if occupied is None else occupied
        if np.any(low < 0) or high[0] >= canvas.shape[1] or high[1] >= canvas.shape[0]:
            return True
        roi = canvas[low[1]:high[1] + 1, low[0]:high[0] + 1]
        mask = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(mask, p - low, 1)
        return bool(np.any(roi & mask))

    def line_free(self, start, end, radius=0.36, occupied=None):
        delta = np.asarray(end) - start
        length = np.linalg.norm(delta)
        if length < 1e-6:
            tangent = np.array([0., 1.])
        else:
            tangent = np.array([-delta[1], delta[0]]) / length
        along = np.array([tangent[1], -tangent[0]]) * radius
        # Rectangle includes end caps; conservative versus a circular footprint.
        corners = [start - along + radius*tangent, start - along - radius*tangent,
                   end + along - radius*tangent, end + along + radius*tangent]
        return not self.blocked(corners, occupied)

    def save(self, path):
        import os,tempfile
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as stream:
                temporary=Path(stream.name)
                np.savez_compressed(stream,lower=self.lower,resolution=self.resolution,occupied=self.occupied)
            os.replace(temporary,path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            lower, res, occ = data['lower'], float(data['resolution']), data['occupied']
        return cls(lower, lower + np.array(occ.shape[::-1])*res, res, occ)


def rectangle(center, normal, tangent, half_depth, half_width):
    return np.array([center + x*half_depth*normal + y*half_width*tangent
                     for x, y in [(-1,-1), (1,-1), (1,1), (-1,1)]])


def sweep_limit(grid, panel_corners, hinge, direction, occupied=None, max_angle=150., step=1.):
    """First blocked angle; margin covers angular discretization of the leaf tip."""
    offset = panel_corners - hinge
    for angle in np.arange(0., max_angle + step/2, step):
        a = math.radians(angle * direction)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        if grid.blocked(offset @ rot.T + hinge, occupied):
            return max(0., float(angle - step))
    return float(max_angle)


def _points(prim, cache):
    from pxr import Usd, UsdGeom
    clouds = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(p)
            x = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            if len(x):
                xf = np.asarray(cache.GetLocalToWorldTransform(p))
                clouds.append(x @ xf[:3,:3] + xf[3,:3])
    return np.concatenate(clouds) if clouds else np.empty((0,3))


def measure_door(stage, root_path):
    """Use exported hinge markers and leaf geometry; do not guess from world AABB."""
    from pxr import Gf, Usd, UsdGeom
    root = stage.GetPrimAtPath(root_path)
    inactive = []
    # Inactive descendants are composed only after their parents are enabled.
    while True:
        todo = [p for p in Usd.PrimRange(root, Usd.PrimAllPrimsPredicate) if not p.IsActive()]
        if not todo:
            break
        for p in todo:
            inactive.append(str(p.GetPath()))
            p.SetActive(True)
    try:
        cache = UsdGeom.XformCache()
        markers = [p for p in Usd.PrimRange(root) if p.GetName().startswith('physics_constraint_')]
        groups = [p for p in Usd.PrimRange(root) if re.fullmatch(r'group_\d+', p.GetName())]
        leaves = [p for p in groups if p.GetName() == 'group_0001']
        if len(markers) != 1 or len(leaves) != 1 or len(groups) != 2:
            raise ValueError('not_one_verified_leaf_and_hinge_marker')
        marker = markers[0]
        hinge = np.asarray(cache.GetLocalToWorldTransform(marker).Transform(Gf.Vec3d(0,0,0)))
        points = _points(leaves[0], cache)
        if not len(points):
            raise ValueError('missing_leaf_geometry')
        # Some exports bake the wall yaw into mesh vertices instead of Xforms.
        # Recover the thin horizontal direction from the physical leaf geometry.
        covariance=np.cov(points[:,:2].T)
        eigenvalues,eigenvectors=np.linalg.eigh(covariance)
        normal=eigenvectors[:,0]
        if eigenvalues[0] > .08*eigenvalues[1]:
            raise ValueError('leaf_is_not_a_thin_planar_door')
        if normal[0] < -1e-5 or (abs(normal[0])<=1e-5 and normal[1]<0): normal=-normal
        # A vertex PCA is biased by decorative tessellation and handles. Refine
        # to the dominant vertical face normal, weighted by actual surface area.
        from pxr import Usd, UsdGeom
        angles,weights,locations=[],[],[]
        for p in Usd.PrimRange(leaves[0]):
            if not p.IsA(UsdGeom.Mesh): continue
            tri=mesh_triangles(p,cache)
            cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            area=np.linalg.norm(cross,axis=1)
            selected=(area>1e-12)&(abs(cross[:,2])<.15*area)
            if not selected.any(): continue
            angles.append(np.arctan2(cross[selected,1],cross[selected,0])%math.pi)
            weights.append(area[selected]);locations.append(tri[selected].mean(1)[:,:2])
        if not angles: raise ValueError('no_dominant_vertical_leaf_faces')
        angle=np.concatenate(angles);weight=np.concatenate(weights);location=np.concatenate(locations)
        bins=np.floor(angle/math.pi*720).astype(int).clip(0,719)
        peak=(np.bincount(bins,weights=weight,minlength=720).argmax()+.5)*math.pi/720
        delta=.5*np.arctan2(np.sin(2*(angle-peak)),np.cos(2*(angle-peak)))
        selected=abs(delta)<math.radians(2)
        a=.5*math.atan2(np.sum(weight[selected]*np.sin(2*angle[selected])),np.sum(weight[selected]*np.cos(2*angle[selected])))
        normal=np.array([math.cos(a),math.sin(a)])
        projections=location[selected]@normal; weights_face=weight[selected]
        order=np.argsort(projections); cumulative=np.cumsum(weights_face[order]); cumulative/=cumulative[-1]
        faces=np.interp([.05,.95],cumulative,projections[order])
        measured_plane=float(faces.mean())
        if (hinge[:2]@normal-measured_plane)<-.001:
            normal=-normal;measured_plane=-measured_plane
        tangent = np.array([-normal[1], normal[0]])
        along = points[:,:2] @ tangent
        low, high = np.min(along), np.max(along)
        bottom, top = points[:,2].min(), points[:,2].max()
        if abs(float(bottom))>.05:
            raise ValueError('elevated_doorway_floor_not_supported')
        width, height = high-low, top-bottom
        if not (.72 <= width <= 1.25 and 1.75 <= height <= 2.6):
            raise ValueError('leaf_size_outside_single_robot_door_range')
        # Hinges should lie at a leaf edge, not in its middle (e.g. a different mechanism).
        hinge_t = float(hinge[:2] @ tangent)
        if min(abs(hinge_t-low), abs(hinge_t-high)) > .065:
            raise ValueError('hinge_marker_does_not_match_leaf_edge')
        plane = measured_plane
        center = tangent * ((low+high)/2) + normal*plane
        measured_center=center.copy()
        free_sign = 1. if hinge_t < (low+high)/2 else -1.
        # Fit the actual generated hinge (local X=.02, Y=-side*W/2),
        # rather than moving the original hinge to a guessed frame midpoint.
        center=hinge[:2]-.02*normal+free_sign*(width+.004)/2*tangent
        plane=float(center@normal)
        # Remove a small hinge-adjacent strip for the static wall penetration at the pin.
        near = hinge_t + free_sign*.045
        far = float(center@tangent)+free_sign*(width/2-.005)
        mid = tangent*((near+far)/2) + normal*plane
        corners = rectangle(mid, normal, tangent, .022, abs(far-near)/2)
        yaw = math.atan2(normal[1], normal[0])
        record = dict(source_prim=root_path, source_hinge_marker=str(marker.GetPath()),
                    center=[*center.tolist(),float(bottom)], measured_leaf_center_xy=measured_center.tolist(),
                    hinge_position=hinge.tolist(),hinge_axis_world=[0.,0.,1.],
                    normal_xy=normal.tolist(), tangent_xy=tangent.tolist(), yaw_rad=yaw,
                    leaf_width_m=float(width), leaf_height_m=float(height),
                    door_width_m=float(width+.004), door_height_m=float(height+.004),
                    hinge_side='left' if free_sign>0 else 'right',
                    panel_corners_xy=corners.tolist(),
                    hinge_face_offset_m=float((hinge[:2]-center)@normal),
                    source_group_paths=[str(p.GetPath()) for p in groups])
        from .dimensions import read_source_dimensions
        record.update(read_source_dimensions(stage,record))
        return record
    finally:
        for path in reversed(inactive):
            stage.GetPrimAtPath(path).SetActive(False)


def build_scene(scene_dir, output_dir, resolution=.02):
    from pxr import Usd, UsdGeom, UsdPhysics
    import cv2
    scene_dir, output_dir = Path(scene_dir), Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    usd = scene_dir/'start_result_navigation.usd'
    stage = Usd.Stage.Open(str(usd))
    stage.SetEditTarget(stage.GetSessionLayer())
    if UsdGeom.GetStageUpAxis(stage) != 'Z' or UsdGeom.GetStageMetersPerUnit(stage) != 1.:
        raise ValueError('requires_metre_z_up_scene')
    rooms_path = scene_dir/'rooms.json'
    if not rooms_path.exists():
        raise ValueError('missing_room_polygons')
    rooms = json.loads(rooms_path.read_text())
    xy = np.concatenate([np.asarray(r['polygon']) for r in rooms])
    grid = CollisionGrid(xy.min(0)-1.,xy.max(0)+1.,resolution)
    measurements, measurement_errors = {}, {}
    roots = set()
    for p in stage.TraverseAll():
        if re.fullmatch(r'door_\d+',p.GetName()):
            m = re.search(r'^(.*?/door_\d+)(?:/|$)',str(p.GetPath()))
            if m: roots.add(m[1])
    for path in sorted(roots):
        try: measurements[path] = measure_door(stage,path)
        except (ValueError,RuntimeError) as e: measurement_errors[path] = str(e)
    cache = UsdGeom.XformCache()
    high_layers = {p:np.zeros_like(grid.occupied) for p in measurements}
    door_roots = {}
    door_layers = {}
    approximation = set()
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        match = re.search(r'^(.*?/door_\d+)(?:/|$)',path)
        if match:
            door_roots[match[1]] = None
        if not prim.IsA(UsdGeom.Mesh):
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):
            owner = owner.GetParent()
        if not owner or not UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get():
            continue
        ap = UsdPhysics.MeshCollisionAPI(owner).GetApproximationAttr().Get() if owner.HasAPI(UsdPhysics.MeshCollisionAPI) else 'none'
        approximation.add(str(ap))
        triangles = mesh_triangles(prim,cache)
        if not len(triangles):
            continue
        canvas = None
        if match:
            canvas = door_layers.setdefault(match[1],np.zeros_like(grid.occupied))
        grid.paint(triangles,canvas=canvas)
        for key,record in measurements.items():
            if match and match[1] == key: continue
            hinge = np.asarray(record['hinge_position'])[:2]
            radius = record['door_width_m']+.15
            near = (triangles[:,:,:2].min(1) <= hinge+radius).all(1) & (triangles[:,:,:2].max(1) >= hinge-radius).all(1)
            high = triangles[near]
            if len(high): grid.paint(high,lower_z=1.60,upper_z=record['center'][2]+record['leaf_height_m']-.005,canvas=high_layers[key])
    # Include inactive outer assemblies as candidates, without activating the scene globally.
    for p in stage.TraverseAll():
        if re.fullmatch(r'door_\d+',p.GetName()):
            m = re.search(r'^(.*?/door_\d+)(?:/|$)',str(p.GetPath()))
            if m: door_roots[m[1]]=None
    base_obstacles = grid.occupied.copy()
    results, rejected = [], []
    for number,path in enumerate(sorted(door_roots)):
        try:
            if path in measurement_errors: raise ValueError(measurement_errors[path])
            record = measurements[path]
            obstacles = base_obstacles.copy()
            for key,layer in door_layers.items():
                if key != path: obstacles |= layer
            # Account for the 1 degree sweep sampling and a half grid diagonal.
            safety = .025
            padded = cv2.dilate(obstacles | high_layers[path],np.ones((3,3),np.uint8))
            corners = np.asarray(record['panel_corners_xy'])
            hinge = np.asarray(record['hinge_position'])[:2]
            limits = {str(sign):sweep_limit(grid,corners,hinge,sign,padded) for sign in (-1,1)}
            record['sweep_limits_deg']=limits
            # Existing asset export has no signed joint limits. Retain both measured
            # options, choose the hinge-face direction where source geometry permits.
            n = np.asarray(record['normal_xy'])
            radial = np.mean(corners,0)-hinge
            preferred = 1 if np.cross(radial,n)*record['hinge_face_offset_m'] >= 0 else -1
            minimum_angle = math.degrees(math.acos(max(-1.,1.-.68/record['leaf_width_m'])))
            # Room clearance cannot reverse the source door's opening direction.
            sign = preferred
            if limits[str(sign)] < minimum_angle+5.:
                raise ValueError('insufficient_environment_swing_clearance')
            maximum = limits[str(sign)]
            opening_direction = 'in' if sign == (1 if record['hinge_side']=='left' else -1) else 'out'
            record.update(id=f'{scene_dir.name}:door_{number:03d}', scene_id=scene_dir.name,
                          source_usd=str(usd), door_open_io=opening_direction,
                          opening_world_z_sign=sign,max_open_angle_deg=maximum,
                          goal_open_angle_deg=min(90.,maximum-3.),
                          minimum_pass_angle_deg=minimum_angle,
                          direction_evidence='source_hinge_face_geometry_inference',
                          environment_does_not_select_opening_sign=True,
                          direction_is_authored_joint_limit=False,
                          sweep_margin_m=safety,sweep_step_deg=1.,resolution_m=resolution)
            # Background mask is saved per selected doorway, with its old assembly removed.
            cache_path=output_dir/(record['id'].replace(':','_')+'.npz')
            grid.occupied=obstacles
            grid.save(cache_path)
            record['collision_grid']=str(cache_path)
            record['rooms']=rooms
            record['source_root_sha256']=hashlib.sha256(usd.read_bytes()).hexdigest()
            from gr00t.rl.vlnverse_doors.room_geometry import randomized_handle_sweep_limit
            handle_limit=randomized_handle_sweep_limit(record)
            record['panel_sweep_max_open_angle_deg']=record['max_open_angle_deg']
            record['random_handle_envelope_max_open_angle_deg']=handle_limit
            record['max_open_angle_deg']=min(record['max_open_angle_deg'],float(handle_limit))
            record['goal_open_angle_deg']=min(90.,record['max_open_angle_deg']-2.)
            if record['max_open_angle_deg']<minimum_angle+5.:
                raise ValueError('random_handle_envelope_has_insufficient_swing_clearance')
            record['collision_approximations']=sorted(approximation)
            results.append(record)
        except (ValueError,RuntimeError) as error:
            rejected.append(dict(scene_id=scene_dir.name,source_prim=path,reason=str(error)))
    return results,rejected
