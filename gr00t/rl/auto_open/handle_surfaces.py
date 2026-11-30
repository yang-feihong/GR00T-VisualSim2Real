"""Asset adapters for one robot-facing grasp target, excluding the axle.

Task code consumes the same surface paths for contact and obstacle exclusion.
CAD roles and analytic asset names are decoded only at this boundary.
"""
import hashlib
import math
import numpy as np


def selected_handle_surface_paths(stage, door_path, robot_side, primary_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.vlnverse_doors.native_measurements import native_handle_measurements
    from gr00t.rl.robot_control.collider_shapes import collider_local_corners

    native = native_handle_measurements(stage, door_path, robot_side)
    if native is not None:
        from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes
        # Semantic roles remain on the visible source CAD. Its physical
        # collision surface may instead be an enabled descendant (e.g. an
        # offline simplified replacement). Contact queries and obstacle
        # exclusion must use the same currently enabled surfaces.
        selected = []
        for path in native['source_mesh_paths']:
            surfaces = tuple(enabled_collision_meshes(stage, root=stage.GetPrimAtPath(path)))
            if not surfaces:
                raise ValueError('selected_handle_has_no_enabled_surface:' + path)
            selected.extend(str(prim.GetPath()) for prim in surfaces)
        return tuple(dict.fromkeys(selected))
    if not primary_path:
        return ()
    primary = stage.GetPrimAtPath(primary_path)
    if not primary or not primary.IsValid():
        raise ValueError('missing_selected_handle_surface:' + primary_path)
    body = primary.GetParent()
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(body).GetInverse()
    sign = 1. if robot_side == 'positive_x' else -1.
    selected = []
    for prim in Usd.PrimRange(body):
        # The analytic asset's axle is an obstacle, regardless of its shape.
        if prim.GetName() == 'axle' or not prim.IsA(UsdGeom.Gprim):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        points = collider_local_corners(prim)
        center = points.mean(0) @ matrix[:3, :3] + matrix[3, :3]
        if center[0] * sign > 0:
            selected.append(str(prim.GetPath()))
    if primary_path not in selected:
        raise ValueError('selected_handle_has_no_enabled_surface:' + primary_path)
    return tuple(selected)


def read_handle_surfaces(stage, paths, relative_to, *, sample_cache=None):
    """Return sampled surfaces and triangles, without convexifying their union."""
    from pxr import UsdGeom
    from scipy.spatial import ConvexHull
    from gr00t.rl.scene.collision_grid import mesh_triangles

    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(relative_to)).GetInverse()
    clouds, surfaces = [], []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsA(UsdGeom.Mesh):
            matrix = np.asarray(inverse)
            triangles = mesh_triangles(prim, cache)
            triangles = triangles @ matrix[:3, :3] + matrix[3, :3]
            key = hashlib.sha256(triangles.tobytes()).digest()
            if sample_cache is None:
                cloud = sample_triangles(triangles)
            else:
                if key not in sample_cache:
                    sample_cache[key] = sample_triangles(triangles)
                cloud = sample_cache[key]
        elif prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Cylinder):
            shape = (UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule)
                     else UsdGeom.Cylinder(prim))
            half = float(shape.GetHeightAttr().Get()) / 2
            axis = 'XYZ'.index(str(shape.GetAxisAttr().Get()))
            points = capsule_surface(float(shape.GetRadiusAttr().Get()),
                                     half, axis)
            if prim.IsA(UsdGeom.Cylinder):
                # Reuse the surface sampler: flatten its hemispheres into
                # concentric samples on the two authored flat end caps.
                points[:, axis] = np.clip(points[:, axis], -half, half)
                points = np.unique(points, axis=0)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
            cloud = points @ matrix[:3, :3] + matrix[3, :3]
            hull = ConvexHull(cloud)
            triangles = cloud[hull.simplices].copy()
            normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
            flip = (normals * hull.equations[:, :3]).sum(-1) < 0
            triangles[flip] = triangles[flip][:, [0, 2, 1]]
        else:
            raise ValueError('unsupported_handle_surface:' + path)
        clouds.append(cloud)
        surfaces.append(triangles)
    if not clouds:
        raise ValueError('empty_selected_handle_surfaces')
    return np.concatenate(clouds), np.concatenate(surfaces)


def sample_triangles(triangles,spacing=.002):
    """Cover faces as well as vertices; retain actual surface positions."""
    points=[]
    for a,b,c in np.asarray(triangles):
        subdivisions=max(1,int(math.ceil(max(np.linalg.norm(b-a),np.linalg.norm(c-a),np.linalg.norm(c-b))/spacing)))
        i,j=np.triu_indices(subdivisions+1)
        u=i/subdivisions;v=(j-i)/subdivisions
        points.append(a+u[:,None]*(b-a)+v[:,None]*(c-a))
    points=np.concatenate(points)
    _,index=np.unique(np.floor(points/(spacing/2)).astype(np.int64),axis=0,return_index=True)
    return points[np.sort(index)].astype(np.float32)


def capsule_surface(radius, half_length, axis, spacing=.002):
    """Sample the cylinder and both hemispherical ends in capsule coordinates."""
    other=[i for i in range(3) if i!=axis]
    theta=np.linspace(0,2*np.pi,max(16,int(math.ceil(2*np.pi*radius/spacing))),endpoint=False)
    rings=[(axial,radius) for axial in np.linspace(-half_length,half_length,
           max(2,int(math.ceil(2*half_length/spacing))+1))]
    phi=np.linspace(0,np.pi/2,max(2,int(math.ceil(np.pi*radius/(2*spacing)))+1))[1:]
    rings += [(sign*(half_length+radius*np.sin(angle)),radius*np.cos(angle))
              for sign in (-1,1) for angle in phi]
    points=[]
    for axial,radial in rings:
        ring=np.zeros((len(theta),3));ring[:,axis]=axial
        ring[:,other[0]]=radial*np.cos(theta);ring[:,other[1]]=radial*np.sin(theta)
        points.append(ring)
    return np.concatenate(points)
