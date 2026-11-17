"""Native source floor support, independent of the runtime fallback ground."""
import numpy as np


def support_hits(triangles,xy):
    triangles=np.asarray(triangles,dtype=float).reshape(-1,3,3)
    if not len(triangles):return np.empty(0,dtype=int)
    a=triangles[:,0];u=triangles[:,1]-a;v=triangles[:,2]-a
    q=np.asarray(xy)-a[:,:2]
    denominator=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    valid=np.abs(denominator)>1e-12
    first=np.zeros(len(a));second=np.zeros(len(a))
    first[valid]=(q[valid,0]*v[valid,1]-q[valid,1]*v[valid,0])/denominator[valid]
    second[valid]=(u[valid,0]*q[valid,1]-u[valid,1]*q[valid,0])/denominator[valid]
    return np.flatnonzero(valid&(first>=-1e-6)&(second>=-1e-6)&(first+second<=1+1e-6))


def native_ground_surfaces(stage,levels_m=(0.,),tolerance_m=.10):
    """Read active source geometry near floor level, keeping physics/render apart."""
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.scene.collision_grid import mesh_triangles
    cache=UsdGeom.XformCache();rows=[]
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):continue
        visible=UsdGeom.Imageable(prim).ComputeVisibility()!='invisible'
        purpose=str(UsdGeom.Imageable(prim).ComputePurpose())
        visible=visible and purpose in ('default','render')
        owner=prim
        while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):owner=owner.GetParent()
        physical=bool(owner and UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get())
        if not (visible or physical):continue
        raw=UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if raw is None or not len(raw):continue
        pts=np.asarray(raw,dtype=float);xf=np.asarray(cache.GetLocalToWorldTransform(prim))
        world_z=pts@xf[:3,2]+xf[3,2]
        levels=np.asarray(levels_m,dtype=float)
        if not len(levels):continue
        if not ((world_z.min()<=levels+tolerance_m)&(world_z.max()>=levels-tolerance_m)).any():continue
        triangles=mesh_triangles(prim,cache)
        normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        horizontal=np.abs(normals[:,2])>=.98*np.linalg.norm(normals,axis=-1)
        near=np.zeros(len(triangles),dtype=bool)
        for level in levels:
            near|=((triangles[:,:,2]>=level-tolerance_m)&(triangles[:,:,2]<=level+tolerance_m)).all(1)
        triangles=triangles[horizontal&near]
        if len(triangles):rows.append(dict(path=str(prim.GetPath()),physical=physical,visible=visible,triangles=triangles))
    return rows


def inspect_floor_patch(surfaces,center,half_width=.25):
    offsets=np.array([[0.,0.],[-half_width,-half_width],[-half_width,half_width],[half_width,-half_width],[half_width,half_width]])
    samples=[]
    for xy in np.asarray(center)+offsets:
        hits=[r for r in surfaces if len(support_hits(r['triangles'],xy))]
        samples.append(dict(xy_m=xy.tolist(),physical_source_meshes=[r['path'] for r in hits if r['physical']],
                            visible_source_meshes=[r['path'] for r in hits if r['visible']]))
    return dict(center_xy_m=list(center),half_width_m=half_width,samples=samples,
                all_samples_have_native_physics=all(bool(r['physical_source_meshes']) for r in samples),
                all_samples_have_native_render_geometry=all(bool(r['visible_source_meshes']) for r in samples))


def all_points_have_native_support(surfaces,points):
    """Equivalent physics/render coverage query with cached bounds and early exit."""
    for row in surfaces:
        if not len(row['triangles']):continue
        if '_support_xy_bounds' not in row:
            cloud=row['triangles'][:,:,:2].reshape(-1,2)
            low,high=cloud.min(0),cloud.max(0)
            pad=2e-6*np.maximum(1.,high-low)
            row['_support_xy_bounds']=(low-pad,high+pad)
    ordered=sorted((r for r in surfaces if len(r['triangles'])),
        key=lambda r:float(np.prod(r['_support_xy_bounds'][1]-r['_support_xy_bounds'][0])),reverse=True)
    for xy in np.asarray(points):
        physical=visible=False
        for row in ordered:
            low,high=row['_support_xy_bounds']
            if (xy<low).any() or (xy>high).any():continue
            if not len(support_hits(row['triangles'],xy)):continue
            physical|=row['physical'];visible|=row['visible']
            if physical and visible:break
        if not (physical and visible):return False
    return True
