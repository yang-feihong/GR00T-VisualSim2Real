"""Check that furniture support probes are backed by that source asset.

A flat scene-wide probe may straddle a furniture foot and the floor. Such a
probe supports an object physically, but does not define a furniture-top region.
Keep the existing 9x9, 5 cm, 6 mm probe, querying only the named source's actual
enabled collision triangles. This is offline asset processing, not runtime reset.
"""
import hashlib
from pathlib import Path
import numpy as np
import warp as wp

SOURCE_SUPPORT_VERSION='source_backed_support_probe_v1'


@wp.kernel
def _source_probes(mesh: wp.uint64, centers: wp.array(dtype=wp.vec3),
                   width: float, tolerance: float, accepted: wp.array(dtype=int)):
    i=wp.tid()
    accepted[i]=0
    center=centers[i]
    for y in range(9):
        for x in range(9):
            origin=wp.vec3(center[0]+float(x-4)*width/8.0,
                           center[1]+float(y-4)*width/8.0,1.35)
            query=wp.mesh_query_ray(mesh,origin,wp.vec3(0.0,0.0,-1.0),1.55)
            if not query.result:
                return
            if query.normal[2]<=.97 or wp.abs(1.35-query.t-center[2])>=tolerance:
                return
    accepted[i]=1


def read_source_support(source, entities, support, owners, heights, x0, y0, step,
                        *, device='cpu'):
    """Return source-backed eligibility for furniture centers, plus provenance.

    Do not erode the already qualified owner grid: that would apply the support
    margin twice and would also confuse source ownership with occlusion.
    """
    from pxr import Usd,UsdGeom,UsdPhysics
    from .base_support_semantics import REFERENCE_CLASSES
    from .collision_grid import oriented_mesh_triangles
    from gr00t.rl.simulator.isaacsim.collision_mesh import support_reader_fingerprint
    source=Path(source);stage=Usd.Stage.Open(str(source))
    cache=UsdGeom.XformCache();by_id={e['id']:e for e in entities}
    result=np.zeros_like(owners,dtype=bool);records=[]
    width=float(support.get('support_width_m',.05))
    tolerance=float(support.get('flatness_m',.006))
    for obj in support['objects']:
        if obj['raw_class'] not in REFERENCE_CLASSES:
            continue
        y,x=np.nonzero(owners==obj['owner_id'])
        if not len(y):
            continue
        entity=by_id[obj['asset']];seen=set();parts=[]
        for path in entity['source_primitives']:
            root=stage.GetPrimAtPath(path)
            if not root:
                raise ValueError('Missing source support primitive: '+path)
            for prim in Usd.PrimRange(root):
                name=str(prim.GetPath())
                if name in seen or not prim.IsA(UsdGeom.Mesh):
                    continue
                seen.add(name)
                if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    continue
                triangles=oriented_mesh_triangles(prim,cache)
                normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
                up=(normal[:,2]>.97*np.linalg.norm(normal,axis=1))
                up&=(triangles[:,:,2].max(1)>=-.2)&(triangles[:,:,2].min(1)<=1.35)
                parts.append(triangles[up])
        triangles=np.concatenate(parts).astype(np.float32) if parts else np.empty((0,3,3),np.float32)
        if len(triangles):
            mesh=wp.Mesh(points=wp.array(triangles.reshape(-1,3),dtype=wp.vec3,device=device),
                indices=wp.array(np.arange(len(triangles)*3,dtype=np.int32),dtype=wp.int32,device=device))
            centers=np.column_stack((x0+x*step,y0+y*step,heights[y,x])).astype(np.float32)
            accepted=wp.empty(len(y),dtype=int,device=device)
            wp.launch(_source_probes,dim=len(y),inputs=[mesh.id,
                wp.array(centers,dtype=wp.vec3,device=device),width,tolerance,accepted],device=device)
            result[y,x]=accepted.numpy().astype(bool)
        records.append(dict(asset=obj['asset'],scene_qualified_centers=len(y),
            source_backed_centers=int(result[y,x].sum()),upward_collision_triangles=len(triangles)))
    return result,dict(version=SOURCE_SUPPORT_VERSION,
        geometry_reader_sha256=support_reader_fingerprint(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        support_width_m=width,flatness_m=tolerance,probe_shape=[9,9],assets=records)
