"""Backing geometry for ground regions and room-side window sills.

Keep the established 9x9/5cm/6mm physical probe, restricting its source to the
semantic support group. Adjacent floor pieces may jointly support ground; a
cabinet cannot complete a window sill. Query raw source heights, never erode
the already qualified owner map a second time.
"""
import hashlib
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import warp as wp

SEMANTIC_SUPPORT_VERSION='semantic_group_support_probe_v1'


def window_domain_sha256(candidates):
    digest=hashlib.sha256()
    for candidate in sorted((c for c in candidates if c['relation']=='windowsill_on'),
                            key=lambda c:(c['anchor']['id'],c['room_id'])):
        digest.update((candidate['anchor']['id']+'|'+candidate['room_id']).encode())
        mask=np.asarray(candidate['mask'],bool)
        digest.update(np.asarray(mask.shape,dtype='<i8').tobytes())
        digest.update(np.packbits(mask,bitorder='little').tobytes())
    return digest.hexdigest()


def read_semantic_support(source,entities,support,owners,heights,grid,candidates,
                          *,device='cpu'):
    from pxr import Usd,UsdGeom,UsdPhysics
    from .collision_grid import oriented_mesh_triangles
    from gr00t.rl.simulator.isaacsim.collision_mesh import support_reader_fingerprint
    from .collision_semantics_refresh import _support_heights
    from .source_support_geometry import _source_probes
    from . import source_support_geometry as source_probe_module
    from . import collision_semantics_refresh as height_module
    source=Path(source);stage=Usd.Stage.Open(str(source));cache=UsdGeom.XformCache()
    by_id={e['id']:e for e in entities};geometry={}
    width=float(support.get('support_width_m',.05));tolerance=float(support.get('flatness_m',.006))
    # The source height field uses the same sampling lattice as the maintained
    # physical grid. The original qualification uses nine samples per axis.
    native_lattice=np.isclose(grid['step_m']*8,width,rtol=0,atol=1e-8)

    def mesh_for(assets):
        parts=[]
        for key in sorted(assets):
            if key not in geometry:
                seen=set();tri=[]
                for path in by_id[key]['source_primitives']:
                    root=stage.GetPrimAtPath(path)
                    if not root:
                        raise ValueError('Missing semantic support source: '+path)
                    for prim in Usd.PrimRange(root):
                        name=str(prim.GetPath())
                        if name in seen or not prim.IsA(UsdGeom.Mesh):
                            continue
                        seen.add(name)
                        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                            continue
                        t=oriented_mesh_triangles(prim,cache)
                        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
                        up=(n[:,2]>.97*np.linalg.norm(n,axis=1))
                        up&=(t[:,:,2].max(1)>=-.2)&(t[:,:,2].min(1)<=1.35)
                        tri.append(t[up].astype(np.float32))
                geometry[key]=np.concatenate(tri) if tri else np.empty((0,3,3),np.float32)
            if len(geometry[key]):
                parts.append(geometry[key])
        if not parts:
            return None,0
        t=np.concatenate(parts)
        return wp.Mesh(points=wp.array(t.reshape(-1,3),dtype=wp.vec3,device=device),
            indices=wp.array(np.arange(len(t)*3,dtype=np.int32),dtype=wp.int32,device=device)),len(t)

    floor_assets={e['id'] for e in entities if e['raw_class']=='floor'}
    floor_ids=[o['owner_id'] for o in support['objects'] if o['raw_class']=='floor']
    floor_candidates=np.isin(owners,floor_ids)&(owners>=0)&(heights>=-.02)&(heights<.12)
    floor=np.zeros_like(owners,bool);floor_mesh,triangles=mesh_for(floor_assets)
    if floor_mesh is not None and floor_candidates.any() and native_lattice:
        size=int(owners.size);z=wp.empty(size,dtype=float,device=device)
        hit=wp.empty(size,dtype=int,device=device)
        wp.launch(_support_heights,dim=size,inputs=[floor_mesh.id,grid['shape'][1],
            float(grid['x0']),float(grid['y0']),float(grid['step_m']),z,hit],device=device)
        z=z.numpy().reshape(owners.shape);valid=hit.numpy().reshape(owners.shape)>=0
        lower=ndi.minimum_filter(np.where(valid,z,-np.inf),size=9,mode='constant',cval=-np.inf)
        upper=ndi.maximum_filter(np.where(valid,z,np.inf),size=9,mode='constant',cval=np.inf)
        floor=floor_candidates&(upper-heights<tolerance)&(heights-lower<tolerance)
    elif floor_mesh is not None and floor_candidates.any():
        # Coarser diagnostic grids still use a physical 5cm probe, rather than
        # scaling the probe to nine cells of that different lattice.
        y,x=np.nonzero(floor_candidates)
        centers=np.column_stack((grid['x0']+x*grid['step_m'],
            grid['y0']+y*grid['step_m'],heights[y,x])).astype(np.float32)
        accepted=wp.empty(len(y),dtype=int,device=device)
        wp.launch(_source_probes,dim=len(y),inputs=[floor_mesh.id,
            wp.array(centers,dtype=wp.vec3,device=device),width,tolerance,accepted],device=device)
        floor[y,x]=accepted.numpy().astype(bool)
    records=[dict(group='floor',allowed_assets=sorted(floor_assets),
        scene_qualified_centers=int(floor_candidates.sum()),source_backed_centers=int(floor.sum()),
        upward_collision_triangles=triangles)]
    structural={e['id'] for e in entities if e['raw_class'] in ('wall','windowsill','window_sill')}
    groups={};window_masks={}
    for candidate in candidates:
        if candidate['relation']=='windowsill_on':
            key=candidate['anchor']['id']
            groups.setdefault(key,np.zeros_like(owners,bool))[:]|=candidate['mask']
    for key,mask in sorted(groups.items()):
        assets=structural|{key};mesh,triangles=mesh_for(assets);y,x=np.nonzero(mask)
        result=np.zeros_like(owners,bool)
        if mesh is not None and len(y):
            centers=np.column_stack((grid['x0']+x*grid['step_m'],
                grid['y0']+y*grid['step_m'],heights[y,x])).astype(np.float32)
            accepted=wp.empty(len(y),dtype=int,device=device)
            wp.launch(_source_probes,dim=len(y),inputs=[mesh.id,
                wp.array(centers,dtype=wp.vec3,device=device),width,tolerance,accepted],device=device)
            result[y,x]=accepted.numpy().astype(bool)
        window_masks[key]=result
        records.append(dict(group=key,allowed_assets=sorted(assets),
            scene_qualified_centers=int(mask.sum()),source_backed_centers=int(result.sum()),
            upward_collision_triangles=triangles))
    return floor,window_masks,dict(version=SEMANTIC_SUPPORT_VERSION,
        geometry_reader_sha256=support_reader_fingerprint(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probe_algorithm_sha256=hashlib.sha256(Path(source_probe_module.__file__).read_bytes()).hexdigest(),
        raw_height_algorithm_sha256=hashlib.sha256(Path(height_module.__file__).read_bytes()).hexdigest(),
        window_domain_sha256=window_domain_sha256(candidates),support_width_m=width,
        flatness_m=tolerance,probe_shape=[9,9],groups=records)
