"""Exact source collision triangles around each door's complete swing envelope.

This is geometry, never a spawn/approach library. Original triangles are kept
whole; selection is conservative by triangle AABB and excludes only the door
being replaced. No furniture, wall or native floor within the envelope is lost.
"""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict


def build_scene(task):
    import numpy as np
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.scene.collision_grid import mesh_triangles
    from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path
    scene,entries,output=task;output=Path(output)/scene;output.mkdir(parents=True,exist_ok=True)
    records=[json.loads(Path(e['result_path']).read_text()) for e in entries]
    original_source=records[0]['source_structure']['source_usd']
    source=str(resolved_vlnverse_scene_path(original_source));stage=Usd.Stage.Open(source);cache=UsdGeom.XformCache();parts=[]
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):continue
        collider=prim
        while collider and not collider.HasAPI(UsdPhysics.CollisionAPI):collider=collider.GetParent()
        if not collider or UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False:continue
        triangles=mesh_triangles(prim,cache)
        if len(triangles):parts.append((str(prim.GetPath()),triangles,triangles.min(1),triangles.max(1)))
    rows=[]
    for record in records:
        own=record['source_prim'];saved=json.loads(Path(record['source_checkpoint']).read_text());door=Usd.Stage.Open(saved['geometry_usd']);dc=UsdGeom.XformCache();moving=[]
        for row in saved['meshes']:
            if row['role']=='moving_leaf_including_hardware':moving.append(mesh_triangles(door.GetPrimAtPath(row['destination_prim']),dc).reshape(-1,3))
        points=np.concatenate(moving);hinge=next(h['world_position_m'] for h in saved['hinge_markers'] if h['path']==record['source_structure']['hinge_marker']);hinge=np.asarray(hinge);radius=float(np.linalg.norm(points[:,:2]-hinge[:2],axis=1).max())+.10
        low=np.r_[hinge[:2]-radius,points[:,2].min()-.10];high=np.r_[hinge[:2]+radius,points[:,2].max()+.10];selected=[];paths=[]
        for path,triangles,lo,hi in parts:
            if path==own or path.startswith(own+'/'):continue
            mask=np.all(hi>=low,axis=1)&np.all(lo<=high,axis=1)
            if mask.any():selected.append(triangles[mask]);paths.append(dict(source_prim=path,triangles=int(mask.sum())))
        triangles=np.concatenate(selected).astype(np.float32) if selected else np.empty((0,3,3),dtype=np.float32);name=record['asset_id'].split(':')[1];dest=output/(name+'.npz');np.savez_compressed(dest,triangles=triangles,hinge_world_m=hinge,envelope_low_m=low,envelope_high_m=high)
        meta=dict(asset_id=record['asset_id'],source_usd=source,original_source_usd=original_source,mandatory_scene_corrections=True,excluded_original_door=own,source_collision_meshes=paths,triangle_count=len(triangles),context_npz=str(dest),selection='whole_triangle_AABB_intersection_with_full_circular_swing_envelope_plus_10cm',source_surfaces_changed=False,context_sha256=hashlib.sha256(dest.read_bytes()).hexdigest());(output/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n');rows.append(dict(asset_id=record['asset_id'],context_npz=str(dest),triangle_count=len(triangles)))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);groups=defaultdict(list)
    for e in json.loads((a.candidates/'summary.json').read_text())['results']:groups[e['scene_id']].append(e)
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(build_scene,(scene,entries,str(a.output))) for scene,entries in groups.items()]):
            results.extend(f.result());(a.output/'progress.json').write_text(json.dumps(dict(completed=len(results),target=sum(map(len,groups.values()))))+'\n');print('CONTEXTS',len(results),flush=True)
    (a.output/'summary.json').write_text(json.dumps(dict(target=len(results),completed=len(results),source_scene_count=len(groups),results=results),indent=2)+'\n')


if __name__=='__main__':main()
