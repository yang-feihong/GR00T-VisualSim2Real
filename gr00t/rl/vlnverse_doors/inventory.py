"""Lossless door-component inventory; recognition uncertainty never rejects assets."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from .dimensions import activate_descendants

SCHEMA='vlnverse_door_assets_inventory_v2'


def cloud_summary(points):
    low=points.min(0);high=points.max(0)
    covariance=np.cov(points[:,:2].T) if len(points)>1 else np.zeros((2,2))
    values,vectors=np.linalg.eigh(covariance);normal=vectors[:,0]
    if normal[0]<0 or (abs(normal[0])<1e-8 and normal[1]<0):normal=-normal
    tangent=np.array([-normal[1],normal[0]])
    oriented=points[:,:2]@np.stack([normal,tangent],1)
    return dict(world_bounds_m=[low.tolist(),high.tolist()],world_dimensions_m=(high-low).tolist(),
        principal_normal_xy=normal.tolist(),principal_tangent_xy=tangent.tolist(),
        principal_horizontal_bounds_m=[oriented.min(0).tolist(),oriented.max(0).tolist()],
        principal_horizontal_dimensions_m=np.ptp(oriented,axis=0).tolist(),
        horizontal_variances_m2=values.tolist(),point_count=len(points))


def inventory_asset(stage,scene_entry,door_entry,ordinal):
    from pxr import Usd,UsdGeom,UsdPhysics
    path=door_entry['path'];root=stage.GetPrimAtPath(path)
    identity=hashlib.sha256((scene_entry['scene']+':'+path).encode()).hexdigest()[:12]
    result=dict(asset_id=f"{scene_entry['scene']}:{identity}",scene_id=scene_entry['scene'],
        source_usd=scene_entry['source'],source_prim=path,source_atlas_label=f'D{ordinal}',
        source_atlas_page=scene_entry['page'],original_door_state=door_entry.get('state'),
        room_metadata_available=bool(scene_entry.get('rooms')),adaptation_status='awaiting_geometry_recipe',
        excluded=False,meshes=[],groups=[],hinge_markers=[],nonmesh_geometry=[])
    if not root:
        result.update(geometry_status='missing_source_prim',evidence=dict(requested_prim=path,available=False))
        return result
    changed=activate_descendants(stage,root)
    try:
        cache=UsdGeom.XformCache();groups={};whole=[]
        for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
            name=p.GetName();p_path=str(p.GetPath())
            if name.startswith('physics_constraint_'):
                xf=cache.GetLocalToWorldTransform(p)
                result['hinge_markers'].append(dict(path=p_path,world_position_m=list(xf.ExtractTranslation()),world_transform=np.asarray(xf).tolist()))
            if not p.IsA(UsdGeom.Mesh):
                if p.IsA(UsdGeom.Gprim):result['nonmesh_geometry'].append(dict(path=p_path,type=p.GetTypeName()))
                continue
            raw=UsdGeom.Mesh(p).GetPointsAttr().Get()
            if raw is None or not len(raw):continue
            points=np.asarray(raw,dtype=np.float64);xf=np.asarray(cache.GetLocalToWorldTransform(p));points=points@xf[:3,:3]+xf[3,:3]
            if not np.isfinite(points).all():
                result.setdefault('nonfinite_geometry',[]).append(p_path);continue
            ancestors=[];parent=p.GetParent()
            while parent and str(parent.GetPath())!=path:
                if re.fullmatch(r'group_\d+',parent.GetName()):ancestors.append(str(parent.GetPath()))
                parent=parent.GetParent()
            group=ancestors[-1] if ancestors else path
            owner=p
            while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):owner=owner.GetParent()
            summary=cloud_summary(points)
            summary.update(path=p_path,group=group,collision_enabled=bool(owner and UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get()),
                visibility=str(UsdGeom.Imageable(p).ComputeVisibility()),
                approximation=str(UsdPhysics.MeshCollisionAPI(owner).GetApproximationAttr().Get()) if owner and owner.HasAPI(UsdPhysics.MeshCollisionAPI) else None)
            result['meshes'].append(summary);groups.setdefault(group,[]).append(points);whole.append(points)
        for group,points in groups.items():
            summary=cloud_summary(np.concatenate(points));summary['path']=group;summary['mesh_count']=len(points);result['groups'].append(summary)
        if whole:
            result.update(cloud_summary(np.concatenate(whole)),geometry_status='mesh_geometry_available')
        else:
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],False,True).ComputeWorldBound(root).ComputeAlignedRange()
            result['geometry_status']='procedural_geometry_available' if result['nonmesh_geometry'] else 'no_composed_geometry'
            if not bounds.IsEmpty():result['nonmesh_bounds_m']=[list(bounds.GetMin()),list(bounds.GetMax())]
            result['evidence']=dict(composed_meshes=0,nonmesh_geometry_count=len(result['nonmesh_geometry']),
                unresolved_scene_references=scene_entry.get('unresolved_asset_references',[]),
                prim_stack_layers=sorted({str(s.layer.identifier) for s in root.GetPrimStack()}))
        return result
    finally:
        for changed_path in reversed(changed):stage.GetPrimAtPath(changed_path).SetActive(False)


def inventory_scenes(index_path,output,rank=0,workers=1):
    from pxr import Usd
    entries=json.loads(Path(index_path).read_text());output=Path(output);output.mkdir(parents=True,exist_ok=True)
    total=0
    for entry in entries[rank::workers]:
        destination=output/(entry['scene']+'.json')
        stage=Usd.Stage.Open(entry['source']);stage.SetEditTarget(stage.GetSessionLayer())
        records=[]
        for ordinal,door in enumerate(entry['doors'],1):
            try:record=inventory_asset(stage,entry,door,ordinal)
            except Exception as error:
                record=dict(scene_id=entry['scene'],source_usd=entry['source'],source_prim=door['path'],excluded=False,
                    geometry_status='inventory_error',adaptation_status='needs_inventory_fix',error_type=type(error).__name__,error=str(error))
            records.append(record)
        destination.write_text(json.dumps(dict(schema=SCHEMA,scene_id=entry['scene'],assets=records),indent=2)+'\n')
        total+=len(records);print(entry['scene'],'assets',len(records),'total',total,flush=True)
    return total
