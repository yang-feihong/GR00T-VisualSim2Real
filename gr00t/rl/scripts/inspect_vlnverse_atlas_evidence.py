"""Offline room-side evidence for every original door; never changes runtime rules."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter


def measure_asset(asset,scope):
    import numpy as np
    group=scope.get('leaf_group')
    meshes=[m for m in asset.get('meshes',[]) if not group or m.get('group')==group]
    if not meshes:return None
    def score(m):
        dimensions=m['world_dimensions_m']
        return dimensions[2]*max(dimensions[:2])
    panel=max(meshes,key=score)
    low,high=np.asarray(panel['world_bounds_m'])
    normal=np.asarray(panel['principal_normal_xy']);normal/=np.linalg.norm(normal)
    tangent=np.array([-normal[1],normal[0]])
    return dict(center=((low+high)/2).tolist(),normal=normal.tolist(),tangent=tangent.tolist(),
                floor_level=float(min(m['world_bounds_m'][0][2] for m in meshes)),width=float(max(panel['principal_horizontal_dimensions_m'])),
                evidence_mesh=panel['path'])


def inspect_scene(item):
    import numpy as np
    import cv2
    from pxr import Usd,UsdGeom,UsdPhysics
    from shapely.geometry import Polygon,Point,box as shapely_box
    from shapely.strtree import STRtree
    from gr00t.rl.vlnverse_doors.ground_support import native_ground_surfaces,support_hits
    from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
    from gr00t.rl.vlnverse_doors.frame_sweep import horizontal_segments
    path,root,out,scopes=item;root=Path(root);out=Path(out)
    inventory=json.loads(Path(path).read_text());scene=inventory['scene_id'];assets=inventory['assets']
    previous_path=root/'batch_interior_evidence'/(scene+'.json')
    previous={r['asset_id']:r for r in json.loads(previous_path.read_text())['assets']} if previous_path.exists() else {}
    measures={a['asset_id']:measure_asset(a,scopes[a['asset_id']]) for a in assets}
    if not assets:
        result=dict(scene=scene,assets=[],rooms=[],geometry_regions=[])
        (out/(scene+'.json')).write_text(json.dumps(result,indent=2)+'\n');return dict(scene=scene,assets=0)
    source=Path(assets[0]['source_usd']);stage=Usd.Stage.Open(str(source));cache=UsdGeom.XformCache()
    levels=sorted({round(m['floor_level']/.05)*.05 for m in measures.values() if m})
    floors=native_ground_surfaces(stage,levels)
    rooms_path=source.parent/'rooms.json'
    rooms=json.loads(rooms_path.read_text()) if rooms_path.exists() else []
    if isinstance(rooms,dict):rooms=rooms.get('rooms',[])
    polygons=[Polygon(r['polygon']).buffer(0) for r in rooms]
    ceilings=[];wall_parts=[]
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):continue
        name=str(prim.GetPath()).lower()
        is_ceiling='/ceiling/' in name or '/roof/' in name
        is_wall='/wall/' in name or '/window_' in name or '/window/' in name
        if not (is_ceiling or is_wall):continue
        if is_ceiling and UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
        owner=prim
        while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):owner=owner.GetParent()
        physical=bool(owner and UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get())
        if is_wall and not physical:continue
        triangles=mesh_triangles(prim,cache)
        if is_ceiling and len(triangles):
            n=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            triangles=triangles[np.abs(n[:,2])>=.98*np.linalg.norm(n,axis=-1)]
            if len(triangles):ceilings.append(dict(path=str(prim.GetPath()),triangles=triangles))
        elif len(triangles):wall_parts.append(triangles)
    # Room-scale raster bounds come from architectural walls/ceilings. Source
    # floor groups can also contain detached props parked kilometres away;
    # those must not coarsen every room into multi-metre raster cells.
    architecture=wall_parts+[r['triangles'] for r in ceilings]
    cloud=np.concatenate([t.reshape(-1,3) for t in architecture]) if architecture else (np.concatenate([r['triangles'].reshape(-1,3) for r in floors]) if floors else np.asarray([[0.,0.,0.],[1.,1.,0.]]))
    lower=cloud[:,:2].min(0)-.3;upper=cloud[:,:2].max(0)+.3
    resolution=max(.03,float((upper-lower).max()/2000))
    size=np.ceil((upper-lower)/resolution).astype(int)+1
    def pixels(xy):return np.rint((np.asarray(xy)-lower)/resolution).astype(np.int32)
    wall_hull=Polygon(cv2.convexHull(np.concatenate(wall_parts).reshape(-1,3)[:,:2].astype(np.float32))[:,0]).boundary if wall_parts else None
    regions={};region_rows=[];enclosures={};enclosure_rows=[]
    for level in levels:
        physics=np.zeros((size[1],size[0]),np.uint8);visible=physics.copy();roof=physics.copy();walls=physics.copy()
        for f in floors:
            ts=f['triangles'];ts=ts[np.abs(ts[:,:,2].mean(1)-level)<=.10]
            for tri in ts:
                if f['physical']:cv2.fillConvexPoly(physics,pixels(tri[:,:2]),1)
                if f['visible']:cv2.fillConvexPoly(visible,pixels(tri[:,:2]),1)
        for f in ceilings:
            ts=f['triangles'];ts=ts[(ts[:,:,2].min(1)>level+1.6)&(ts[:,:,2].max(1)<level+4.5)]
            for tri in ts:cv2.fillConvexPoly(roof,pixels(tri[:,:2]),1)
        for triangles in wall_parts:
            for segment in horizontal_segments(triangles,level+1.):cv2.line(walls,tuple(pixels(segment[0])),tuple(pixels(segment[1])),1,2)
        native_wall_mask=walls.copy()
        # All portals are closed only for offline region identification. This
        # is not a robot initialization or route rule.
        for asset in assets:
            m=measures[asset['asset_id']]
            if m is None or abs(m['floor_level']-level)>.15:continue
            center=np.asarray(m['center'])[:2];n=np.asarray(m['normal']);t=np.asarray(m['tangent'])
            bounds=asset.get('world_bounds_m')
            width=m['width']
            if bounds:
                lo,hi=np.asarray(bounds)[:,:2];corners=np.array([[lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]]);width=max(width,float(np.ptp(corners@t)))
            if bounds:
                nlo,nhi=float((corners@n).min())-.03,float((corners@n).max())+.03
                tlo,thi=float((corners@t).min())-.03,float((corners@t).max())+.03
                box=np.array([x*n+y*t for x,y in ((nlo,tlo),(nlo,thi),(nhi,thi),(nhi,tlo))])
            else:
                box=np.array([center+x*.13*n+y*(width/2+.08)*t for x,y in ((-1,-1),(-1,1),(1,1),(1,-1))])
            cv2.fillConvexPoly(walls,pixels(box),1)
        enclosed_count,enclosed_labels,enclosed_stats,enclosed_centers=cv2.connectedComponentsWithStats((1-walls).astype(np.uint8),8)
        border=set(np.unique(np.concatenate([enclosed_labels[0],enclosed_labels[-1],enclosed_labels[:,0],enclosed_labels[:,-1]])).tolist())
        inner={i for i in range(1,enclosed_count) if i not in border and enclosed_stats[i,cv2.CC_STAT_AREA]*resolution**2>=.8}
        names={}
        for i in sorted(inner):
            key=f'B{len(enclosure_rows)+1}';names[i]=key
            contours,_=cv2.findContours((enclosed_labels==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contour=max(contours,key=cv2.contourArea)[:,0]*resolution+lower
            enclosure_rows.append(dict(id=key,level_m=level,center_xy=(enclosed_centers[i]*resolution+lower).tolist(),outline_xy=contour.tolist()))
        enclosures[level]=(enclosed_labels,border,names)
        mask=((physics&visible&roof)&(1-walls)).astype(np.uint8)
        count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
        valid={i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]*resolution**2>=.8}
        level_regions={}
        for i in valid:
            key=f'G{len(region_rows)+1}'
            level_regions[i]=key
            contours,_=cv2.findContours((labels==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contour=max(contours,key=cv2.contourArea)[:,0]*resolution+lower
            region_rows.append(dict(id=key,level_m=level,area_m2=float(stats[i,cv2.CC_STAT_AREA]*resolution**2),center_xy=(centroids[i]*resolution+lower).tolist(),outline_xy=contour.tolist()))
        regions[level]=(labels,level_regions,native_wall_mask)
    def floor_query(surfaces):
        bounds=[(f['triangles'][:,:,:2].min((0,1)),f['triangles'][:,:,:2].max((0,1))) for f in surfaces]
        tree=STRtree([shapely_box(*(list(lo)+list(hi))) for lo,hi in bounds])
        def patch(center):
            physical=[];visible=[];okay_p=True;okay_v=True
            for xy in np.asarray(center)+np.array([[0.,0.],[-.10,-.10],[-.10,.10],[.10,-.10],[.10,.10]]):
                p=v=False
                for index in tree.query(Point(*xy)):
                    f=surfaces[int(index)]
                    if not len(support_hits(f['triangles'],xy)):continue
                    if f['physical']:physical.append(f['path']);p=True
                    if f['visible']:visible.append(f['path']);v=True
                    if p and v:break
                okay_p &= p;okay_v &= v
            return dict(center_xy_m=np.asarray(center).tolist(),half_width_m=.10,
                all_samples_have_native_physics=okay_p,all_samples_have_native_render_geometry=okay_v,
                physical_source_meshes=sorted(set(physical)),visible_source_meshes=sorted(set(visible)))
        return patch
    floor_queries={}
    rows=[]
    outdoor_words=('balcony','terrace','outdoor','garden','courtyard')
    for asset in assets:
        key=asset['asset_id'];scope=scopes[key];m=measures[key];old=previous.get(key,{})
        row=dict(asset_id=key,source_prim=asset['source_prim'],label=asset['source_atlas_label'],scope=scope['scope_status'],
                 leaf_count=scope.get('leaf_count'),hinges=asset.get('hinge_markers',[]),measurement=m,
                 prior_classification=old.get('classification'),classification='uncertain',classification_basis='insufficient_evidence',sides={})
        if m:
            level=min(levels,key=lambda x:abs(x-m['floor_level']));labels,region_names,native_wall_mask=regions[level]
            selected=[dict(f,triangles=f['triangles'][np.abs(f['triangles'][:,:,2].mean(1)-m['floor_level'])<=.10]) for f in floors]
            selected=[f for f in selected if len(f['triangles'])]
            if level not in floor_queries:floor_queries[level]=floor_query(selected)
            query_floor=floor_queries[level]
            center=np.asarray(m['center'])[:2];normal=np.asarray(m['normal']);tangent=np.asarray(m['tangent'])
            for sign in (-1,1):
                samples=[]
                for distance in (.25,.4,.6,.85,1.1):
                    for shift in (0.,-.15,.15):
                        point=center+sign*distance*normal+shift*tangent
                        patch=query_floor(point)
                        begin,end=pixels(center),pixels(point)
                        ray_low=np.minimum(begin,end)-1;ray_high=np.maximum(begin,end)+1
                        if (ray_low<0).any() or ray_high[0]>=size[0] or ray_high[1]>=size[1]:
                            patch['no_intervening_native_wall']=False
                        else:
                            roi=native_wall_mask[ray_low[1]:ray_high[1]+1,ray_low[0]:ray_high[0]+1]
                            ray=np.zeros_like(roi)
                            cv2.line(ray,tuple(begin-ray_low),tuple(end-ray_low),1,3)
                            patch['no_intervening_native_wall']=not bool((ray&roi).any())
                        patch['distance_m']=distance;patch['tangent_shift_m']=shift
                        patch['rooms']=[dict(id=f'R{i+1}',type=rooms[i].get('room_type','unknown')) for i,p in enumerate(polygons) if p.covers(Point(*point))]
                        pixel=pixels(point);region=None
                        if (pixel>=0).all() and pixel[0]<size[0] and pixel[1]<size[1]:region=region_names.get(int(labels[pixel[1],pixel[0]]))
                        enclosure_labels,border_ids,enclosure_names=enclosures[level]
                        enclosure_id=int(enclosure_labels[pixel[1],pixel[0]]) if (pixel>=0).all() and pixel[0]<size[0] and pixel[1]<size[1] else -1
                        patch['building_region']=enclosure_names.get(enclosure_id)
                        patch['outside_building_enclosure']=enclosure_id in border_ids
                        patch['geometry_region']=region
                        patch['has_native_ceiling']=region is not None
                        samples.append(patch)
                row['sides'][str(sign)]=samples
            good={s:[p for p in ps if p['all_samples_have_native_physics'] and p['all_samples_have_native_render_geometry'] and p['no_intervening_native_wall']] for s,ps in row['sides'].items()}
            pairs=[(a,b) for a in good['-1'] for b in good['1']]
            named=next(((a,b) for a,b in pairs if any(x['id']!=y['id'] and not any(w in x['type'].lower() or w in y['type'].lower() for w in outdoor_words) for x in a['rooms'] for y in b['rooms'])),None)
            geometric=next(((a,b) for a,b in pairs if a['geometry_region'] and b['geometry_region'] and a['geometry_region']!=b['geometry_region']),None)
            outdoor=any(any(w in r['type'].lower() for w in outdoor_words) for ps in good.values() for p in ps for r in p['rooms'])
            old_outdoor_semantics=any(any(w in r['type'].lower() for w in outdoor_words) for ps in old.get('sides',{}).values() for p in ps for r in p.get('rooms',[]))
            if outdoor or old_outdoor_semantics:
                row.update(classification='exterior',classification_basis='outdoor_room_metadata')
            elif named:
                row.update(classification='interior_metadata',classification_basis='distinct_named_room_polygons_and_native_floor',selected_sides={'-1':named[0],'1':named[1]})
            elif old.get('classification')=='interior':
                row.update(classification='interior_metadata',classification_basis='prior_distinct_room_and_native_floor_evidence',prior_evidence=old)
            elif geometric:
                row.update(classification='interior_geometry_inferred',classification_basis='distinct_closed_portal_floor_wall_ceiling_regions',selected_sides={'-1':geometric[0],'1':geometric[1]})
            elif all(good.values()):row['classification_basis']='native_floor_both_sides_but_distinct_indoor_rooms_unproven'
            elif not any(good.values()):row['classification_basis']='native_floor_support_unproven_on_both_sides'
            else:row['classification_basis']='native_floor_support_unproven_on_one_side'
            # Indoor/outdoor is building enclosure topology. Floor/ceiling
            # support remains a separate task-readiness measurement.
            near={sign:[p for p in samples if p['distance_m']<=.6 and p['tangent_shift_m']==0. and p['no_intervening_native_wall']]
                  for sign,samples in row['sides'].items()}
            pairs=[(a,b) for a in near['-1'] for b in near['1']]
            boundary=next(((a,b) for a,b in pairs if (bool(a['building_region']) and b['outside_building_enclosure'] and not b['has_native_ceiling']) or (bool(b['building_region']) and a['outside_building_enclosure'] and not a['has_native_ceiling'])),None)
            enclosed=next(((a,b) for a,b in pairs if a['building_region'] and b['building_region']),None)
            root_bounds=asset.get('world_bounds_m')
            on_outer_wall=bool(root_bounds and wall_hull is not None and shapely_box(root_bounds[0][0],root_bounds[0][1],root_bounds[1][0],root_bounds[1][1]).buffer(2*resolution).intersects(wall_hull))
            outer_fallback=next(((a,b) for a,b in pairs if (a['geometry_region'] and b['outside_building_enclosure'] and not b['has_native_ceiling']) or (b['geometry_region'] and a['outside_building_enclosure'] and not a['has_native_ceiling'])),None) if on_outer_wall else None
            if not boundary and outer_fallback:
                boundary=outer_fallback
                row['enclosure_gap_resolved_with_outer_wall_and_native_indoor_surface_evidence']=True
            if boundary:
                row.update(classification='exterior',classification_basis='door_crosses_closed_building_exterior_boundary',selected_sides={'-1':boundary[0],'1':boundary[1]})
            elif enclosed and row['classification']!='exterior':
                a,b=enclosed
                row.update(classification='interior_enclosure' if a['building_region']!=b['building_region'] else 'inside_building_partition_uncertain',
                           classification_basis='closed_wall_and_portal_enclosure_without_floor_or_ceiling_gate',selected_sides={'-1':a,'1':b})
        from gr00t.rl.vlnverse_doors.atlas_rules import reconcile_boundary_evidence
        reconcile_boundary_evidence(row)
        rows.append(row)
    result=dict(scene=scene,source_usd=str(source),rooms=[dict(id=f'R{i+1}',type=r.get('room_type','unknown'),polygon=r['polygon']) for i,r in enumerate(rooms)],geometry_regions=region_rows,building_regions=enclosure_rows,
                assets=rows,geometry_inference_resolution_m=resolution,geometry_inference_is_not_authored_semantics=True)
    (out/(scene+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return dict(scene=scene,assets=len(rows),counts=dict(Counter(r['classification'] for r in rows)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'));p.add_argument('--output',type=Path,default=Path('datasets/auto_open/vlnverse/annotated_atlas_20261109/evidence'));p.add_argument('--workers',type=int,default=4);p.add_argument('--scenes',nargs='*');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    scopes={r['asset_id']:r for r in json.loads((a.root/'all_assets_v2/single_leaf_scope.json').read_text())['assets']}
    items=[]
    for path in sorted((a.root/'all_assets_v2/scenes').glob('*.json')):
        if a.scenes and path.stem not in a.scenes:continue
        items.append((str(path),str(a.root),str(a.output),scopes))
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(inspect_scene,x):x for x in items}
        for f in as_completed(futures):
            try:result=f.result()
            except Exception as error:
                import traceback
                result=dict(scene=Path(futures[f][0]).stem,error=repr(error),traceback=traceback.format_exc())
            results.append(result);print(json.dumps(result),flush=True)
            (a.output/'progress.json').write_text(json.dumps(results,indent=2)+'\n')
    (a.output/'summary.json').write_text(json.dumps(dict(scenes=len(results),results=results),indent=2)+'\n')

if __name__=='__main__':main()
