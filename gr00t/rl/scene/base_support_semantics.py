"""Offline furniture and door support semantics with explicit stage counts."""
import collections
import numpy as np
import shapely
from shapely.geometry import shape, mapping, Point

REFERENCE_CLASSES = {'table':'桌子', 'desk':'书桌', 'dining_table':'餐桌',
                     'cabinet':'柜体', 'shelf':'置物架'}


def base_regions(entities, rooms, support, owners, heights, x0, y0, step,
                 doors, obstacle_footprints, near_max_m=.5, competition_ratio=1.15,
                 source_support_mask=None):
    from gr00t.rl.scene.semantic_obstacle_geometry import door_assembly
    by_room = {r['id']:r for r in rooms if r['type_confirmed']}
    assignment_polys = {r['id']:shape(r['geometry']) for r in rooms}
    polygons = {key:shape(r['geometry']) for key,r in by_room.items()}
    visible = {key:p.buffer(.001) for key,p in polygons.items()}
    for p in [*polygons.values(), *visible.values()]:
        shapely.prepare(p)
    source_polys = {e['id']:shape(e['footprint']) for e in entities}
    objects = {o['asset']:o for o in support['objects']}
    floor = np.isin(owners,[o['owner_id'] for o in support['objects'] if o['raw_class']=='floor'])
    floor &= (owners>=0)&(heights>=-.02)&(heights<.12)
    fy,fx = np.nonzero(floor)
    fxy = np.column_stack((x0+fx*step,y0+fy*step))
    floor_in_room = {key:shapely.contains_xy(p,fxy[:,0],fxy[:,1]) for key,p in polygons.items()}
    refs, numbers = [], collections.Counter()
    for e in sorted(entities,key=lambda e:e['id']):
        rid=e['authored_room_id'];kind=e['raw_class']
        if kind not in REFERENCE_CLASSES or rid not in by_room:
            continue
        numbers[rid,kind]+=1
        refs.append(dict(id=e['id'],room_id=rid,label=REFERENCE_CLASSES[kind]+str(numbers[rid,kind]),
            raw_class=kind,geometry=e['footprint'],source_primitives=e['source_primitives']))
    blocker_ids=[key for key,poly in obstacle_footprints.items() if not poly.is_empty]
    blockers=[obstacle_footprints[key] for key in blocker_ids]
    tree=shapely.STRtree(blockers)
    # Physical placement checks include the target, other objects and walls.
    # Excluding an assembly from a semantic ray must not exclude collisions.
    from .architectural_support_semantics import reference_footprint_free
    classes={e['id']:e['raw_class'] for e in entities}
    placement_obstacles=shapely.union_all([poly for key,poly in obstacle_footprints.items()
        if classes.get(key)!='floor'])
    shapely.prepare(placement_obstacles)
    placement_free=np.full(len(fxy),-1,dtype=np.int8)
    candidates,issues=[],[]

    def adjacency(rid,target,own,competitors,side=None):
        xmin,ymin,xmax,ymax=target.bounds
        initial=floor_in_room[rid]&(fxy[:,0]>=xmin-near_max_m)&(fxy[:,0]<=xmax+near_max_m)
        initial&=(fxy[:,1]>=ymin-near_max_m)&(fxy[:,1]<=ymax+near_max_m)
        indices=np.flatnonzero(initial);xy=fxy[indices];pts=shapely.points(xy)
        distance=shapely.distance(pts,target)
        keep=(distance>1e-8)&(distance<=near_max_m)
        if side is not None:
            center,normal,direction=side
            keep &= ((xy-center)@normal)*direction>0
        indices,pts,distance=indices[keep],pts[keep],distance[keep]
        counts=dict(range_centers=len(indices))
        nearest=distance.copy()
        for key,poly in competitors:
            if key not in own:
                nearest=np.minimum(nearest,shapely.distance(pts,poly))
        keep=distance<=competition_ratio*nearest+1e-9
        indices,pts=indices[keep],pts[keep]
        counts['after_competition']=len(indices)
        lines=shapely.shortest_line(pts,target)
        keep=shapely.covers(visible[rid],lines)
        counts['after_room_line']=int(keep.sum())
        near=target.buffer(near_max_m+.001)
        local=[blockers[i].intersection(near) for i in tree.query(near,predicate='intersects')
               if blocker_ids[i] not in own]
        if local:
            obstacle=shapely.union_all(local).difference(target.buffer(1e-7))
            shapely.prepare(obstacle)
            keep &= ~shapely.intersects(obstacle,lines)
        counts['after_relation_obstruction']=int(keep.sum())
        live=np.flatnonzero(keep)
        unknown=indices[live[placement_free[indices[live]]<0]]
        if len(unknown):
            placement_free[unknown]=reference_footprint_free(placement_obstacles,fxy[unknown],
                float(support.get('support_width_m',.05)))
        keep[live]&=placement_free[indices[live]].astype(bool)
        counts['after_reference_footprint']=int(keep.sum())
        mask=np.zeros_like(floor);mask[fy[indices[keep]],fx[indices[keep]]]=True
        counts.update(after_obstruction=int(keep.sum()),
            competition_removed=counts['range_centers']-counts['after_competition'],
            room_line_removed=counts['after_competition']-counts['after_room_line'],
            obstruction_removed=counts['after_room_line']-int(keep.sum()))
        return mask,counts

    def add(ref,rid,relation,mask,rule):
        if not mask.any():
            issues.append(dict(kind='empty_semantic_candidate',anchor_id=ref['id'],
                room_id=rid,relation=relation,selection_counts=rule.get('selection_counts',{})))
            return
        candidates.append(dict(anchor=ref,room_id=rid,relation=relation,mask=mask,rule=rule))

    for ref in refs:
        rid=ref['room_id'];obj=objects.get(ref['id'])
        on=owners==obj['owner_id'] if obj else np.zeros_like(floor)
        count=int(on.sum())
        if source_support_mask is not None:
            on &= source_support_mask
        backed=int(on.sum());y,x=np.nonzero(on)
        inside=shapely.contains_xy(polygons[rid],x0+x*step,y0+y*step)
        on[y[~inside],x[~inside]]=False
        add(ref,rid,'on',on,dict(definition='qualified source support centers clipped to their authored room',
            selection_counts=dict(qualified_source_centers=count,
                source_backed_centers=backed,after_room_binding=int(on.sum()))))
        competitors=[(r['id'],source_polys[r['id']]) for r in refs if r['room_id']==rid]
        mask,counts=adjacency(rid,source_polys[ref['id']],{ref['id']},competitors)
        add(ref,rid,'beside_floor',mask,dict(definition='nearby floor with competition, room visibility and actual height-clipped collider obstruction',
            max_distance_m=near_max_m,competition_ratio=competition_ratio,
            obstacle_height_band_m=[.12,1.05],selection_counts=counts))

    assemblies={d['source_asset']:door_assembly(d,entities,obstacle_footprints) for d in doors}
    competitors=[(key,target) for key,(target,members) in assemblies.items()]
    for door in doors:
        target,members=assemblies[door['source_asset']]
        ref=dict(id=door['source_asset'],label='门'+door['id'],raw_class='door',geometry=mapping(target),
            source_primitives=sorted(set(door['source_primitives'])|
                {p for e in entities if e['id'] in members for p in e['source_primitives']}))
        center,normal,tangent=map(np.asarray,(door['center'],door['normal'],door['tangent']))
        merged={}
        for side in [-1,1]:
            samples=[center+normal*side*d+tangent*t for d in [.25,.5,.75] for t in [-.2,0,.2]]
            scores=sorted([(sum(p.covers(Point(x)) for x in samples),rid)
                           for rid,p in assignment_polys.items()],reverse=True)
            if not scores or not scores[0][0] or len(scores)>1 and scores[0][0]==scores[1][0]:
                issues.append(dict(kind='door_side_unresolved',anchor_id=door['source_asset'],side=side))
                continue
            rid=scores[0][1]
            if rid not in by_room:
                issues.append(dict(kind='door_room_type_unconfirmed',anchor_id=door['source_asset'],
                    side=side,room_id=rid))
                continue
            mask,counts=adjacency(rid,target,members,competitors,(center,normal,side))
            if rid in merged:
                merged[rid]['mask']|=mask;merged[rid]['rule']['door_sides'].append(side)
                merged[rid]['rule']['side_selection_counts'].append(counts)
            else:
                item=dict(anchor=ref,room_id=rid,relation='beside_door_floor',mask=mask,
                    rule=dict(definition='floor beside the complete door assembly, including its own panel and fittings; other doors remain obstacles',
                        max_distance_m=near_max_m,competition_ratio=competition_ratio,
                        door_id=door['id'],door_sides=[side],own_assembly_assets=sorted(members),
                        side_selection_counts=[counts]))
                merged[rid]=item
        for rid,item in merged.items():
            if item['mask'].any():
                candidates.append(item)
            else:
                issues.append(dict(kind='empty_semantic_candidate',anchor_id=ref['id'],room_id=rid,
                    relation='beside_door_floor',side_selection_counts=item['rule']['side_selection_counts']))
    return candidates,issues
