"""Offline atlas evidence rules. No robot runtime or per-asset exceptions."""
import re


def passage_structure(asset, previous):
    """Separate vertically stacked upper panels from passage-height leaves.

    Only resolve an unambiguous lower leaf: other groups must be above it,
    overlap its horizontal footprint, and have separate height-local markers.
    Keep every source group and marker; no claim that upper panels are fixed.
    """
    result=dict(previous)
    groups=[g for g in asset.get('groups',[]) if re.fullmatch(r'group_\d+',g['path'].rsplit('/',1)[-1]) and not g['path'].endswith('/group_0000')]
    markers=asset.get('hinge_markers',[])
    if len(groups)<2:return result
    low=min(g['world_bounds_m'][0][2] for g in groups)
    lower=[g for g in groups if g['world_bounds_m'][0][2]<=low+.02]
    if len(lower)!=1:return result
    # A vertically divided assembly must not fall back to the old group-count
    # multi-leaf label when its primary hinge cannot be resolved.
    result.update(scope_status='leaf_structure_needs_review',leaf_count=None,
                  reason='vertical_panel_assembly_primary_leaf_or_hinge_unresolved')
    main=lower[0];lo,hi=main['world_bounds_m']
    upper=[g for g in groups if g is not main]
    if not all(g['world_bounds_m'][0][2]>=hi[2]-.005 and
               all(min(hi[k],g['world_bounds_m'][1][k])-max(lo[k],g['world_bounds_m'][0][k])>0 for k in (0,1)) for g in upper):return result
    local=[m for m in markers if lo[2]<=m['world_position_m'][2]<=hi[2] and all(lo[k]-.03<=m['world_position_m'][k]<=hi[k]+.03 for k in (0,1))]
    if len(local)!=1:return result
    result.update(scope_status='single_leaf',leaf_count=1,leaf_group=main['path'],hinge_marker=local[0]['path'],
                  upper_panel_groups=[g['path'] for g in upper],upper_panel_motion='unverified',
                  evidence='one_lower_passage_leaf_with_vertically_separate_upper_panels_and_height_local_hinge')
    result.pop('reason',None)
    return result


def opening_evidence(probe, hinge_xy=None):
    """Retain both solid and open-surface evidence, including mixed CAD.

    Area and length are normalized independently, never added as raw units.
    Sustained interference requires two consecutive sampled angles. This
    infers a direction only, not an authored limit or complete 3D clearance.
    """
    samples=probe.get('samples',[])
    baseline=next((s for s in samples if s['angle_world_z_deg']==0),None)
    if not baseline:return None,{}
    area_threshold=probe.get('overlap_area_increase_threshold_m2',1e-6)
    length_threshold=.001
    surfaces=[];line_sections=[]
    if probe.get('sections'):
        from shapely.geometry import shape
        from shapely.ops import unary_union
        def polygons(g):
            if g.geom_type=='Polygon':return [g]
            return [p for c in getattr(g,'geoms',[]) for p in polygons(c)]
        for i,s in enumerate(probe['sections']):
            leaf=shape(s['leaf']);frame=shape(s['frame'])
            solid_leaf=unary_union(polygons(leaf));solid_frame=unary_union(polygons(frame))
            # Subtract filled leaf polygons, leaving only open-surface lines.
            # Even a small decorative solid must not hide the main panel lines.
            lines=leaf.difference(solid_leaf)
            if lines.length>0 and solid_frame.area>0:
                if hinge_xy is not None:
                    interior=solid_frame.buffer(-1e-7)
                    surfaces.append((lines,interior,lines.intersection(interior).length))
                elif leaf.area==0:
                    # Legacy probes without a pivot can only use recorded line
                    # intersections when the whole leaf section is line-only.
                    line_sections.append(i)
    def line_increase(sample):
        if surfaces:
            from shapely.affinity import rotate
            return max((rotate(lines,sample['angle_world_z_deg'],origin=tuple(hinge_xy)).intersection(frame).length-base for lines,frame,base in surfaces),default=0)
        return max((sample['sections'][i]['intersection_length_m']-baseline['sections'][i]['intersection_length_m'] for i in line_sections),default=0)
    curves={};raw={}
    for sign in (-1,1):
        values=[];measurements=[]
        for sample in sorted(samples,key=lambda s:abs(s['angle_world_z_deg'])):
            angle=sample['angle_world_z_deg']
            if angle*sign<=0:continue
            area=max(0,max((r['overlap_area_m2']-b['overlap_area_m2'] for r,b in zip(sample['sections'],baseline['sections'])),default=0))
            length=max(0,line_increase(sample))
            values.append((abs(angle),max(area/area_threshold,length/length_threshold)))
            measurements.append(dict(angle_deg=angle,area_increase_m2=area,open_surface_length_increase_m=length))
        curves[sign]=values;raw[str(sign)]=measurements
    stopped=[s for s,v in curves.items() if any(a>1 and b>1 for (_,a),(_,b) in zip(v,v[1:]))]
    details={str(s):dict(angle_normalized_interference=v) for s,v in curves.items()}
    details.update(metric='combined_area_and_line' if surfaces or line_sections else 'overlap_area_m2',
                   area_threshold_m2=area_threshold,line_threshold_m=length_threshold,raw_measurements=raw,
                   line_frame_interior_erosion_m=1e-7,open_surface_section_count=len(surfaces) or len(line_sections))
    if len(stopped)!=1:return None,details
    blocked=stopped[0];free=-blocked
    clear_initial=len(curves[free])>=2 and all(value<=1 for _,value in curves[free][:2])
    strong_asymmetry=max((v for _,v in curves[blocked]),default=0)>10*max(1,max((v for _,v in curves[free]),default=0))
    if not clear_initial or not strong_asymmetry:return None,details
    details['residual_overlap_angles_deg']=[a*free for a,v in curves[free] if v>1]
    return free,details


def reconcile_boundary_evidence(row):
    """A near-door gap cannot override a supported indoor room farther out.

    Flood fill leakage plus an uncovered doorway sample is not enough for an
    exterior claim. Reconcile all unobstructed samples on each side first.
    This does not equate a roofed porch with a confirmed indoor named room:
    geometry-only room connections remain explicitly inferred.
    """
    # Architectural room identity is separate from whether the floor already
    # carries an enabled collision API. Preserve missing physics as readiness
    # evidence instead of turning a named bedroom into outdoors.
    if row['classification'] in ('exterior','uncertain','inside_building_partition_uncertain'):
        outdoor=('balcony','terrace','outdoor','garden','courtyard')
        named={s:[p for p in row.get('sides',{}).get(s,[]) if p['tangent_shift_m']==0 and p['no_intervening_native_wall'] and (p['all_samples_have_native_render_geometry'] or p.get('building_region') or p.get('geometry_region')) and any(not any(w in r['type'].lower() for w in outdoor) for r in p['rooms'])] for s in ('-1','1')}
        pair=next(((a,b) for a in named['-1'] for b in named['1'] if any(x['id']!=y['id'] and not any(w in x['type'].lower() or w in y['type'].lower() for w in outdoor) for x in a['rooms'] for y in b['rooms'])),None)
        if pair:
            row.update(classification='interior_metadata',classification_basis='distinct_named_indoor_rooms_and_architectural_regions_independent_of_floor_height',selected_sides={'-1':pair[0],'1':pair[1]})
            return row
        if row.get('scope')=='single_leaf' and row['classification']=='uncertain':
            enclosed={s:[p for p in row.get('sides',{}).get(s,[]) if p['tangent_shift_m']==0 and p['distance_m']<=.6 and p.get('building_region') and p['has_native_ceiling'] and p['all_samples_have_native_physics'] and p['all_samples_have_native_render_geometry']] for s in ('-1','1')}
            pair=next(((a,b) for a in enclosed['-1'] for b in enclosed['1'] if a['building_region']!=b['building_region']),None)
            if pair:
                row.update(classification='interior_enclosure',classification_basis='opposite_enclosed_indoor_regions_independent_of_route_clearance',selected_sides={'-1':pair[0],'1':pair[1]},static_doorway_route_unverified=not all(p['no_intervening_native_wall'] for p in pair))
                return row
    if row['classification']!='exterior':return row
    candidates={}
    for side in ('-1','1'):
        candidates[side]=[p for p in row.get('sides',{}).get(side,[]) if p['tangent_shift_m']==0 and p['no_intervening_native_wall'] and p['all_samples_have_native_physics'] and p['all_samples_have_native_render_geometry'] and p['has_native_ceiling'] and (p['building_region'] or p['geometry_region'])]
    selected=row.get('selected_sides',{})
    contradicted=[s for s,p in selected.items() if p.get('outside_building_enclosure') and not p.get('building_region') and not p.get('has_native_ceiling') and candidates.get(s)]
    # A semantic room name such as balcony does not establish that the actual
    # source geometry is outdoors. Keep that name, but inspect its geometry.
    semantic_conflict=row['classification_basis']=='outdoor_room_metadata' and all(candidates.values())
    if not contradicted and not semantic_conflict:return row
    previous=dict(classification=row['classification'],basis=row['classification_basis'],selected_sides=selected)
    if all(candidates.values()):
        pairs=[(a,b) for a in candidates['-1'] for b in candidates['1']]
        separated=next(((a,b) for a,b in pairs if (a['building_region'] and b['building_region'] and a['building_region']!=b['building_region']) or (a['geometry_region'] and b['geometry_region'] and a['geometry_region']!=b['geometry_region'])),None)
        if separated:
            a,b=separated;wall=bool(a['building_region'] and b['building_region'])
            row.update(classification='interior_enclosure' if wall else 'interior_geometry_inferred',classification_basis='unobstructed_supported_indoor_regions_override_near_door_enclosure_leak',selected_sides={'-1':a,'1':b})
        else:
            row.update(classification='inside_building_partition_uncertain',classification_basis='supported_covered_regions_both_sides_room_separation_unresolved',selected_sides={s:ps[0] for s,ps in candidates.items()})
    else:
        row.update(classification='uncertain',classification_basis='near_door_exterior_claim_conflicts_with_farther_indoor_evidence')
        row.pop('selected_sides',None)
    row['rejected_near_door_exterior_evidence']=previous
    return row


def resolve_exterior(row, rooms, regions=()):
    """Recover an exterior boundary when wall flood fill leaks indoors.

    Require a native-supported indoor room or source geometry region at the
    doorway, its actual polygon boundary, and an unobstructed outward ray into
    border-connected exterior with no room, native floor or ceiling. Samples
    immediately inside the door frame may be unlabelled; farther outward ones
    must consistently reach the border. Missing floor alone is insufficient.
    """
    if row['classification'] not in ('uncertain','inside_building_partition_uncertain'):return row
    from shapely.geometry import Point,Polygon
    polygons={r['id']:Polygon(r['polygon']).buffer(0) for r in rooms}
    polygons.update({r['id']:Polygon(r['outline_xy']).buffer(0) for r in regions})
    center=Point(*row['measurement']['center'][:2]) if row.get('measurement') else None
    if center is None:return row
    for side in ('-1','1'):
        other=str(-int(side))
        inward=[p for p in row['sides'].get(side,[]) if p['tangent_shift_m']==0 and p['distance_m']<=.6 and p['no_intervening_native_wall'] and (p['rooms'] or p.get('building_region') or (p['has_native_ceiling'] and p.get('geometry_region'))) and p['all_samples_have_native_physics'] and p['all_samples_have_native_render_geometry']]
        outward=[p for p in row['sides'].get(other,[]) if p['tangent_shift_m']==0]
        far=[p for p in outward if p['distance_m']>=.4]
        if len(far)<3 or not all(p['outside_building_enclosure'] for p in far) or not all(p['no_intervening_native_wall'] and not p['rooms'] and not p['has_native_ceiling'] and not p['all_samples_have_native_physics'] and not p['all_samples_have_native_render_geometry'] for p in outward):continue
        for p in inward:
            boundaries=[r['id'] for r in p['rooms']]+[p.get('building_region'),p.get('geometry_region')]
            for region_id in boundaries:
                polygon=polygons.get(region_id)
                if polygon is None or polygon.boundary.distance(center)>.35:continue
                if not polygon.covers(Point(*p['center_xy_m'])):continue
                distances=[polygon.distance(Point(*q['center_xy_m'])) for q in sorted(outward,key=lambda q:q['distance_m'])]
                if distances[0]<=0 or not all(b>a for a,b in zip(distances,distances[1:])):continue
                row.update(classification='exterior',classification_basis='native_indoor_region_boundary_to_border_connected_exterior_ray',selected_sides={side:p,other:far[0]})
                return row
    return row
