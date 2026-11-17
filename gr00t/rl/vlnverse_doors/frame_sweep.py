"""Intrinsic frame/leaf cross-section evidence; never choose a freer room side.

This is a sampled geometric probe, not a reconstruction of authored joint limits
or proof that an entire 3D motion path is clear. Unknown results remain unknown.
"""
import numpy as np


def horizontal_segments(triangles, height):
    """Intersect triangles with a horizontal plane away from coplanar faces."""
    triangles=np.asarray(triangles,dtype=np.float64).reshape(-1,3,3)
    candidates=triangles[(triangles[:,:,2].min(1)<height)&(triangles[:,:,2].max(1)>height)]
    segments=[]
    for triangle in candidates:
        points=[]
        for a,b in zip(triangle,np.roll(triangle,-1,axis=0)):
            if (a[2]<=height<b[2]) or (b[2]<=height<a[2]):
                points.append(a[:2]+(b[:2]-a[:2])*((height-a[2])/(b[2]-a[2])))
        if len(points)==2 and np.linalg.norm(points[0]-points[1])>1e-10:
            segments.append(points)
    return np.asarray(segments,dtype=np.float64).reshape(-1,2,2)


def section_geometry(triangles,height):
    """Use even/odd segment parity so holes in a frame stay holes."""
    from shapely.geometry import MultiLineString, GeometryCollection
    from shapely.ops import polygonize,unary_union
    segments=horizontal_segments(triangles,height)
    if not len(segments):return GeometryCollection()
    # Quantize only endpoint stitching, at 0.1 micrometre, and disclose this
    # tolerance in probe metadata. CAD itself is never rounded or rewritten.
    lines=MultiLineString(np.round(segments,7).tolist())
    areas=[]
    for polygon in polygonize(unary_union(lines)):
        point=polygon.representative_point();x,y=point.x,point.y
        a=segments[:,0];b=segments[:,1]
        crossing=(a[:,1]>y)!=(b[:,1]>y)
        active=np.flatnonzero(crossing)
        xs=a[active,0]+(b[active,0]-a[active,0])*(y-a[active,1])/(b[active,1]-a[active,1])
        if np.count_nonzero(xs>x)%2:areas.append(polygon)
    # Retain open source surfaces too; their slice is a line rather than an area.
    return unary_union([lines]+areas)


def probe_sections(frame_triangles,leaf_triangles,hinge_xy,heights,
                   angles=(0.,-.5,.5,-1.,1.,-2.,2.,-5.,5.,-10.,10.)):
    from shapely.affinity import rotate
    from shapely.geometry import Point,mapping
    from shapely.ops import unary_union
    hinge_xy=np.asarray(hinge_xy,dtype=float)
    # Hinge barrels are intentionally nested at the pin. Do not use that
    # intended joint interface to infer a frame stop; record the exclusion.
    ignored=Point(*hinge_xy).buffer(.03)
    sections=[]
    for height in heights:
        frame=unary_union([section_geometry(t,height) for t in frame_triangles]).difference(ignored)
        leaf=unary_union([section_geometry(t,height) for t in leaf_triangles]).difference(ignored)
        sections.append((height,frame,leaf))
    samples=[]
    for angle in angles:
        rows=[]
        for height,frame,leaf in sections:
            rotated=rotate(leaf,float(angle),origin=tuple(hinge_xy))
            overlap=frame.intersection(rotated)
            rows.append(dict(height_m=float(height),overlap_area_m2=float(overlap.area),
                             intersection_length_m=float(overlap.length),
                             surface_distance_m=float(frame.distance(rotated))))
        samples.append(dict(angle_world_z_deg=float(angle),sections=rows))
    baseline=samples[next(i for i,s in enumerate(samples) if s['angle_world_z_deg']==0.)]
    signs={}
    for sign in (-1,1):
        increasing=[]
        for sample in samples:
            if sample['angle_world_z_deg']*sign<=0:continue
            increase=max((r['overlap_area_m2']-b['overlap_area_m2'] for r,b in zip(sample['sections'],baseline['sections'])),default=0.)
            if increase>1e-6:increasing.append(sample['angle_world_z_deg'])
        signs[str(sign)]=dict(sampled_angles_with_increased_solid_overlap=increasing)
    blocked=[sign for sign in (-1,1) if signs[str(sign)]['sampled_angles_with_increased_solid_overlap']]
    status={0:'neither_direction_stopped_in_sampled_sections',1:'one_direction_has_sampled_frame_interference',2:'both_directions_have_sampled_frame_interference'}[len(blocked)]
    return dict(status=status,source_opening_direction_verified=False,
                inferred_opening_sign=None,environment_or_robot_used=False,
                hinge_exclusion_radius_m=.03,section_endpoint_stitch_tolerance_m=1e-7,
                overlap_area_increase_threshold_m2=1e-6,
                signs=signs,samples=samples,
                sections=[dict(height_m=float(h),frame=mapping(f),leaf=mapping(l)) for h,f,l in sections])


def probe_checkpoint(stage,record):
    from pxr import UsdGeom
    from gr00t.rl.scene.collision_grid import mesh_triangles
    cache=UsdGeom.XformCache();frame=[];leaf=[]
    for row in record['meshes']:
        triangles=mesh_triangles(stage.GetPrimAtPath(row['destination_prim']),cache)
        if row['role']=='stationary_frame':frame.append(triangles)
        if row['role']=='moving_leaf_including_hardware':leaf.append(triangles)
    if not leaf or len(record['hinge_markers'])!=1:
        return dict(status='source_leaf_or_unique_hinge_unresolved',source_opening_direction_verified=False)
    if not frame:
        return dict(status='source_has_no_separate_frame_stop_geometry',source_opening_direction_verified=False)
    cloud=np.concatenate(leaf).reshape(-1,3)
    low,high=cloud[:,2].min(),cloud[:,2].max()
    heights=low+(high-low)*np.array([.23,.53,.79])
    result=probe_sections(frame,leaf,record['hinge_markers'][0]['world_position_m'][:2],heights)
    result.update(asset_id=record['asset_id'],source_prim=record['source_prim'],
                  source_geometry_usd=record['geometry_usd'])
    return result
