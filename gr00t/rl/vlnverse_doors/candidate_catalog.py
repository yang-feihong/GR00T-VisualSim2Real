"""Measure accepted native CAD for the existing runtime, without new task rules."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DIMENSION_POLICY='native_candidate_frame_and_leaf_v2'


def measure_candidate(candidate,result_path,grid_path):
    from pxr import Usd,UsdGeom
    from .catalog import mesh_triangles,rectangle
    source=json.loads(Path(candidate['source_checkpoint']).read_text())
    stage=Usd.Stage.Open(candidate['generated_usd']);cache=UsdGeom.XformCache()
    clouds=[];paths=[];frame=[]
    for row in candidate['assembly']['copied_geometry']:
        prim=stage.GetPrimAtPath(row['destination_prim'])
        if not prim.IsA(UsdGeom.Mesh):continue
        points=mesh_triangles(prim,cache).reshape(-1,3)
        if not len(points):continue
        if row['body']=='door_panel':clouds.append(points);paths.append(row['source_prim'])
        elif row['body']=='source_frame':frame.append(points)
    if not clouds or not frame:raise ValueError('candidate_requires_leaf_and_frame_geometry')
    normal=np.asarray(candidate['handle_geometry_proposal']['normal_xy'],dtype=float)
    normal/=np.linalg.norm(normal);tangent=np.array([-normal[1],normal[0]])
    basis=np.array([[*normal,0.],[*tangent,0.],[0.,0.,1.]])
    sizes=np.array([np.ptp(p@basis.T,axis=0) for p in clouds]);height=sizes[:,2].max()
    # Substantial leaf geometry, excluding compact fixed handle bases/locks.
    significant=(sizes[:,2]>=.25*height)|(sizes[:,1]>=.25*sizes[:,1].max())
    body=np.concatenate([p for p,keep in zip(clouds,significant) if keep])@basis.T
    fixed=np.concatenate(frame)@basis.T
    low,high=body.min(0),body.max(0);fl,fh=fixed.min(0),fixed.max(0)
    thickness,width,height=high-low
    if min(thickness,width,height)<=0:raise ValueError('degenerate_candidate_leaf_bounds')
    marker=candidate['source_structure']['hinge_marker']
    hinge=np.asarray(next(h['world_position_m'] for h in source['hinge_markers'] if h['path']==marker))
    center_local=(low+high)/2;center_local[2]=low[2]-.002;center=center_local@basis
    free=1 if float((np.asarray(candidate['binding']['handle_pivot_world_m'])-hinge)@basis[1])>0 else -1
    hinge_side='left' if free>0 else 'right';sign=candidate['binding']['opening_world_z_sign']
    nominal_w=float(width+.004);nominal_h=float(height+.004)
    source_usd=candidate['source_structure']['source_usd']
    return dict(id=candidate['asset_id'],asset_id=candidate['asset_id'],scene_id=candidate['scene_id'],
        atlas_label=candidate['label'],source_prim=candidate['source_prim'],source_usd=source_usd,
        native_candidate_result=str(result_path),dimension_policy=DIMENSION_POLICY,
        center=center.tolist(),normal_xy=normal.tolist(),tangent_xy=tangent.tolist(),yaw_rad=math.atan2(normal[1],normal[0]),
        hinge_position=hinge.tolist(),hinge_axis_world=[0.,0.,1.],hinge_side=hinge_side,
        opening_world_z_sign=sign,door_open_io='in' if sign==free else 'out',
        door_width_m=nominal_w,door_height_m=nominal_h,leaf_width_m=float(width),leaf_height_m=float(height),
        panel_thickness_m=float(thickness),source_leaf_dimensions_m=[float(thickness),float(width),float(height)],
        source_frame_dimensions_m=(fh-fl).tolist(),source_leaf_bounds_door_axes_m=[low.tolist(),high.tolist()],
        source_frame_bounds_door_axes_m=[fl.tolist(),fh.tolist()],
        source_leaf_body_prims=sorted(set(p for p,keep in zip(paths,significant) if keep)),
        source_leaf_prim=candidate['source_structure']['leaf_group'],source_hinge_marker=marker,
        fitted_hinge_local_m=(basis@(hinge-center)).tolist(),
        # These two values size hidden, disabled procedural measurement guides.
        # Every visible/colliding frame mesh is copied from the candidate USD.
        frame_side_width_m=max(.001,float((fh[1]-fl[1]-nominal_w)/2)),
        frame_top_height_m=max(.001,float(fh[2]-center[2]-nominal_h)),
        panel_corners_xy=rectangle(center[:2],normal,tangent,float(thickness)/2,float(width)/2).tolist(),
        max_open_angle_deg=90.,goal_open_angle_deg=80.,original_maximum_angle_verified=False,
        maximum_angle_basis='reference_probe_limit_not_original_authored_limit',
        minimum_pass_angle_deg=math.degrees(math.acos(np.clip(1.-.68/width,-1.,1.))),
        task_environment=dict(classification='interior',basis='user_accepted_indoor_single_leaf_task_scope'),
        enabled_motions=['push','pull'],
        collision_grid=str(grid_path),resolution_m=.02,low_obstacles_included=True,
        source_root_sha256=hashlib.sha256(Path(source_usd).read_bytes()).hexdigest(),
        robot_workflow_validated=False,geometry_transfer_only=False)


def build_candidate_grid(record):
    """Build a scene-obstacle grid; never generate robot positions or routes."""
    from .catalog import CollisionGrid
    from .room_geometry import room_triangles
    # Offline grid generation consumes each door/scene variant once. Keep the
    # reusable triangle cache for live queries, not this one-shot compilation.
    triangles=room_triangles(record,cache=False)
    xy=triangles[:,:,:2].reshape(-1,2)
    bounds=record.get('collision_grid_bounds_xy_m')
    lower,upper=xy.min(0)-.5,xy.max(0)+.5
    if np.prod(np.ceil((upper-lower)/record['resolution_m'])+1)>16000000:
        if bounds is None:
            from gr00t.rl.simulator.isaacsim.scene_assets import vlnverse_map_bounds
            arch_low,arch_high=vlnverse_map_bounds(record['source_usd'])
            corners=np.asarray(record['panel_corners_xy'])
            lower=np.minimum(arch_low-1.,corners.min(0)-1.)
            upper=np.maximum(arch_high+1.,corners.max(0)+1.)
            bounds=[lower.tolist(),upper.tolist()]
            record['collision_grid_bounds_xy_m']=bounds
        else:
            lower,upper=bounds
        if np.prod(np.ceil((np.asarray(upper)-lower)/record['resolution_m'])+1)>16000000:
            raise ValueError('Architectural collision grid still exceeds safe cell limit')
    grid=CollisionGrid(lower,upper,record['resolution_m'])
    floor=float(record['center'][2])
    grid.paint(triangles,lower_z=floor+.015,upper_z=floor+1.60)
    grid.save(record['collision_grid'])
    return grid
