"""Geometry-based candidate ownership, independent of robot runtime rules."""
import numpy as np


def assign_auxiliary(points_by_path, leaf_points, normal_xy, structure):
    n=np.r_[np.asarray(normal_xy,dtype=float),0.];n/=np.linalg.norm(n)
    t=np.cross([0.,0.,1.],n);basis=np.array([n,t,[0.,0.,1.]])
    leaf=np.asarray(leaf_points)@basis.T;low=leaf.min(0);high=leaf.max(0)
    width=high[1]-low[1];height=high[2]-low[2]
    assigned={};evidence={};unresolved=[]
    for path,cloud in points_by_path.items():
        pts=np.asarray(cloud)@basis.T;lo=pts.min(0);hi=pts.max(0);size=hi-lo
        upper=any(path.startswith(g+'/') for g in structure.get('upper_panel_groups',[]))
        contained=bool(np.all(lo>=low-.02) and np.all(hi<=high+.02))
        separation=np.maximum(np.maximum(low-hi,lo-high),0.)
        if upper:
            body='source_frame';reason='independent_upper_component_held_in_original_pose_for_main_leaf_candidate'
        elif size[2]<=.015 and hi[2]<=low[2]+.03:
            body='source_frame';reason='horizontal_threshold_at_source_floor'
        elif contained and size[0]<=.015 and size[2]>=.25*height and size[1]>=.2*width:
            body='door_panel';reason='thin_inset_surface_contained_in_main_leaf'
        elif np.linalg.norm(separation)>2*max(width,.1):
            body='source_frame';reason='detached_source_geometry_preserved_at_original_world_pose'
        else:
            unresolved.append(path);continue
        assigned[path]=body;evidence[path]=reason
    return dict(assignments=assigned,evidence=evidence,unresolved=unresolved,
                candidate_policy_only=True,original_auxiliary_motion_verified=False)
