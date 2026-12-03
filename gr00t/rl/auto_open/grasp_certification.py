"""Full-model validation of the path to an already admitted grasp target."""
import torch
from gr00t.rl.auto_open.joint_grasp import grasp_route_geometry, rotate
from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
from gr00t.rl.robot_control.pose_planning import validate_pose_path


def certify_grasp(planner, fsm, state, rows, plan):
    model,scene,lever=planner.joint_grasp_model,planner.joint_grasp_scene,planner.joint_grasp_lever
    g=planner.gpu_stage_constants['geometry']
    p,q,a=(getattr(plan,key).float().double() for key in ('positions','orientations','apertures'))
    length=plan.lengths
    # Endpoint contact, clearance, IK and followup were admitted before routing.
    interior=torch.arange(p.shape[1],device=p.device)[None]<(length-1)[:,None]
    handle=state['door_body_state_w'][rows,fsm.handle_body_idx].double()
    center=handle[:,:3]+rotate(handle[:,3:7],g['handle_center_local'][rows].double())
    axis=rotate(handle[:,3:7],g['handle_axis_local'][rows].double())
    clear,_=grasp_route_geometry(model,scene,rows,p,q,a,center,axis,
        g['handle_half_length'][rows].double(),g['handle_radius'][rows].double(),length,
        float(fsm.env.dt),lever=lever,query_mask=interior)
    ik,_=validate_pose_path(p,q,length,state['root_states'][rows].double(),
        state['dof_pos'][rows][:,planner.arm_joint_ids].double(),planner.joint_limits.double(),
        start_residual_fade_m=.05,terminal_residual_fade_m=.05,deduplicate_requests=True,checked_mask=interior)
    return plan.valid & clear.all(-1) & ik & closure_is_monotone(a,length)
