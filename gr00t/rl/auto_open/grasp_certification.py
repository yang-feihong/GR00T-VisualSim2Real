"""Full original-model admission of a simplified EE/aperture proposal."""
import torch
from gr00t.rl.auto_open.joint_grasp import grasp_route_geometry, rotate
from gr00t.rl.auto_open.grasp_geometry import contact_pair_geometry, lever_end_reserves
from gr00t.rl.auto_open.grasp_capture import closed_handle_capture, closure_is_monotone
from gr00t.rl.auto_open.grasp_kinematics import endpoint_inverse
from gr00t.rl.auto_open.joint_grasp_endpoint import endpoint_clearances
from gr00t.rl.robot_control.pose_planning import validate_pose_path


def certify_grasp(planner, fsm, state, rows, plan):
    from gr00t.rl.auto_open.joint_grasp_precheck import grasp_followup_inverse
    model,scene,lever=planner.joint_grasp_model,planner.joint_grasp_scene,planner.joint_grasp_lever
    g=planner.gpu_stage_constants['geometry']
    p,q,a=(getattr(plan,key).float().double() for key in ('positions','orientations','apertures'))
    length=plan.lengths
    handle=state['door_body_state_w'][rows,fsm.handle_body_idx].double()
    center=handle[:,:3]+rotate(handle[:,3:7],g['handle_center_local'][rows].double())
    axis=rotate(handle[:,3:7],g['handle_axis_local'][rows].double())
    clear,_=grasp_route_geometry(model,scene,rows,p,q,a,center,axis,
        g['handle_half_length'][rows].double(),g['handle_radius'][rows].double(),length,
        float(fsm.env.dt),lever=lever,query_mask=torch.arange(p.shape[1],device=p.device)[None]<length[:,None])
    ik,_=validate_pose_path(p,q,length,state['root_states'][rows].double(),
        state['dof_pos'][rows][:,planner.arm_joint_ids].double(),planner.joint_limits.double(),
        start_residual_fade_m=.05,deduplicate_requests=True)
    own=torch.arange(len(rows),device=rows.device);end=p[own,length-1];eq=q[own,length-1];ea=a[own,length-1]
    reached,seeds=endpoint_inverse(end,eq,state['root_states'][rows].double(),
        state['dof_pos'][rows][:,planner.arm_joint_ids].double(),planner.joint_limits.double())
    bad,*_=grasp_followup_inverse(planner,fsm,state,rows,end.float(),eq.float(),seeds)
    fg,mg,fn,mn,points=lever.gaps(rows,model,end,eq,ea,return_points=True)
    opposed,clamping=contact_pair_geometry(points,fn,mn)
    capture=closed_handle_capture(model,lever,rows,end,eq,ea,fsm.q_closed[rows].double(),closed_tolerance_rad=1e-6)
    contact=((opposed&clamping)&(torch.stack((fg,mg),-1).abs()<=.0015).all(-1))|capture
    allowed,_,_=endpoint_clearances(model,scene,rows,end,eq,ea,lever,fsm.panel_body_idx)
    free=rotate(handle[:,3:7],g['handle_free_axis_local'][rows].double())
    root_reserve,tip_reserve=lever_end_reserves(model,center,end,eq,free,
        g['handle_half_length'][rows].double(),g['handle_radius'][rows].double())
    held=((opposed&clamping)&(fg.abs()<.0005)&(mg.abs()<.0002))|capture
    return (plan.valid&clear.all(-1)&ik&reached&(bad==0)&contact&allowed&held
            &(root_reserve>=.020)&(tip_reserve>=.010)&closure_is_monotone(a,length))
