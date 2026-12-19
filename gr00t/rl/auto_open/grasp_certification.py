"""Full-model validation of the path to an already admitted grasp target."""
import torch
from gr00t.rl.auto_open.joint_grasp import grasp_route_geometry, rotate
from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
from gr00t.rl.robot_control.pose_planning import validate_pose_path, solve_pose_targets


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
    # Search's FK witness is evidence, never an exemption: independently check
    # it on these exact published references and the original dense standards.
    witness=getattr(plan,'joint_witness',None)
    if witness is not None:
        known=torch.isfinite(witness).all(dim=(-1,-2))
        retry_rows=torch.where(plan.valid & clear.all(-1) & ~ik & known)[0]
        if len(retry_rows):
            from .grasp_connection_search import check_configuration_witness
            limits=planner.joint_limits.double()
            bounds=limits if limits.ndim==2 else limits[retry_rows]
            good,_=check_configuration_witness(p[retry_rows],q[retry_rows],length[retry_rows],
                state['root_states'][rows[retry_rows]].double(),witness[retry_rows,0].double(),bounds,
                sample_seeds=witness[retry_rows].double(),checked_mask=interior[retry_rows],
                start_residual_fade_m=.05,terminal_residual_fade_m=.05,max_joint_step_rad=3*float(fsm.env.dt))
            ik[retry_rows]=good
    pending=torch.where(plan.valid & clear.all(-1) & ~ik)[0]
    if len(pending):
        limits=planner.joint_limits.double()
        bounds=limits if limits.ndim==2 else limits[pending]
        retry,_=validate_grasp_continuation(p[pending],q[pending],length[pending],
            state['root_states'][rows[pending]].double(),
            state['dof_pos'][rows[pending]][:,planner.arm_joint_ids].double(),bounds,
            checked_mask=interior[pending])
        ik[pending]=retry
    return plan.valid & clear.all(-1) & ik & closure_is_monotone(a,length)


def validate_grasp_continuation(p,q,lengths,roots,joints,limits,*,checked_mask):
    """Retry failed independent IK with the preceding solution as its seed.

    Commands, endpoint, joint limits and all path residual tolerances stay
    unchanged. The complete solved grid is rechecked by the shared validator.
    """
    from dataclasses import fields
    current=joints.clone();values=None;result_type=None
    for sample in range(int(lengths.max())):
        owner=torch.where(sample<lengths)[0]
        bounds=limits if limits.ndim==2 else limits[owner]
        result=solve_pose_targets(p[owner,sample],q[owner,sample],
            base_position_world=roots[owner,:3],
            base_orientation_world_xyzw=roots[owner][:,[4,5,6,3]],
            initial_arm_joint_positions=current[owner],joint_limits=bounds)
        if values is None:
            result_type=type(result)
            values={f.name:getattr(result,f.name).new_full(
                (len(p),p.shape[1],*getattr(result,f.name).shape[1:]),
                False if getattr(result,f.name).dtype==torch.bool else float('nan'))
                for f in fields(result)}
        for f in fields(result):values[f.name][owner,sample]=getattr(result,f.name)
        current[owner]=result.arm_joint_positions
    if values is None:
        return torch.zeros(len(p),device=p.device,dtype=torch.bool),{}
    return validate_pose_path(p,q,lengths,roots,joints,limits,
        start_residual_fade_m=.05,terminal_residual_fade_m=.05,
        checked_mask=checked_mask,inverse_result=result_type(**values))
