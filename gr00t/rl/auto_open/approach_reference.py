"""Cartesian approach boundaries carried through the shared joint planner."""
import torch


def inherit_start(request, state, rows):
    """Measurement seeds IK; the previous physical EE command owns the origin."""
    from gr00t.rl.robot_control.ee_commands import ee_command_start
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    env=request.env
    mode=state.get('arm_joint_control_mask',getattr(env,'teleop_arm_joint_control_mask',None))
    if mode is None:
        # Legacy startup has no Cartesian history. A supplied Cartesian history
        # follows the shared ee_command_start default instead of resetting FK.
        mode=torch.full((len(state['root_states']),),state.get('ee_goal_cart_world') is None,
                        device=rows.device,dtype=torch.bool)
    mode=torch.as_tensor(mode,device=rows.device)
    active=~mode[rows].bool() & request.goal_mask.any(-1)
    selected=torch.where(active)[0]
    if not len(selected):
        return
    p,q=ee_command_start(state,rows,env)
    roots=request.state['root_states'][selected]
    measured=request.state['dof_pos'][selected][:,env.arm_joint_ids]
    inverse=solve_pose_targets(p[selected].double(),q[selected].double(),
        base_position_world=roots[:,:3].double(),base_orientation_world_xyzw=roots[:,[4,5,6,3]].double(),
        initial_arm_joint_positions=measured.double(),joint_limits=env.dof_pos_limits[env.arm_joint_ids].double(),
        position_tolerance_m=1e-7,orientation_tolerance=1e-7,iterations_per_waypoint=120)
    # Only an accurate nearby inverse may inherit the actuator branch.
    # Otherwise recover continuously from the existing branch.
    from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M
    position_error=inverse.position_error.norm(dim=-1)
    rotation_error=inverse.orientation_error.norm(dim=-1)
    branch_step=(inverse.arm_joint_positions-measured).abs().amax(-1)
    accurate=(position_error<=PLANNING_POSITION_TOLERANCE_M)&(rotation_error<=1e-4)
    consistent=accurate&(branch_step<=torch.pi*35/180)
    consistent&=torch.isfinite(inverse.arm_joint_positions).all(-1)&torch.isfinite(position_error)&torch.isfinite(rotation_error)
    request.q0=request.q0.clone()
    request.q0[selected]=torch.where(consistent[:,None],inverse.arm_joint_positions.to(request.q0),
                                    request.q0[selected])
    request.planning_q0=request.q0.clone()
    request.ee_start_valid=torch.ones(len(request.q0),device=rows.device,dtype=torch.bool)
    usable=torch.isfinite(p[selected]).all(-1)&torch.isfinite(q[selected]).all(-1)&((q[selected].norm(dim=-1)-1).abs()<=1e-4)
    request.ee_start_valid[selected]&=usable
    recovery_rows=selected[~consistent&usable]
    if len(recovery_rows):
        from .approach_recovery import build_recovery
        # Continue the existing actuator branch, rather than an inaccurate
        # steady inverse. Its original EE command remains reference sample zero.
        previous=getattr(env,'_arm_pos_targets_for_step',None)
        actuator=state.get('arm_actuator')
        if actuator is not None:previous=actuator.get('_arm_pos_targets_for_step',previous)
        if previous is not None:
            request.q0[recovery_rows]=previous[rows[recovery_rows]].to(request.q0)
        end,valid=build_recovery(request,recovery_rows,p[recovery_rows],q[recovery_rows],request.q0[recovery_rows])
        request.planning_q0[recovery_rows]=end.to(request.q0)
        request.ee_start_valid[recovery_rows]=valid
    request.ee_start_diagnostics=dict(rows=selected,inverse_accepted=consistent,
        valid=request.ee_start_valid[selected],position_error_m=position_error,
        orientation_error=rotation_error,branch_change_rad=branch_step,
        recovery_length=(request.recovery.length[selected] if hasattr(request,'recovery')
                         else torch.ones_like(selected)))
    request.target=request.planning_q0
    request.ee_start=(p,q,active)


def reference_path(request, owners, poses, commands, lengths):
    """Publish the inherited origin, never a prefix ending at measured FK."""
    from types import SimpleNamespace
    from gr00t.rl.auto_open.joint_trajectory import ee_paths, trajectory_roots
    from gr00t.rl.robot_control.ee_commands import inherit_ee_path_start
    roots=request.state['root_states'][owners]
    timeline=SimpleNamespace(poses=poses,length=lengths,capacity=poses.shape[1])
    p,q=ee_paths(roots,timeline,commands)
    if request.ee_start is not None:
        from .approach_recovery import main_grid,restore_grid,prefix_extra
        start,start_q,active=request.ee_start
        extra=prefix_extra(request,owners)
        start=start[owners];start_q=start_q[owners]
        rec=getattr(request,'recovery',None)
        if rec is not None:
            start=torch.where((extra>0)[:,None],rec.target_p[owners].to(start),start)
            start_q=torch.where((extra>0)[:,None],rec.target_q[owners].to(start_q),start_q)
        mp,mq=main_grid(request,owners,p),main_grid(request,owners,q)
        mp,mq=inherit_ee_path_start(mp,mq,start,start_q,active[owners])
        p=restore_grid(request,owners,mp,None if rec is None else rec.positions)
        q=restore_grid(request,owners,mq,None if rec is None else rec.orientations)
    return p,q,trajectory_roots(roots,poses)


def realize_reference(request, owners, poses, commands, lengths):
    """Certify published references and return their IK for the existing CAD sweep."""
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid,validate_pose_path,PLANNING_POSITION_TOLERANCE_M
    good=torch.ones(len(owners),device=owners.device,dtype=torch.bool)
    if getattr(request,'ee_start_valid',None) is not None:
        good&=request.ee_start_valid[owners]
    if getattr(request,'ee_start',None) is None:
        return commands,good
    selected=torch.where(request.ee_start[2][owners])[0]
    if not len(selected):
        return commands,good
    p,q,roots=reference_path(request,owners[selected],poses[selected],commands[selected],lengths[selected])
    from .approach_recovery import main_grid,restore_grid,prefix_extra
    chosen=owners[selected];extra=prefix_extra(request,chosen)
    mp,mq=main_grid(request,chosen,p),main_grid(request,chosen,q)
    mr=main_grid(request,chosen,roots)
    guide=main_grid(request,chosen,commands[selected])
    main_lengths=lengths[selected]-extra
    seeds=request.state['dof_pos'][chosen][:,request.env.arm_joint_ids]
    limits=request.env.dof_pos_limits[request.env.arm_joint_ids]
    mask=torch.arange(mp.shape[1],device=mp.device)[None]<main_lengths[:,None]
    # The joint guide is already a constructive inverse witness. Keep it when
    # its FK matches the *published*, quantized reference at ordinary precision;
    # an unnecessarily exact independent IK can jump branches near singularities.
    # Use one whole-path witness, never splice unrelated per-point branches.
    from dataclasses import fields
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _orientation_error, _matrix_to_quaternion_wxyz, BatchedSteadyEeInverseResult
    gp,gr,_=b2z1_gripper_pose_and_jacobian(mr[...,:3].double().reshape(-1,3),
        mr[...,[4,5,6,3]].double().reshape(-1,4),guide.double().reshape(-1,6))
    pe=gp.reshape_as(mp)-mp.double()
    oe=_orientation_error(mq.double().reshape(-1,4),gr).reshape(*mq.shape[:2],3)
    witness=((pe.norm(dim=-1)<=PLANNING_POSITION_TOLERANCE_M)&(oe.norm(dim=-1)<=1e-4)&torch.isfinite(guide).all(-1)
             & (guide>=limits[:,0]).all(-1)&(guide<=limits[:,1]).all(-1))
    witness=(witness|~mask).all(-1)
    inverse=BatchedSteadyEeInverseResult(gp.reshape_as(mp),_matrix_to_quaternion_wxyz(gr).reshape_as(mq),
        guide.double(),guide.double(),pe,oe,witness[:,None].expand_as(mask))
    other=solve_pose_grid(mp,mq,mr,seeds,limits,query_mask=mask&~witness[:,None],sample_seeds=guide)
    if other is not None:
        inverse=type(inverse)(**{field.name:torch.where(
            witness.reshape(len(witness),*([1]*(getattr(inverse,field.name).ndim-1))),
            getattr(inverse,field.name),getattr(other,field.name)) for field in fields(inverse)})
    rec=getattr(request,'recovery',None)
    if rec is not None:
        tick=torch.arange(poses.shape[1],device=poses.device)[None]
        prefix=tick<=extra[:,None]
        cached=rec.commands[chosen[:,None],tick.clamp_max(rec.commands.shape[1]-1)].to(commands)
        fixed=(poses[selected]-poses[selected,:1]).abs().amax(-1)<=1e-6
        same=(commands[selected]-cached).abs().amax(-1)<=1e-6
        recovering=extra>0
        good[selected]&=~recovering | (rec.valid[chosen] & (lengths[selected]>extra)
            & ((fixed&same)|~prefix).all(-1))
    initial=getattr(request,'planning_q0',request.q0)[chosen]
    accepted,_=validate_pose_path(mp,mq,main_lengths,mr,initial,limits,
        sample_seeds=guide,start_residual_fade_m=.05,
        max_joint_step_rad=float(request.env.dt)+1e-5,inverse_result=inverse)
    good[selected]&=accepted
    realized=commands.clone()
    end=(main_lengths-1).long();joints=inverse.arm_joint_positions
    held=joints[torch.arange(len(selected),device=p.device),end]
    main=torch.where(mask[...,None],joints,held[:,None])
    rec=getattr(request,'recovery',None)
    realized[selected]=restore_grid(request,chosen,main,None if rec is None else rec.commands).to(realized)
    return realized,good
