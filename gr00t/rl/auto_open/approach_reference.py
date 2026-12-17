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
    request.q0=request.q0.clone()
    request.q0[selected]=inverse.arm_joint_positions.to(request.q0)
    request.target=request.q0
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
        start,start_q,active=request.ee_start
        p,q=inherit_ee_path_start(p,q,start[owners],start_q[owners],active[owners])
    return p,q,trajectory_roots(roots,poses)


def realize_reference(request, owners, poses, commands, lengths):
    """Certify published references and return their IK for the existing CAD sweep."""
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid,validate_pose_path
    good=torch.ones(len(owners),device=owners.device,dtype=torch.bool)
    if getattr(request,'ee_start',None) is None:
        return commands,good
    selected=torch.where(request.ee_start[2][owners])[0]
    if not len(selected):
        return commands,good
    p,q,roots=reference_path(request,owners[selected],poses[selected],commands[selected],lengths[selected])
    seeds=request.state['dof_pos'][owners[selected]][:,request.env.arm_joint_ids]
    limits=request.env.dof_pos_limits[request.env.arm_joint_ids]
    mask=torch.arange(p.shape[1],device=p.device)[None]<lengths[selected,None]
    inverse=solve_pose_grid(p,q,roots,seeds,limits,query_mask=mask,sample_seeds=commands[selected])
    # EE mode already owns this command configuration. Measurement seeded its
    # inverse above; it must not become another required waypoint of the guide.
    good[selected],_=validate_pose_path(p,q,lengths[selected],roots,request.q0[owners[selected]],limits,
        sample_seeds=commands[selected],start_residual_fade_m=.05,
        max_joint_step_rad=float(request.env.dt)+1e-5,inverse_result=inverse)
    realized=commands.clone()
    if inverse is not None:
        # Padding never enters collision checks; hold its last valid realization.
        end=(lengths[selected]-1).long()
        joints=inverse.arm_joint_positions
        held=joints[torch.arange(len(selected),device=p.device),end]
        realized[selected]=torch.where(mask[...,None],joints,held[:,None]).to(realized)
    return realized,good
