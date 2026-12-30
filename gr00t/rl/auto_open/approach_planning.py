"""Opening target semantics over the shared passive pose/route planner."""
from gr00t.rl.startup_timing import startup_phase

import torch

from gr00t.rl.robot_control.scene_collision import (
    CompositeSceneCollision,
    MeshSceneCollision,
    authored_subtree_collision,
)

APPROACH_SAMPLE_BUDGET = 50


def _approach_obstacle(prim):
    """Ignore the panel body only; separate handle and frame bodies remain."""
    from pxr import UsdPhysics
    current = prim
    while current and not current.IsPseudoRoot():
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            return current.GetName() != 'door_panel'
        if current.GetName() == 'door_panel':
            return False
        current = current.GetParent()
    return True


@startup_phase('planning.approach_scene_snapshot')
def approach_scene_collision(env, *, include_panel=False):
    """Snapshot obstacles; only approach prediction excludes the panel by default."""
    from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
    from gr00t.rl.robot_control.scene_collision import scene_ground_heights
    if not hasattr(env, '_authored_collision_mesh_cache'):
        env._authored_collision_mesh_cache = {}
    parts = [authored_subtree_collision(
        env.sim.stage,
        [env.sim.stage.GetPrimAtPath(_resolved_door_prim_path(env, row))
         for row in range(env.num_envs)],
        env.scene.env_origins, ground_z=scene_ground_heights(env), predicate=None if include_panel else _approach_obstacle,
        mesh_cache=env._authored_collision_mesh_cache)]
    room = getattr(env, "vlnverse_clearance", None)
    if room is not None:
        groups = room._room_geometries()
        indices = torch.empty(env.num_envs, device=env.device, dtype=torch.long)
        for index, (_, owners) in enumerate(groups):
            indices[owners] = index
        parts.append(
            MeshSceneCollision([geometry for geometry, _ in groups], indices, env.scene.env_origins)
        )
    return CompositeSceneCollision(parts)


@startup_phase('planning.sample_approach_goals')
def sample_approach_goals(state, handle_center, normal_xy, hinge_xy, seeds,
                          distribution, eligible):
    """Generate complete real task targets; unavailable slots stay masked."""
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    roots=state['root_states'];rows=torch.arange(len(roots),device=roots.device)
    tangent=torch.stack((-normal_xy[:,1],normal_xy[:,0]),-1)
    hinge_sign=torch.where(((hinge_xy-handle_center[:,:2])*tangent).sum(-1)>=0,1.,-1.)
    start=roots[:,:2]-handle_center[:,:2]
    distribution.prefer_forward_margin(torch.stack(((start*normal_xy).sum(-1),hinge_sign*(start*tangent).sum(-1)),-1))
    poses=[];coordinates=[];candidates=[];rates=[]
    for attempt in range(APPROACH_SAMPLE_BUDGET):
        u=episode_uniform(seeds,0x43504C44+attempt*104729,1,lanes=1)[:,0,0].to(roots)
        values,index,rate=distribution.sample(rows,u);x,y,alpha=values.unbind(-1)
        xy=handle_center[:,:2]+x[:,None]*normal_xy+(hinge_sign*y)[:,None]*tangent
        yaw=torch.atan2(-normal_xy[:,1],-normal_xy[:,0])-hinge_sign*torch.deg2rad(alpha)
        poses.append(torch.cat((xy,yaw[:,None]),-1));coordinates.append(values);candidates.append(index);rates.append(rate)
    poses=torch.stack(poses,1)
    generated=(distribution.valid&eligible)[:,None].expand(-1,APPROACH_SAMPLE_BUDGET)
    poses=torch.where(generated[...,None],poses,poses.new_full((),float('nan')))
    return poses,dict(ideal_coordinates=torch.stack(coordinates,1),ideal_region_available=generated,
        candidate_generated=generated,ideal_joint_candidate_index=torch.stack(candidates,1),
        ideal_joint_candidate_rate=torch.stack(rates,1),requested_pose=poses)


@startup_phase('expert.initial_approach_plan')
def plan_approach(env, state, nominal_xy, normal_xy, hinge_xy, seeds, *,
                  standoff, handle_center, motion, eligible=None):
    from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution
    from gr00t.rl.auto_open.joint_trajectory import make_request,plan_joint_routes,ee_paths
    from gr00t.rl.robot_control.scene_collision import scene_ground_heights
    from gr00t.rl.data_collection.planning import record_search, record_trajectory
    roots=state['root_states'];n=len(roots);rows=torch.arange(n,device=roots.device)
    nominal_xy,normal_xy,hinge_xy,standoff=(v.to(roots)for v in(nominal_xy,normal_xy,hinge_xy,standoff))
    eligible=torch.ones(n,device=roots.device,dtype=torch.bool) if eligible is None else eligible.bool()
    distribution=JointStanceDistribution(handle_center[:,2]-env.scene.env_origins[:,2],motion)
    goals,metadata=sample_approach_goals(state,handle_center,normal_xy,hinge_xy,seeds,distribution,eligible)
    from gr00t.rl.auto_open.approach_gaze import approach_gaze_task
    task=approach_gaze_task(env,handle_center,roots)
    task['base_facing_yaw_world']=torch.atan2(-normal_xy[:,1],-normal_xy[:,0])
    request=make_request(env,state,rows,approach_scene_collision(env,include_panel=True),goals,
        metadata['candidate_generated'],phase='approach',ground_z=scene_ground_heights(env),
        goal_scene=approach_scene_collision(env),task=task)
    solution=plan_joint_routes(request)
    valid,goal=solution.valid,solution.goal
    env.approach_collision_prediction=request.checker
    if request.ee_start is None:
        positions,orientations=ee_paths(roots,solution.timeline,solution.commands)
    else:
        from gr00t.rl.auto_open.approach_reference import reference_path
        positions,orientations,_=reference_path(request,rows,solution.timeline.poses,solution.commands,solution.timeline.length)
    from gr00t.rl.robot_control.coupled_reference import compile_hi_reference
    hi_positions,hi_orientations=compile_hi_reference(solution.timeline.poses,
        scene_ground_heights(env),env.ee_goal_center_offset,positions,orientations)
    env.coupled_approach_hi_positions=hi_positions
    env.coupled_approach_hi_orientations=hi_orientations
    record_trajectory(rows=rows, channels={
        "base_pose_world_xy_yaw_rad": solution.timeline.poses,
        "arm_joints_rad": solution.commands,
        "ee_position_world_m": positions,
        "ee_orientation_world_wxyz": orientations,
        "ee_position_hi_command_m": hi_positions, "ee_orientation_hi_wxyz": hi_orientations},
        lengths=solution.timeline.length, accepted=valid)
    difference=goals.float().double()-goal[:,None].double();difference[...,2]=torch.atan2(difference[...,2].sin(),difference[...,2].cos())
    selected=difference.square().sum(-1).masked_fill(~metadata['candidate_generated'],float('inf')).argmin(-1)
    admitted=getattr(request,'admitted_mask',torch.zeros_like(metadata['candidate_generated']))
    selected_valid=torch.zeros_like(admitted);selected_valid[rows[valid],selected[valid]]=True
    from .approach_handle_facing import handle_facing_cost
    preference_scores=dict(body_handle_facing_cost=handle_facing_cost(goals,handle_center[:,None]),
        body_door_facing_cost=1-(goals[...,2]-task['base_facing_yaw_world'][:,None]).cos())
    if hasattr(request,'goal_clearance_cost'):
        preference_scores.update(extra_clearance_cost=request.goal_clearance_cost,
            horizontal_clearance_score_floor_m=request.goal_clearance_lower_m)
    record_search(rows=rows,parameters={'base_pose_world_xy_yaw_rad':goals,
        'base_facing_yaw_world':task['base_facing_yaw_world'][:,None].expand_as(goals[...,2]),**metadata},
        checks={'endpoint_clear':admitted,'joint_trajectory_valid':selected_valid},
        scores=preference_scores,
        evaluated={'endpoint_clear':metadata['candidate_generated'],'joint_trajectory_valid':selected_valid},
        selected_index=torch.where(valid,selected,-1),policy='bounded_joint_trajectory_optimization')
    record={name:value[rows,selected] for name,value in metadata.items()}
    record.update(solution.report)
    record.update(sampling_attempts=metadata['candidate_generated'].sum(1),
        route_planning_attempts=solution.report['body_route_candidates'],
        actual_base_normal_standoff_m=torch.where(valid,((goal[:,:2]-(nominal_xy-standoff[:,None]*normal_xy))*normal_xy).sum(-1),0.),
        planning_valid=valid,ideal_joint_candidate_count=distribution.count,
        ideal_height_m=handle_center[:,2]-env.scene.env_origins[:,2],
        sampling_budget_exhausted=~valid&metadata['candidate_generated'].any(1),
        target_retry_budget_exhausted=solution.report['candidate_budget_exhausted'])
    return goal,solution.timeline.poses,valid,record,(solution.timeline,solution.commands,valid,solution.report)



def _door_body_names(env, row):
    resolver = getattr(env.door, 'body_names_for_env', None)
    return list(resolver(row) if resolver is not None else env.door.body_names)


def completion_door_boxes(env, row, body_state):
    """Project each authored collider bound using the frozen rigid-body poses."""
    from pxr import Usd, UsdPhysics
    from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
    from gr00t.rl.robot_control.robot_collision_model import collider_boxes
    from gr00t.rl.robot_control.motion_math import _quat_rotate

    stage = env.sim.stage
    root = stage.GetPrimAtPath(_resolved_door_prim_path(env, row))
    names = _door_body_names(env, row)
    signs = body_state.new_tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    clouds = []
    for body in Usd.PrimRange(root):
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if body.GetName() not in names:
            raise ValueError('Unmapped door rigid body: ' + str(body.GetPath()))
        parts = [part for part in collider_boxes(stage, body, relative_to=body)
                 if part[0] == body.GetName()]
        if not parts:
            continue
        import numpy as np
        center = body_state.new_tensor(np.stack([part[1] for part in parts]))
        axes = body_state.new_tensor(np.stack([part[2] for part in parts]))
        half = body_state.new_tensor(np.stack([part[3] for part in parts]))
        local = center[:, None] + torch.einsum('bij,bkj->bki', axes, signs[None] * half[:, None])
        pose = body_state[names.index(body.GetName())]
        q = pose[None, None, 3:7].expand(*local.shape[:-1], 4)
        world = _quat_rotate(q.reshape(-1, 4), local.reshape(-1, 3)).reshape_as(local)
        clouds.append(world + pose[:3] - env.scene.env_origins[row])
    # Fixed scene colliders have no rigid-body pose and keep their authored pose.
    static = [part for part in collider_boxes(stage, root,
              relative_to=stage.GetPrimAtPath(f'/World/envs/env_{row}')) if not part[0]]
    if static:
        import numpy as np
        center = body_state.new_tensor(np.stack([part[1] for part in static]))
        axes = body_state.new_tensor(np.stack([part[2] for part in static]))
        half = body_state.new_tensor(np.stack([part[3] for part in static]))
        clouds.append(center[:, None] + torch.einsum('bij,bkj->bki', axes, signs[None] * half[:, None]))
    if not clouds:
        raise ValueError('No enabled door colliders at approach completion')
    return torch.cat(clouds)


def completion_geometry(env, fsm, routes):
    """Export the exact accepted frame, before other rows' subsequent physics."""
    import numpy as np

    roots, joints = fsm.approach_completion_roots, fsm.approach_completion_joints
    model = env._shared_robot_collision_model
    center, axes = model.local_boxes(joints)
    signs = center.new_tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = center[:, :, None] + torch.einsum(
        "nbij,bkj->nbki", axes, signs[None] * model.half[:, None]
    )
    from gr00t.rl.robot_control.motion_math import _quat_rotate

    q = roots[:, None, None, 3:7].expand(*corners.shape[:-1], 4)
    world = _quat_rotate(q.reshape(-1, 4), corners.reshape(-1, 3)).reshape_as(corners)
    world += roots[:, None, None, :3]
    centers, door_axes, half = env._door_reset_obstacles
    from gr00t.rl.robot_control.precision import planning_tensor
    centers, door_axes, half = planning_tensor((centers, door_axes, half))
    door_corners = centers[:, :, None] + torch.einsum(
        "nbij,nbkj->nbki", door_axes, signs[None, None] * half[:, :, None]
    )
    result = {}
    for row in torch.where(fsm.stage == int(fsm.Stage.SUCCESS))[0].cpu().tolist():
        origin = env.scene.env_origins[row]
        root = roots[row].clone()
        root[:3] -= origin
        result[row] = dict(
            robot_corners=(world[row] - origin).cpu().numpy(),
            door_corners=completion_door_boxes(env, row, fsm.approach_completion_door_bodies[row]).cpu().numpy(),
            door_reset_corners=door_corners[row].cpu().numpy(),
            door_body_state_w=fsm.approach_completion_door_bodies[row].cpu().numpy(),
            door_body_names=np.asarray(_door_body_names(env, row)),
            env_origin=origin.cpu().numpy(),
            root=root.cpu().numpy(),
            joints=joints[row].cpu().numpy(),
            route_scene_xy=(routes[row, :, :2] - origin[:2]).cpu().numpy(),
        )
    return result
