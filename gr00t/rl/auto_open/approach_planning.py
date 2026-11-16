"""Opening target semantics over the shared passive pose/route planner."""

import torch

from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
from gr00t.rl.robot_control.motion_planning import RobotPoseCollision, sample_pose_routes
from gr00t.rl.robot_control.scene_collision import (
    CompositeSceneCollision,
    MeshSceneCollision,
    authored_subtree_collision,
)

APPROACH_TARGET_BUDGET = 50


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


def approach_scene_collision(env, *, include_panel=False):
    """Snapshot obstacles; only approach prediction excludes the panel by default."""
    from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
    parts = [authored_subtree_collision(
        env.sim.stage,
        [env.sim.stage.GetPrimAtPath(_resolved_door_prim_path(env, row))
         for row in range(env.num_envs)],
        env.scene.env_origins, predicate=None if include_panel else _approach_obstacle)]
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


def plan_approach(env, state, nominal_xy, normal_xy, hinge_xy, seeds, *,
                  standoff, handle_center, motion):
    roots = state["root_states"]
    nominal_xy,normal_xy,hinge_xy,standoff = (
        value.to(roots) for value in (nominal_xy,normal_xy,hinge_xy,standoff))
    start = torch.cat((roots[:, :2], _yaw_from_wxyz(roots[:, 3:7])[:, None]), -1)
    checker = RobotPoseCollision.from_env(env, state, approach_scene_collision(env))
    from gr00t.rl.auto_open.coupled_approach import arm_mask
    from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    model = env._shared_robot_collision_model
    keep = ~arm_mask(model, env)
    checker.corners = checker.corners[:,keep]
    checker.nonfoot = checker.nonfoot[keep]
    checker.radius = checker.corners[...,:2].norm(dim=-1).amax((1,2))
    distribution = JointStanceDistribution(handle_center[:,2]-env.scene.env_origins[:,2], motion)
    region_valid = distribution.valid
    tangent = torch.stack((-normal_xy[:,1],normal_xy[:,0]),-1)
    hinge_sign = torch.where(((hinge_xy-handle_center[:,:2])*tangent).sum(-1)>=0,1.,-1.)
    delta = start[:, :2] - handle_center[:, :2]
    distribution.prefer_forward_margin(torch.stack(
        ((delta*normal_xy).sum(-1), hinge_sign*(delta*tangent).sum(-1)), -1))
    rows = torch.arange(len(roots), device=roots.device)
    def sample(pending, attempt):
        u = episode_uniform(seeds[pending],0x43504C44+attempt*104729,1,lanes=1)[:,0,0].to(roots)
        values, candidate, rate = distribution.sample(pending, u)
        x,y,alpha = values.unbind(-1)
        xy = handle_center[pending,:2]+x[:,None]*normal_xy[pending]+(hinge_sign[pending]*y)[:,None]*tangent[pending]
        yaw = torch.atan2(-normal_xy[pending,1],-normal_xy[pending,0])-hinge_sign[pending]*torch.deg2rad(alpha)
        pose = torch.cat((xy,yaw[:,None]),-1)
        pose[~region_valid[pending]] = torch.nan
        return pose, dict(ideal_coordinates=values, ideal_region_available=region_valid[pending],
                          ideal_joint_candidate_index=candidate, ideal_joint_candidate_rate=rate)

    # A target is accepted only after both planners succeed on the same route.
    from gr00t.rl.auto_open.coupled_approach import CoupledRouteAcceptance
    acceptance = CoupledRouteAcceptance(env, state, approach_scene_collision(env, include_panel=True))
    goal, routes, valid, record = sample_pose_routes(
        checker, rows, start, sample, max_attempts=APPROACH_TARGET_BUDGET,
        route_acceptor=acceptance)
    grasp_xy = nominal_xy-standoff[:, None]*normal_xy
    record.update(
        actual_base_normal_standoff_m=torch.where(
            valid, ((goal[:, :2]-grasp_xy)*normal_xy).sum(-1), 0.),
        planning_valid=valid, ideal_joint_candidate_count=distribution.count,
        ideal_height_m=handle_center[:,2]-env.scene.env_origins[:,2])
    env.approach_collision_prediction = checker
    plan = acceptance.finish()
    record.update(plan[3])
    record['target_retry_budget_exhausted'] = ~valid & (record['sampling_attempts'] >= APPROACH_TARGET_BUDGET)
    return goal, routes, valid, record, plan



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


def write_completion_geometry(env, fsm, seeds, output_dir, routes):
    """Export the exact accepted frame, before other rows' subsequent physics."""
    import json
    from pathlib import Path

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
    for row in torch.where(fsm.stage == int(fsm.Stage.SUCCESS))[0].cpu().tolist():
        directory = Path(output_dir) / f"seed_{seeds[row]}"
        origin = env.scene.env_origins[row]
        root = roots[row].clone()
        root[:3] -= origin
        np.savez_compressed(
            directory / "approach_completion_geometry.npz",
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
        records = getattr(env, "vlnverse_doorways", None)
        if records is not None:
            (directory / "approach_scene_record.json").write_text(
                json.dumps(records[row], ensure_ascii=False, indent=2)
            )
