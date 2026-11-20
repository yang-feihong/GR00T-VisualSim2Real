"""GPU station sampling and prospective first-insertion path validation."""

import math
from types import SimpleNamespace

import torch
from legged_gym.utils.ee_steady_inverse_gpu import (
    _quaternion_multiply_wxyz,
    batched_steady_ee_inverse_no_gravity,
)

from gr00t.rl.auto_open.first_pull_entry import plan_first_pull_entry
from gr00t.rl.auto_open.pull_entry_gpu import _matrix_quat
from gr00t.rl.auto_open.pull_station import robot_motion_envelope
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.robot_control.precision import PLANNING_DTYPE


def station_scene_clear(env, state, scene, rows, xy, yaw):
    """Shared sampled/arrived station check against finite scene colliders."""
    from gr00t.rl.robot_control.pose_collision import (
        RobotPoseCollision, approach_pose_collision_margin, ROUTE_SAMPLING_RESOLUTION_M)
    scene.update(state)
    checker=RobotPoseCollision.from_env(env,state,scene)
    checker.margin=approach_pose_collision_margin(state['root_states'])
    poses=torch.cat((xy,yaw[...,None]),-1)
    owners=rows[:,None].expand(xy.shape[:2])
    return checker.clear(owners.reshape(-1),poses.reshape(-1,3),
        sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2).reshape(xy.shape[:2])


def station_candidates(hinge, normal, tangent, frame_edge, wall_front, uniform, config, *, start_xy_world=None, start_angle_deg=None, door_width_m=None, clearance_m=None):
    """Map the prior in the supplied edge/plane frame (runtime: closed panel free edge)."""
    from gr00t.rl.auto_open.gap_stance_sampling import sample_gap_stances

    start_local = None
    if start_xy_world is not None:
        origin = hinge[:, :2] + frame_edge[:, None]*tangent + wall_front[:, None]*normal[:, :2]
        relative = start_xy_world-origin
        start_local = torch.stack(((relative*normal[:, :2]).sum(-1),
                                   (relative*tangent).sum(-1)), -1).to(uniform)
    kwargs = {} if start_angle_deg is None else dict(start_angle_deg=start_angle_deg)
    if door_width_m is not None:
        kwargs['width_m'] = door_width_m
    if clearance_m is not None:
        kwargs['clearance_m'] = clearance_m
    local = sample_gap_stances(uniform[..., 0], start_local, **kwargs)
    xy, yaw = station_local_to_world(hinge, normal, tangent, frame_edge, wall_front, local)
    return xy, yaw, local


def station_local_to_world(hinge, normal, tangent, frame_edge, wall_front, local):
    """Map intact tuples to either mirrored door side without changing support."""
    origin = hinge[:, :2] + frame_edge[:, None] * tangent + wall_front[:, None] * normal[:, :2]
    xy = origin[:, None] + local[..., :1] * normal[:, None, :2] + local[..., 1:2] * tangent[:, None]
    angle = torch.deg2rad(local[..., 2])
    forward = (
        angle.cos()[..., None] * normal[:, None, :2] + angle.sin()[..., None] * tangent[:, None]
    )
    yaw = torch.atan2(forward[..., 1], forward[..., 0])
    return xy, yaw


def station_clearances(
    root, bodies, points, body_indices, xy, yaw, normal, tangent, hinge, frame_edge, wall_front
):
    envelope = robot_motion_envelope(root, bodies, points, body_indices).flatten(1, 2)
    c, s = yaw.cos()[..., None], yaw.sin()[..., None]
    x, y = envelope[:, None, :, 0], envelope[:, None, :, 1]
    offset = torch.stack((c * x - s * y, s * x + c * y), -1)
    relative = xy[:, :, None] + offset - hinge[:, None, None, :2]
    wall = (relative * normal[:, None, None, :2]).sum(-1).amin(-1) - wall_front[:, None]
    frame = (relative * tangent[:, None, None]).sum(-1).amin(-1) - frame_edge[:, None]
    return wall, frame


def first_insertion_residuals(
    cache,
    state,
    rows,
    xy,
    yaw,
    clearance_safe,
    pose_grid,
    arm_ids,
    joint_limits,
    frame_edge,
    wall_front,
    hardware_z,
    config,
    goal_reference=None,
):
    """Endpoint-only precheck over the same full-circle target family as insertion.

    No radial ingress path is imposed here. The stage planner subsequently
    searches a shared EE route to the selected collision-free goal.
    """
    from gr00t.rl.auto_open.pull_insert_planning import closed_geometry, insertion_targets
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets

    shape = (*clearance_safe.shape, len(pose_grid))
    position_error = xy.new_full(shape, torch.inf, dtype=PLANNING_DTYPE)
    orientation_error = torch.full_like(position_error, torch.inf)
    owner, station = torch.where(clearance_safe)
    for begin in range(0, len(owner), 16):
        group, candidate = owner[begin:begin+16], station[begin:begin+16]
        env_ids = rows[group]
        roots = state['root_states'][env_ids].clone()
        w,x,y,z = roots[:,3:7].unbind(-1)
        old_yaw = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        half = .5*(yaw[group,candidate]-old_yaw)
        zero = torch.zeros_like(half)
        turn = torch.stack((half.cos(),zero,zero,half.sin()),-1)
        roots[:,3:7] = _quaternion_multiply_wxyz(turn,roots[:,3:7])
        roots[:,:2] = xy[group,candidate]
        arms = state['dof_pos'][env_ids][:,arm_ids]
        ee,rotation,_ = b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],arms)
        geometry,tip = closed_geometry(cache,state,env_ids,cache.target_scene)
        local_cache = SimpleNamespace(**{name:getattr(cache,name)[env_ids]for name in (
            'hinge_world','door_normal','tangent','panel_width','panel_center',
            'panel_half_thickness','hinge_axis_sign','hinge_idx')})
        hypothetical = dict(root_states=roots,ee_pos=ee,ee_orn=_matrix_quat(rotation),
                            door_joint_position=state['door_joint_position'][env_ids])
        reference = None
        if goal_reference is not None:
            origin,quat,offset = (v[env_ids].clone()for v in goal_reference)
            origin[:,:2] += roots[:,:2]-state['root_states'][env_ids,:2]
            reference = (origin,_quaternion_multiply_wxyz(turn,quat),offset)
        samples = dict(height_m=pose_grid[None,:,0].expand(len(group),-1),
                       insertion_m=pose_grid[None,:,1].expand(len(group),-1))
        targets = insertion_targets(local_cache,hypothetical,torch.arange(len(group),device=xy.device),
            samples,tip,geometry,frame_edge_m=frame_edge[group],hardware_height_bounds=hardware_z[group],
            config=config,goal_reference=reference)
        oi,attempt = torch.where(targets['feasible'])
        if not len(oi):continue
        result = solve_pose_targets(targets['endpoint'][oi,attempt],targets['orientation'][oi,attempt],
            base_position_world=roots[oi,:3],base_orientation_world_xyzw=roots[oi][:,[4,5,6,3]],
            initial_arm_joint_positions=arms[oi],joint_limits=joint_limits)
        p = result.position_error.norm(dim=-1)
        a = 2*torch.asin(result.orientation_error.norm(dim=-1).clamp(0,1))
        per_pose = attempt//(targets['orientation'].shape[1]//len(pose_grid))
        # Keep the best paired residual; never combine position from one yaw
        # with orientation from a different yaw to manufacture a feasible goal.
        score = torch.maximum(p/config.position_tolerance_m,a/math.radians(1))
        flat = oi*len(pose_grid)+per_pose
        best = p.new_full((len(group)*len(pose_grid),),torch.inf).scatter_reduce_(0,flat,score,reduce='amin')
        request = torch.arange(len(score),device=xy.device)
        choice = torch.full(best.shape,len(score),device=xy.device,dtype=torch.long)
        winners = score == best[flat]
        choice.scatter_reduce_(0,flat[winners],request[winners],reduce='amin')
        exists = choice<len(score)
        bp = p.new_full(best.shape,torch.inf);ba = a.new_full(best.shape,torch.inf)
        bp[exists],ba[exists]=p[choice[exists]],a[choice[exists]]
        position_error[group,candidate] = bp.reshape(len(group),-1).to(position_error)
        orientation_error[group,candidate] = ba.reshape(len(group),-1).to(orientation_error)
    feasible = (position_error<=config.position_tolerance_m)&(orientation_error<=math.radians(1))
    return feasible,position_error,orientation_error
