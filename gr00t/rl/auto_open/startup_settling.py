"""Observe a supported, settled robot before predicting its approach motion."""
import time
import torch

from gr00t.rl.robot_control.acceptance import TensorStabilityWindow


def supported_reset_clearance(env, state):
    """Reapply the native reset predicate at the actual supported 6D pose.

    This scope is the randomized native DoorMan sampler. Room resets retain
    their separate initialization contract. No margin or physical parameter
    is added: the original reset collider/OBB and ground predicates are reused.
    """
    cfg = getattr(env, 'cfg', None)
    if (not getattr(cfg, 'enable_doorman_scene', False)
            or not getattr(cfg, 'doorman_randomize_robot_init', False)
            or getattr(env, '_sample_room_door_reset', None) is not None):
        return None
    from gr00t.rl.robot_control.kinematics import _axis_rotation, quaternion_xyzw_to_matrix
    from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz

    model = env._door_robot_reset_geometry
    roots = state['root_states'].double()
    center, axes = model.local_boxes(state['dof_pos'].double())
    yaw = _yaw_from_wxyz(roots[:, 3:7])
    yaw_rotation = _axis_rotation(yaw, 2, roots.dtype)
    actual_rotation = quaternion_xyzw_to_matrix(roots[:, [4, 5, 6, 3]])
    residual = yaw_rotation.transpose(-1, -2) @ actual_rotation
    center = (residual[:, None] @ center[..., None]).squeeze(-1)
    axes = residual[:, None] @ axes
    local_root = roots[:, :3] - env.scene.env_origins.double()
    rows = torch.arange(len(roots), device=roots.device)
    return model.collision_free(local_root, yaw, rows, (center, axes),
                                env._door_reset_obstacles)


def _reject_and_reset(env, rows, attempt, capacity):
    """Discard a failed initialization before task/planner construction."""
    sample = env._doorman_reset_sample
    if not hasattr(env, '_doorman_rejected_reset_poses'):
        env._doorman_rejected_reset_poses = sample.new_zeros((env.num_envs, capacity, 4))
        env._doorman_rejected_reset_valid = torch.zeros(
            (env.num_envs, capacity), device=sample.device, dtype=torch.bool)
    env._doorman_rejected_reset_poses[rows, attempt] = sample[rows]
    env._doorman_rejected_reset_valid[rows, attempt] = True
    env._reset_idx(rows)
    # Match DirectRLEnv.reset's kinematics/observation refresh, for these rows.
    env.scene.write_data_to_sim()
    env.sim.forward()
    env._set_teleop_arm_control_mode('joint', env_ids=rows)
    env._sync_teleop_arm_joint_targets_to_current_pose(rows)
    synchronize = getattr(env, 'synchronize_rgb_cameras_after_reset', None)
    if synchronize is not None:
        synchronize()


def settle_initial_robot(runner, *, max_steps=200, max_reinitializations=3):
    """Hold the initial arm in joint mode while the zero-base policy settles.

    This runs before any task EE command or planner exists. The first later
    joint-to-EE transition can therefore use the settled measured pose. Task
    stage budgets, collision distances and physical parameters are unchanged.
    """
    initial = runner.get_control_state()
    env = runner.env
    env._set_teleop_arm_control_mode('joint')
    state = runner.get_control_state()
    rows = torch.arange(env.num_envs, device=env.device)
    start = time.perf_counter()
    attempts, total_steps = [], 0
    for attempt in range(max_reinitializations + 1):
        window = TensorStabilityWindow(env.num_envs, env.device)
        streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        for step in range(max_steps + 1):
            root = state['root_states']
            linear = root[:, 7:10].norm(dim=-1)
            angular = root[:, 10:13].norm(dim=-1)
            arm_stable, position_span, orientation_span = window.update(state, rows)
            stable = (torch.isfinite(root).all(-1) & (linear < .05)
                      & (angular < .05) & arm_stable)
            streak = torch.where(stable, streak + 1, torch.zeros_like(streak))
            ready = streak >= 10
            if bool(ready.all()) or step == max_steps:
                break
            runner.step_once(sleep=False)
            state = runner.get_control_state()
        total_steps += step
        clear = supported_reset_clearance(env, state) if bool(ready.all()) else None
        if clear is not None:
            ready &= clear
        rejected = rows[~clear] if clear is not None else rows[:0]
        record = dict(policy_steps=step, collision_rejected_env_ids=rejected.cpu().tolist(),
                      supported_pose_checked=clear is not None)
        if len(rejected):
            record['rejected_reset_samples'] = env._doorman_reset_sample[rejected].cpu().tolist()
        attempts.append(record)
        if (bool(ready.all()) or not len(rejected)
                or attempt == max_reinitializations):
            break
        _reject_and_reset(env, rejected, attempt, max_reinitializations)
        runner.obs = env.get_observations()
        state = runner.get_control_state()
    report = dict(
        scope='Preplanning policy settling and supported native reset collision certification; '
              'failed initialization draws retried before any task EE command.',
        ready=bool(ready.all()), extra_policy_steps=total_steps,
        initialization_attempts=attempts,
        max_policy_steps_per_attempt=max_steps,
        max_reinitializations=max_reinitializations,
        host_wall_s=time.perf_counter() - start,
        unresolved_env_ids=rows[~ready].cpu().tolist(),
        initial_root_states=initial['root_states'].cpu().tolist(),
        settled_root_states=root.cpu().tolist(),
        linear_speed_max_m_s=float(linear.max()),
        angular_speed_max_rad_s=float(angular.max()),
        EE_position_span_max_m=float(position_span.max()),
        EE_orientation_span_max_rad=float(orientation_span.max()),
    )
    return state, report
