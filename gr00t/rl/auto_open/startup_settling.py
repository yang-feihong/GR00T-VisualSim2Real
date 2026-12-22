"""Observe a supported, settled robot before predicting its approach motion."""
from gr00t.rl.startup_timing import startup_phase
import torch
from gr00t.rl.robot_control.initial_stability import INITIALIZATION_POLICY



def supported_reset_clearance(env, state):
    from gr00t.rl.robot_control.initialization_safety import supported_robot_clearance, robot_contact_clear
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    model=getattr(env,'_door_robot_reset_geometry',None)
    if model is None:
        from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel
        model=env._door_robot_reset_geometry=RobotCollisionModel(list(env.robot.joint_names),env.device)
    origins=env.scene.env_origins
    local={**state,'root_states':state['root_states'].clone()}
    local['root_states'][:,:3]-=origins
    obstacles=BoxSceneCollision(*env._door_reset_obstacles)
    def clear(rows,corners,margin):
        result=obstacles.clear(rows,corners,margin)
        if getattr(env,'_sample_room_door_reset',None) is not None:
            # Scene geometries are in scene-local coordinates; source door is
            # excluded there and checked by the same OBB adapter above.
            for room,owners in env.vlnverse_clearance._room_geometries():
                subset=torch.isin(rows,torch.as_tensor(owners,device=rows.device))
                if bool(subset.any()):
                    result[subset] &= room.clear(corners[subset],margin=margin)
        return result
    accepted=supported_robot_clearance(model,local,clear,
        ground_z=local['root_states'].new_zeros(len(origins)))
    names=state.get('contact_body_names', list(env.contact_sensor.body_names))
    return accepted & robot_contact_clear(state,names)


def _reject_and_reset(env, rows, attempt, capacity):
    """Discard a failed initialization before task/planner construction."""
    if hasattr(env,'_doorman_reset_sample'):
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


@startup_phase('physics.initial_settling')
def settle_initial_robot(runner, *, max_steps=INITIALIZATION_POLICY.warmup_steps,
                         max_reinitializations=INITIALIZATION_POLICY.attempts-1):
    from gr00t.rl.robot_control.initial_stability import settle_robot_initialization
    def reset(runner,rows,attempt,capacity):
        _reject_and_reset(runner.env,rows,attempt,capacity)
        runner.obs=runner.env.get_observations()
    return settle_robot_initialization(runner,collision_check=supported_reset_clearance,
        reset_rows=reset,max_steps=max_steps,max_reinitializations=max_reinitializations)
