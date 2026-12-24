"""One real recorded control step, without task planning or success admission.

Uses the production collector, contact audit, writer and trajectory replay.
All resulting episodes remain diagnostic quarantine, regardless of geometry.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def run_one_step(args, runner):
    from gr00t.rl.auto_open.runtime import _control_state_to_host, _slice_all_control_states
    from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
    from gr00t.rl.auto_open.io import door_asset_stage_snapshot, standard_simulation_provenance
    from gr00t.rl.simulator.isaacsim.asset_provenance import usd_json_value
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    from gr00t.rl.data_collection.contact_audit import SubstepContactAudit
    from gr00t.rl.data_collection.dataset import DatasetWriter
    from gr00t.rl.data_collection.door_acceptance import evaluate_door_episode
    from gr00t.rl.data_collection.provenance import ProvenanceStore

    env = runner.env
    env.reset()
    env.robot.update(0.)
    env.door.update(0.)
    # Establish the actual lock/hinge limits before capturing t[0], without
    # advancing time or requiring a locomotion warm-up to pass.
    env.scene_assembly.apply_physics()
    runner.obs = env.get_observations()
    state = runner.get_control_state()
    before = _slice_all_control_states(_control_state_to_host(state, env.num_envs), env.num_envs)
    joint_names = list(env.door.data.joint_names)
    audit = SubstepContactAudit.create(env)
    collectors = []
    snapshots = []
    randomizations = []
    origins = env.scene.env_origins.detach().cpu().tolist()
    high = torch.cat((env.commands[:, :3], state['ee_goal_cart_local'],
                      env.ee_goal_orn_delta_rpy, env.gripper_pos_targets), dim=1).detach().cpu().numpy()
    for row, seed in enumerate(args.episode_seeds):
        shard = Path(args.dataset_dir)/f'episode-seed{seed}'
        prim = env.sim.stage.GetPrimAtPath(_resolved_door_prim_path(env, row))
        snapshots.append(door_asset_stage_snapshot(env.sim.stage, prim, store=ProvenanceStore(shard)))
        randomizations.append(usd_json_value(dict(prim.GetMetadata('customData') or {})))
        normal = np.asarray(env.vlnverse_doorways[row]['normal_xy'], dtype=np.float32)
        sign = 1. if env.vlnverse_robot_sides[row] == 'positive_x' else -1.
        door = SimpleNamespace(hinge_idx=joint_names.index('hinge_joint'),
            handle_joint_idx=joint_names.index('handle_joint'), latch_joint_idx=-1,
            middle_arm_joint_target=np.asarray(env.cfg.doorman_arm_joint_init_center),
            initial_door_root=before[row]['door_root_pose_w'][0],
            door_forward=np.r_[-sign*normal, 0.])
        collectors.append(AutoOpenStandardEpisodeCollector(runner, door,
            episode_index=0, seed=seed, capture_images=False, camera_mode='none',
            env_id=row, contact_audit=audit, ee_recording_mode=args.ee_recording_mode))
    audit.attach()
    try:
        audit.begin_tick()
        for row, collector in enumerate(collectors):
            collector.capture_before_step(before[row], high[row], stage_name='APPROACH_HANDLE',
                                          door_gap_m=0., begin_contact_tick=False)
        result = runner.step_once(sleep=False)
        contacts = audit.end_tick_by_env()
        after = _slice_all_control_states(_control_state_to_host(result['state'], env.num_envs), env.num_envs)
        for row, collector in enumerate(collectors):
            collector.complete_after_step({'state': after[row]}, contacts=contacts.get(row, ()),
                                         joint_mode=bool(env.teleop_arm_joint_control_mask[row]))
    finally:
        audit.detach()
    for row, (seed, collector) in enumerate(zip(args.episode_seeds, collectors)):
        episode = collector.finish(acceptance_reasons=('workflow_validation_only',), provenance=dict(
            workflow_validation_only=True, seed=int(seed),
            scene_brightness=env.scene_brightness[row],
            arm_appearance=args.arm_appearances.get(int(seed)),
            basket_appearance=args.basket_appearances.get(int(seed)),
            vlnverse_doorway=env.vlnverse_doorways[row],
            batch_scene_origin_m=origins[row], door_asset=snapshots[row],
            door_randomization=randomizations[row], images_enabled=False, camera_mode='none',
            camera_mount_randomization={}, contact_audit=audit.description))
        episode.task = dict(kind='door_open', variant=args.door_motion, operation='open')
        episode.outcome = dict(execution_status='finished', task_success=None,
                               terminal_success=False, requested_terminal_stage='workflow_validation')
        episode.diagnostics['control_sources'] = ['expert'] * len(episode.action)
        collector.close()
        writer = DatasetWriter(Path(args.dataset_dir)/f'episode-seed{seed}',
            acceptance=evaluate_door_episode, camera_calibration={'audit_only': True},
            simulation_provenance=standard_simulation_provenance(args, runner, seed))
        if writer.write_episode(episode):
            raise RuntimeError('Diagnostic control step was incorrectly accepted as training data')
        writer.finalize()
    summary = dict(workflow_validation_only=True, control_steps=1, task_evaluation_performed=False,
                   num_envs=env.num_envs, episode_seeds=args.episode_seeds, successes=0)
    (Path(args.output_dir)/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (Path(args.output_dir)/'progress.txt').write_text('stage=FLOW_VALIDATION_COMPLETE control_steps=1\n')
    print('[flow-validation] recorded one real control step; no task planning or stability admission', flush=True)
    return 0
