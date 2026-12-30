"""Vectorized Isaac Sim execution runtime for the AutoOpen stage controller."""

from gr00t.rl.data_collection.robot_targets import _target_height_invariant_poses_gpu
from gr00t.rl.data_collection.progress import _write_stage_progress

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from legged_gym.scripts.manip_loco_interface import ManipLoco_Policy
from gr00t.rl.scene_layout import DOOR_ENV_SPACING_M

from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
from gr00t.rl.apps.manipulation_cli import LOWLEVEL_ROOT
from gr00t.rl.auto_open.approach_planning import plan_approach
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.auto_open.geometry import (
    _batched_panel_finger_clearance_gpu,
    _make_batched_geometry_cache,
    _resolved_door_prim_path,
    initial_approach_clearance_gpu,
)
from gr00t.rl.auto_open.io import (
    door_asset_stage_snapshot as _door_asset_stage_snapshot,
)
from gr00t.rl.simulator.isaacsim.asset_provenance import usd_json_value
from gr00t.rl.auto_open.io import standard_simulation_provenance as _standard_simulation_provenance
from gr00t.rl.auto_open.lifecycle import reset_controller
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.robot_control.utils import as_numpy as _as_np
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.task_runtime import BatchedTaskLoop
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_norm,
)


def _slice_control_state(state, env_id, num_envs):
    """Return a one-environment view while preserving shared name metadata."""
    sliced = {}
    for key, value in state.items():
        if (
            (torch.is_tensor(value) or isinstance(value, np.ndarray))
            and value.ndim > 0
            and value.shape[0] == num_envs
        ):
            sliced[key] = value[env_id : env_id + 1]
        else:
            sliced[key] = value
    return sliced


def _slice_all_control_states(state, num_envs):
    """Materialize rows for initialization and audit serialization."""
    return [_slice_control_state(state, env_id, num_envs) for env_id in range(num_envs)]


def _control_state_to_host(state, num_envs):
    """Copy observations for initialization or output, never online planning."""
    hosted = {}
    for key, value in state.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == num_envs:
            hosted[key] = value.detach().cpu().numpy()
        else:
            hosted[key] = value
    return hosted


def _episode_runtime_diagnostics(
    args,
    controller,
    runner,
    state,
    env_id,
    seed,
    step_count,
    max_finger_force,
    max_abs_hinge_speed,
    initial_root_state,
    initial_dof_position,
    initial_policy_observation,
    first_low_level_action,
):
    door_path = _resolved_door_prim_path(runner.env, env_id)
    door_prim = runner.env.sim.stage.GetPrimAtPath(door_path)
    door_randomization = usd_json_value(dict(door_prim.GetMetadata("customData") or {}))
    arm_joint_ids = _as_np(runner.env.arm_joint_ids).astype(int)
    env_origin = _as_np(runner.env.scene.env_origins)[env_id]
    initial_root_local = initial_root_state.copy()
    initial_root_local[:3] -= env_origin
    arm_retract_records = controller.arm_retract_randomization_records
    arm_retract_evaluated = sum(
        int(record["evaluated_candidates"]) for record in arm_retract_records
    )
    arm_retract_unreachable = sum(
        int(record["unreachable_candidates"]) for record in arm_retract_records
    )
    arm_retract_resampled = sum(
        int(record["rejected_before_acceptance"]) for record in arm_retract_records
    )
    metadata = {
        "schema_version": "doorman_boundary_v1",
        "seed": seed,
        "batch_env_id": env_id,
        "batch_seed": int(args.seed),
        "success": controller.stage.name == "SUCCESS",
        "failure_reason": controller.failure_reason,
        "failure_stage": controller.failure_stage,
        "failure_detected_stage": getattr(controller, 'failure_detected_stage', None),
        "failure_phase": getattr(controller, 'failure_phase', None),
        "acceptance_diagnostics": controller.last_acceptance_diagnostics,
        "stage_exit_diagnostics": controller.stage_exit_diagnostics,
        "target_noise": controller.target_noise.metadata(),
        "arm_retract_randomization": {
            "base_pose_local": controller.arm_retract_pose_local.tolist(),
            "position_radius_m": float(controller.arm_retract_position_noise_radius_m),
            "rotation_bound_deg": float(controller.arm_retract_rotation_noise_deg),
            "entries": arm_retract_records,
            "evaluated_candidates": arm_retract_evaluated,
            "unreachable_candidates": arm_retract_unreachable,
            "rejected_before_acceptance": arm_retract_resampled,
            "unreachable_frequency": (
                arm_retract_unreachable / arm_retract_evaluated if arm_retract_evaluated else 0.0
            ),
        },
        "camera": {"enabled": False, "names": [], "frame_count": {}},
        "scene": {
            "door_prim_path": door_path,
            "robot_side": controller.robot_side,
            "arm_appearance": getattr(args, "arm_appearances", {}).get(int(seed)),
            "basket_appearance": getattr(args, "basket_appearances", {}).get(int(seed)),
            "door_randomization": door_randomization,
            "vlnverse_doorway": (runner.env.vlnverse_doorways[controller.env_id]
                                 if hasattr(runner.env,'vlnverse_doorways') else None),
        },
        "robot_state": {
            "initial_approach_clearance": controller.initial_approach_clearance,
            "initial_settling": getattr(controller, "initial_settling", None),
            "initial_base_pose_w": initial_root_state.tolist(),
            "initial_base_pose_env": initial_root_local.tolist(),
            "initial_arm_joint_position": initial_dof_position[arm_joint_ids].tolist(),
            "initial_gripper_position": float(
                initial_dof_position[int(runner.env.gripper_joint_ids[0].item())]
            ),
        },
        "consistency_signature": {
            "initial_policy_observation": initial_policy_observation.tolist(),
            "first_low_level_action": first_low_level_action.tolist(),
        },
        "result": {
            "final_stage": controller.stage.name,
            "requested_terminal_stage": args.terminal_stage,
            "door_open_io": args.doorman_door_open_io,
            "steps": int(step_count),
            "max_finger_force_n": float(max_finger_force),
            "max_abs_hinge_speed_deg_s": math.degrees(max_abs_hinge_speed),
        },
    }
    return metadata


def _finish_standard_collection(
    args,
    *,
    collector,
    controller,
    runner,
    episode_seed,
    dataset_dir,
    initial_root_state,
    initial_dof_position,
    initial_gripper_position,
    door_randomization,
    door_asset_snapshot,
    terminal_writer=None,
):
    success = controller.stage.name == "SUCCESS"
    interruption = getattr(controller, 'collection_interruption', None)
    reasons = ('manual_abort',) if interruption is not None else (
        ()
        if success
        else (
            f"autoopen_failure:{controller.failure_stage or controller.stage.name}:"
            f"{controller.failure_reason or 'unknown'}",
        )
    )
    if getattr(args, 'workflow_validation', False):
        reasons = (*reasons, 'workflow_validation_only')
    episode = collector.finish(
        acceptance_reasons=reasons,
        provenance={
            "workflow_validation_only": bool(getattr(args, 'workflow_validation', False)),
            "seed": episode_seed,
            "scene_brightness": runner.env.scene_brightness[controller.env_id],
            "arm_appearance": getattr(args, "arm_appearances", {}).get(int(episode_seed)),
            "basket_appearance": getattr(args, "basket_appearances", {}).get(int(episode_seed)),
            "initial_root_pose_w": initial_root_state.tolist(),
            "initial_dof_position": initial_dof_position.tolist(),
            "initial_gripper_position": float(initial_gripper_position),
            "initial_approach_clearance": controller.initial_approach_clearance,
            "initial_settling": getattr(controller, "initial_settling", None),
            "door_randomization": door_randomization,
            "vlnverse_doorway": (runner.env.vlnverse_doorways[controller.env_id]
                                 if hasattr(runner.env,'vlnverse_doorways') else None),
            "door_asset": door_asset_snapshot,
            "camera_mount_randomization": dict(
                getattr(args, "camera_mount_randomizations", {}).get(
                    int(episode_seed), args.camera_mount_randomization
                )
                or {}
            ),
            "contact_audit": collector.contact_view_description,
            "robot_joint_names": list(runner.env.dof_names),
            "batch_scene_origin_m": _as_np(runner.env.scene.env_origins)[controller.env_id].tolist(),
            "gripper_joint_index": int(runner.env.gripper_joint_ids[0].item()),
            "images_enabled": args.collection_camera_mode != "none",
            "camera_mode": args.collection_camera_mode,
        },
    )
    episode.task = {"kind": "door_open", "variant": args.door_motion, "operation": "open"}
    episode.outcome = {"execution_status": "finished", "terminal_success": success,
                       "task_success": success if args.terminal_stage == "SUCCESS" else None,
                       "requested_terminal_stage": args.terminal_stage,
                       "failure_reason": controller.failure_reason, "failure_stage": controller.failure_stage,
                       "failure_detected_stage": getattr(controller, 'failure_detected_stage', None),
                       "failure_phase": getattr(controller, 'failure_phase', None)}
    episode.planning = getattr(controller, "planning_records", ())
    episode.diagnostics = {"trace": getattr(controller, "diagnostic_trace", {}),
                           "completion_geometry": getattr(controller, "completion_geometry", {}),
                           "runtime": getattr(controller, "episode_runtime_diagnostics", {}),
                           "acceptance": controller.last_acceptance_diagnostics,
                           "stage_exit": controller.stage_exit_diagnostics,
                           "pregrasp_pitch": getattr(controller, "pregrasp_pitch_diagnostics", ())}
    if getattr(args, 'dagger', False):
        episode.provenance['dagger'] = dict(task='push', stages=3,
            control_source_file='meta/dagger_control.jsonl', scheduling=args.dagger_mode)
        episode.diagnostics['dagger'] = controller.dagger_diagnostics
        episode.outcome['task_success'] = success
        episode.diagnostics['control_sources'] = controller.dagger_diagnostics['control_sources']
    else:
        episode.diagnostics['control_sources'] = ['expert'] * len(episode.action)
    collector.close()
    from gr00t.rl.data_collection.dataset import DatasetWriter

    camera_calibration = getattr(args, "episode_camera_configs", {}).get(
        int(episode_seed), {"audit_only": True}
    )
    from gr00t.rl.data_collection.door_acceptance import evaluate_door_episode

    writer_kwargs = dict(
        acceptance=evaluate_door_episode,
        camera_calibration=camera_calibration,
        simulation_provenance=_standard_simulation_provenance(args, runner, episode_seed),
    )
    if terminal_writer is None:
        writer = DatasetWriter(dataset_dir, **writer_kwargs)
        writer.write_episode(episode)
        writer.finalize()
    else:
        from copy import deepcopy
        # Controller metadata can still be revisited by batched diagnostic
        # materializers. The writer owns an independent terminal snapshot.
        episode.provenance = deepcopy(episode.provenance)
        episode.diagnostics = deepcopy(episode.diagnostics)
        terminal_writer.submit(episode_seed, episode, dataset_dir=dataset_dir,
                               writer_kwargs=deepcopy(writer_kwargs), interruption=interruption)



def _run_tensor_fsm_loop(
    args,
    *,
    stage_enum,
    runner,
    controllers,
    geometry_cache,
    device_state,
    approach_command_targets,
    approach_fsm,
    approach_planner,
    approach_noise_record,
    coupled_approach_plan,
    initial_root_states,
    initial_dof_positions,
    initial_policy_observations,
    initial_gripper_positions,
    standard_collectors,
    standard_door_randomizations,
    standard_door_asset_snapshots,
    episode_seeds,
):
    """Run the GPU-resident FSM without per-env command/advance calls."""
    Stage = stage_enum
    env = runner.env
    num_envs = len(controllers)
    fsm = approach_fsm
    fsm.install_approach_station(*approach_command_targets[:2])
    root = device_state["root_states"]
    initial_control_roots = root.detach().clone()
    timeline, _, arm_valid, arm_report = coupled_approach_plan
    fsm.approach_trajectory = timeline
    from gr00t.rl.robot_control.coupled_reference import CoupledPosePathBank
    fsm.coupled_approach_ee = CoupledPosePathBank(num_envs,timeline.capacity,env.device)
    planned_rows = torch.where(arm_valid)[0]
    fsm.coupled_approach_ee.install_tensor(planned_rows,
        env.coupled_approach_hi_positions[planned_rows],
        env.coupled_approach_hi_orientations[planned_rows],timeline.length[planned_rows])
    body_available = arm_report['body_route_available']
    from gr00t.rl.robot_control.stages import planning_failure_scope
    if getattr(args, 'dagger', False):
        # The expert's initial plan is optional while the model controls. Its
        # actual takeover replans from live state through the formal planner.
        fsm.dagger_initial_planning_failure = torch.where(~body_available, 56,
            torch.where(~arm_valid, 57, 0))
    else:
        with planning_failure_scope(fsm, fsm.stage.new_full(fsm.stage.shape, int(Stage.APPROACH_HANDLE))):
            fsm.fail(torch.where(fsm.mask(Stage.APPROACH_HANDLE) & ~body_available)[0], 56)
            fsm.fail(torch.where(fsm.mask(Stage.APPROACH_HANDLE) & body_available & ~arm_valid)[0], 57)
    buffers = TensorCommandBuffers.from_env(env)
    planner = approach_planner
    from gr00t.rl.data_collection.progress import CompletedPlanningWork
    planner.planning_work_progress = CompletedPlanningWork(args.output_dir)
    planner.planning_journal = env.planning_journal
    timing = {
        "command_s": 0.0,
        "teleop_prepare_s": 0.0,
        "policy_physics_s": 0.0,
        "state_to_host_s": 0.0,
        "advance_s": 0.0,
        "planning_s": 0.0,
        "panel_clearance_backend_s": 0.0,
        "standard_capture_s": 0.0,
        "standard_complete_s": 0.0,
        "standard_finalize_s": 0.0,
    }
    batch_loop = BatchedTaskLoop(
        runner,
        episode_seeds,
        max_steps=args.max_steps,
        success_stage=Stage.SUCCESS,
        failure_stage=Stage.FAILURE,
    )
    step_counts = batch_loop.step_counts
    max_finger_forces = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    if getattr(args, 'dagger', False):
        from gr00t.rl.auto_open.dagger_contacts import FingerContactKeys
        dagger_finger_contact_keys = FingerContactKeys()
    max_hinge_speeds = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    first_actions = batch_loop.first_actions
    loop_started = time.monotonic()
    decision_timing = []
    last_progress_stages = _write_stage_progress(args.output_dir, Stage, fsm, 0, 0.0)
    last_progress_wall = time.monotonic()
    debug_acceptance_rows = [[] for _ in range(num_envs)]
    debug_event_rows = [[] for _ in range(num_envs)]

    capture_env_ids, capture_root_states = [], None
    dagger_terminal = None
    if getattr(args, 'dagger', False):
        from gr00t.rl.auto_open.dagger_terminal import DaggerTerminalSnapshot
        dagger_terminal = DaggerTerminalSnapshot(fsm, device_state)

    def prepare_tick(device_state, active):
        nonlocal max_finger_forces
        planning_start = time.perf_counter()
        contact_rows = fsm.contact_plan_requests()
        retract_rows = fsm.push_retract_requests(device_state)
        if len(contact_rows):
            fsm.recording_frame = batch_loop.physics_steps
            planner.execute_plan("plan_contact", fsm, device_state, contact_rows)
        if len(retract_rows):
            fsm.recording_frame = batch_loop.physics_steps
            planner.execute_plan("plan_push_retract", fsm, device_state, retract_rows)
        timing["planning_s"] += time.perf_counter() - planning_start
        forces = device_state.get("finger_contact_forces_w")
        if forces is not None:
            force = fixed_norm(forces).amax(dim=-1)
            max_finger_forces = torch.maximum(max_finger_forces, force)
            from gr00t.rl.auto_open.dagger_force_guard import finger_force_failures
            fsm.fail(torch.where(finger_force_failures(fsm,device_state,active))[0], 2)
        if args.debug_trace:
            fsm.begin_acceptance_frame()

    def scene_geometry(device_state):
        panel_rows = torch.where(
            fsm.mask(Stage.MOVE_TO_PANEL_STANDOFF)
            | fsm.mask(Stage.PUSH_PANEL_OPEN)
            | fsm.mask(Stage.STOW_ARM_AFTER_PUSH)
            | fsm.mask(Stage.ADVANCE_TO_NEXT_PUSH_STATION)
        )[0]
        clearance = torch.full((num_envs,), torch.nan, dtype=torch.float32, device=env.device)
        if len(panel_rows):
            panel_start = time.perf_counter()
            clearance[panel_rows] = _batched_panel_finger_clearance_gpu(
                device_state,
                geometry_cache,
                panel_rows,
                normal_sign=fsm.panel_contact_normal_sign[panel_rows],
            )
            from gr00t.rl.robot_control.motion_math import _rotate_about_z
            fitted = panel_rows[fsm.panel_contact_plan_valid[panel_rows]]
            if len(fitted):
                surface = _rotate_about_z(
                    fsm.panel_push_tip_surface_world[fitted], fsm.hinge_world[fitted],
                    fsm.hinge_axis_sign[fitted] * (
                        device_state["door_joint_position"][fitted, fsm.hinge_idx]
                        - fsm.panel_push_tip_hinge_angle[fitted]
                    ),
                )
                clearance[fitted] = _batched_panel_finger_clearance_gpu(
                    device_state, geometry_cache, fitted,
                    normal_sign=fsm.panel_contact_normal_sign[fitted], surface_world=surface,
                )
            timing["panel_clearance_backend_s"] += time.perf_counter() - panel_start

        return {"finger_clearance": clearance}

    from gr00t.rl.data_collection.device_episode_buffer import DeviceEpisodeBuffer
    deferred_capture = args.collection_camera_mode == "none"
    episode_buffer = DeviceEpisodeBuffer(num_envs) if deferred_capture else None
    pre_buffer = DeviceEpisodeBuffer(num_envs) if deferred_capture else None
    capture_counts = [0] * num_envs
    captured_contacts = []

    def capture_before(step, active, device_state):
        nonlocal capture_env_ids, capture_root_states
        standard_capture_start = time.perf_counter()
        capture_rows = torch.where(active)[0]
        capture_env_ids = capture_rows.detach().cpu().tolist()
        from gr00t.rl.auto_open.gap_clearance_scene import runtime_clearance
        door_gap_device = runtime_clearance(
            fsm, torch.arange(num_envs, device=env.device),
            device_state["door_joint_position"][:, fsm.hinge_idx],
        )
        door_gaps = None if deferred_capture else door_gap_device.detach().cpu().numpy()
        capture_root_states = device_state["root_states"].detach().clone()
        if deferred_capture:
            pre_buffer.append({**{"pre/"+key: value for key, value in device_state.items()
                                  if torch.is_tensor(value) and value.ndim and value.shape[0] == num_envs},
                               "high": torch.cat((buffers.base, buffers.ee_cart, buffers.ee_rpy,
                                                  env.gripper_pos_targets), dim=1),
                               "stage": fsm.stage, "gap": door_gap_device})
        else:
            capture_state_host = _control_state_to_host(device_state, num_envs)
            capture_states = _slice_all_control_states(capture_state_host, num_envs)
            high_batch = (
                torch.cat(
                    (buffers.base, buffers.ee_cart, buffers.ee_rpy, env.gripper_pos_targets),
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )
            stages_before_step = fsm.stage.detach().cpu().numpy()
            rendered_by_env = None
            if args.collection_camera_mode == "dual":
                # Share replay's batch renderer; per-episode writers only encode
                # their own row and must not render the entire scene again.
                rendered_by_env = runner.rgb_camera_manager.render_images_batch(
                    capture_env_ids, rig_names=tuple(standard_collectors[0].camera_streams)
                )
                if step == 0 and 0 in rendered_by_env and getattr(args, 'rgb_camera_dump_dir', None):
                    runner._dump_rgb_cameras_once(rendered_images=rendered_by_env[0])
        standard_collectors[0].contact_audit.begin_tick()
        if not deferred_capture:
            for env_id, door_gap in zip(capture_env_ids, door_gaps):
                standard_collectors[env_id].capture_before_step(
                    capture_states[env_id],
                    high_batch[env_id],
                    stage_name=Stage(int(stages_before_step[env_id])).name,
                    door_gap_m=float(door_gap),
                    begin_contact_tick=False,
                    rendered_images=None if rendered_by_env is None else rendered_by_env[env_id],
                )
        timing["standard_capture_s"] += time.perf_counter() - standard_capture_start

    def capture_after(step, active, result):
        nonlocal max_hinge_speeds
        standard_complete_start = time.perf_counter()
        contacts_by_env = standard_collectors[0].contact_audit.end_tick_by_env()
        post_state = dict(result["state"])
        post_state["release_opening"] = fsm.release_opening_mask(published=True)
        separating = torch.zeros((num_envs, 2), dtype=torch.bool, device=env.device)
        release_rows = torch.where(
            fsm.mask(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
        )[0]
        if len(release_rows):
            from gr00t.rl.auto_open.contact_surface import audit_separating_rear_contacts
            separating = audit_separating_rear_contacts(
                post_state, contacts_by_env, release_rows, fsm.release_contact_body_indices,
                fsm.release_contact_triangles, fsm.door_normal)
        post_state["release_separating_handle_contacts"] = separating
        post_state["doorway_projection_gap_m"] = fsm._doorway_gap(
            post_state, torch.arange(num_envs, device=env.device)
        )
        if deferred_capture:
            episode_buffer.append({**{"post/"+key: value for key, value in post_state.items()
                                      if torch.is_tensor(value) and value.ndim and value.shape[0] == num_envs},
                                   "joint_mode": env.teleop_arm_joint_control_mask})
            captured_contacts.append(contacts_by_env)
            for env_id in capture_env_ids:
                capture_counts[env_id] += 1
        else:
            post_state_host = _control_state_to_host(post_state, num_envs)
            post_states = _slice_all_control_states(post_state_host, num_envs)
            target_poses = (
                _target_height_invariant_poses_gpu(
                    capture_root_states, result["state"]["arm_position_target"],
                    ee_recording_mode=args.ee_recording_mode,
                )
                .detach()
                .cpu()
                .numpy()
            )
            from gr00t.rl.data_collection.ee_commands import command_height_invariant_poses

            command_poses = command_height_invariant_poses(
                capture_root_states,
                result["state"]["ee_goal_cart_world"],
                result["state"]["ee_goal_orn_quat_world"],
                ee_recording_mode=args.ee_recording_mode,
            ).detach().cpu().numpy()
            inverse_output_world, _, _ = b2z1_gripper_pose_and_jacobian(
                capture_root_states[:, :3],
                capture_root_states[:, [4, 5, 6, 3]],
                result["state"]["arm_position_target"],
            )
            inverse_input_host = result["state"]["ee_goal_cart_world"].detach().cpu().numpy()
            inverse_output_host = inverse_output_world.detach().cpu().numpy()
            joint_modes = env.teleop_arm_joint_control_mask.detach().cpu().numpy()
            for env_id in capture_env_ids:
                standard_collectors[env_id].complete_after_step(
                    {"state": post_states[env_id]},
                    contacts=contacts_by_env.get(env_id, ()),
                    target_height_invariant_pose=target_poses[env_id],
                    command_height_invariant_pose=command_poses[env_id],
                    joint_mode=joint_modes[env_id],
                    ee_inverse_input_world=inverse_input_host[env_id],
                    ee_inverse_output_world=inverse_output_host[env_id],
                )
        timing["standard_complete_s"] += time.perf_counter() - standard_complete_start
        device_state = result["state"]
        hinge_speed = device_state["door_joint_velocity"][:, fsm.hinge_idx].abs()
        max_hinge_speeds = torch.maximum(max_hinge_speeds, hinge_speed)
        if getattr(args,'dagger',False):
            keys, pair_forces = dagger_finger_contact_keys.encode(contacts_by_env, env.device)
            result['state']['dagger_finger_contact_keys'] = keys
            result['state']['dagger_finger_contact_force_n'] = pair_forces
            dagger_terminal.observe(fsm, device_state, active, step + 1)
            from gr00t.rl.auto_open.dagger_contacts import unexpected_contact_rows
            result['state']['dagger_unexpected_contact_mask']=unexpected_contact_rows(
                contacts_by_env,fsm._doorway_open(device_state,torch.arange(num_envs,device=env.device)),
                standard_door_asset_snapshots,getattr(env,'vlnverse_doorways',None))

    def report_tick(step, debug_stage_before, events):
        nonlocal last_progress_stages, last_progress_wall
        from gr00t.rl.startup_timing import get_startup_timing
        startup=get_startup_timing()
        if startup.active and step in (0, 20, 40):
            now = time.time()
            launched = os.environ.get('AUTO_OPEN_ENTRY_STARTED_NS')
            decision_timing.append(dict(step=int(step), unix_s=now,
                launch_to_step_s=(now-int(launched)/1e9) if launched else None,
                loop_elapsed_s=time.monotonic()-loop_started))
            (Path(args.output_dir)/'decision_startup_timing.json').write_text(
                json.dumps(dict(environments=num_envs, samples=decision_timing), indent=2)+'\n')
            print('[doorman][decision-startup] '+json.dumps(decision_timing[-1]), flush=True)
            startup.mark('decision_milestone',step=int(step))
            if step==40:startup.decisions_complete(need_model=bool(getattr(args,'dagger',False)))
        if args.debug_trace:
            frame_rows = fsm.acceptance_frame_rows(step)
            for env_id, rows_for_env in enumerate(frame_rows):
                debug_acceptance_rows[env_id].extend(rows_for_env)
            debug_stage_after = fsm.stage.detach().cpu().tolist()
            debug_stage_before_host = debug_stage_before.detach().cpu().tolist()
            for env_id, (before, after) in enumerate(
                zip(debug_stage_before_host, debug_stage_after)
            ):
                if before != after:
                    debug_event_rows[env_id].append(
                        {
                            "frame_index": int(step) + 1,
                            "state_frame_index": int(step) + 1,
                            "action_frame_index": int(step),
                            "event": "stage_transition",
                            "from_stage": Stage(int(before)).name,
                            "to_stage": Stage(int(after)).name,
                        }
                    )
            for event_name, event_rows in events.items():
                for env_id in event_rows.detach().cpu().tolist():
                    debug_event_rows[env_id].append(
                        {
                            "frame_index": int(step) + 1,
                            "state_frame_index": int(step) + 1,
                            "action_frame_index": int(step),
                            "event": event_name,
                            "stage": Stage(int(debug_stage_after[env_id])).name,
                        }
                    )
        # A real DAgger step can be slow. Publish completed control work at a
        # wall-time cadence too, so fifty steps cannot hide actual progress.
        now = time.monotonic()
        if (step % 50 == 0 or now-last_progress_wall >= 5.
                or bool(torch.any(fsm.stage != last_progress_stages).item())):
            last_progress_stages = _write_stage_progress(
                args.output_dir,
                Stage,
                fsm,
                step + 1,
                time.monotonic() - loop_started,
            )
            last_progress_wall = now


    if getattr(args, 'dagger', False) and args.collection_camera_mode == 'dual':
        # First model observation and frame-0 recording see the same physical
        # state. Render their union lazily, and release it before physics steps.
        active_rows = torch.where((fsm.stage != Stage.SUCCESS) & (fsm.stage != Stage.FAILURE))[0]
        runner.rgb_camera_manager.begin_shared_capture(
            active_rows.detach().cpu().tolist(), tuple(standard_collectors[0].camera_streams))

    from gr00t.rl.data_collection.terminal_writer import TerminalEpisodeWriter
    published_rows = set()
    from gr00t.rl.data_collection.cancellation import get_stop_request
    stop_request = get_stop_request()
    interrupted_rows = {}
    failure_acceptance = {}
    base_seed = int(args.seed if args.seed is not None else 0)

    def publish_completed(rows, terminal_state):
        debug_trace_summaries = [None] * num_envs
        rows = [row for row in rows if row not in published_rows]
        if rows:
            if deferred_capture:
                for row in rows:
                    count = capture_counts[row]
                    before_frames = pre_buffer.materialize(row, count=count)
                    after_frames = episode_buffer.materialize(row, count=count)
                    collector = standard_collectors[row]
                    if count:
                        roots = torch.as_tensor(np.concatenate([v['pre/root_states'] for v in before_frames]))
                        arm = torch.as_tensor(np.concatenate([v['post/arm_position_target'] for v in after_frames]))
                        target_poses = _target_height_invariant_poses_gpu(
                            roots, arm, ee_recording_mode=args.ee_recording_mode).numpy()
                        from gr00t.rl.data_collection.ee_commands import command_height_invariant_poses
                        command_poses = command_height_invariant_poses(roots,
                            torch.as_tensor(np.concatenate([v['post/ee_goal_cart_world'] for v in after_frames])),
                            torch.as_tensor(np.concatenate([v['post/ee_goal_orn_quat_world'] for v in after_frames])),
                            ee_recording_mode=args.ee_recording_mode).numpy()
                        inverse_positions, _, _ = b2z1_gripper_pose_and_jacobian(
                            roots[:, :3], roots[:, [4,5,6,3]], arm)
                    for frame, (before, after) in enumerate(zip(before_frames, after_frames)):
                        pre = {key[4:]: value for key, value in before.items() if key.startswith('pre/')}
                        post = {key[5:]: value for key, value in after.items() if key.startswith('post/')}
                        collector.capture_before_step(pre, before['high'][0],
                            door_gap_m=float(before['gap'][0]),
                            stage_name=Stage(int(before['stage'][0])).name,
                            begin_contact_tick=False)
                        collector.complete_after_step({'state': post},
                            contacts=captured_contacts[frame].get(row, ()),
                            joint_mode=after['joint_mode'][0],
                            target_height_invariant_pose=target_poses[frame],
                            command_height_invariant_pose=command_poses[frame],
                            ee_inverse_input_world=post['ee_goal_cart_world'][0],
                            ee_inverse_output_world=inverse_positions[frame].numpy())
            planner.finalize_diagnostics()
            planner.finish_recording(rows=rows)
        # Only per-environment samples belong in target-noise metadata. Shared
        # optimizer batches and timings are retained in the planning journal.
        # Output-only materialization; samples never return to CPU for planning.
        approach_noise_host = {
            name: value.detach().cpu().numpy() for name, value in approach_noise_record.items()
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == num_envs
        }
        latch_extra_host = fsm.press_handle_latch_extra_m.detach().cpu().tolist()
        through_offset_host = fsm.through_lateral_offset.detach().cpu().tolist()
        passage_requested_host = fsm.passage_requested_offset.detach().cpu().tolist()
        through_forward_host = fsm.through_forward_delta.detach().cpu().tolist()
        if hasattr(env,'vlnverse_doorways'):
            effective_xy=fsm.station_xy
            fields={
                'approach_requested_scene_xy_m':approach_command_targets[0]-env.scene.env_origins[:,:2],
                'approach_effective_scene_xy_m':effective_xy-env.scene.env_origins[:,:2],
                'approach_yaw_scene_rad':fsm.station_yaw,
                'through_requested_depth_m':fsm.room_original_traversal_depth,
                'through_effective_depth_m':fsm.room_traversal_depth,
                'through_goal_scene_xy_m':fsm.through_command_xy-env.scene.env_origins[:,:2],
                'passage_requested_tangent_m':fsm.passage_requested_offset,
                'passage_effective_tangent_m':fsm.through_lateral_offset,
            }
            fields={key:value.detach().cpu().tolist() for key,value in fields.items()}
            for row in rows:
                record = env.vlnverse_doorways[row]
                record['episode_targets']={key:value[row] for key,value in fields.items()}
                record['episode_targets']['coordinate_frame']='original_scene_xy_z_up_metres'
                record['episode_targets']['forward_gait_and_braking_reserve_m']=.15
        for env_id in rows:
            controller = controllers[env_id]
            config = controller.target_noise.config
            if config.through_forward_m:
                delta = through_forward_host[env_id]
                controller.target_noise._samples["base:through"] = {
                    "normal_delta_m": delta,
                    "tangent_delta_m": 0.0,
                    "yaw_delta_rad": 0.0,
                    "world_position_delta_m": delta * np.asarray(controller.door_forward[:2]),
                }
            if config.passage_tangent_m:
                controller.target_noise._samples["shared:passage_tangent_m"] = {
                    "tangent_delta_m": passage_requested_host[env_id],
                    "effective_tangent_delta_m": through_offset_host[env_id],
                }
            if config.press_handle_latch_extra_m:
                controller.target_noise._samples["positive:press_handle_latch_extra_m"] = {
                    "delta": latch_extra_host[env_id],
                }
            controller.target_noise._samples['base:approach'] = {
                'sampling_policy':'height_motion_full_joint_distribution_body_only_intersection',
                **{key: value[env_id] for key,value in approach_noise_host.items()},
                'arm_posture_policy':'minimum_retraction_on_fixed_base_route',
            }

        final_state = _control_state_to_host(terminal_state, num_envs)
        initial_control_roots_host = initial_control_roots.cpu().numpy()
        state_rows = _slice_all_control_states(final_state, num_envs)
        stages = fsm.stage.detach().cpu().numpy()
        stage_steps = fsm.stage_steps.detach().cpu().numpy()
        failure_codes = fsm.failure_code.detach().cpu().numpy()
        failure_from_stages = fsm.failure_from_stage.detach().cpu().numpy()
        failure_detected_stages = getattr(fsm, 'failure_detected_stage', fsm.failure_from_stage).detach().cpu().numpy()
        failure_planning = getattr(fsm, 'failure_is_planning', fsm.failure_code == -1).detach().cpu().numpy()
        from gr00t.rl.robot_control.stages import failure_stage_name

        def attributed_stage(env_id):
            origin = int(failure_from_stages[env_id]) or int(stages[env_id])
            return failure_stage_name(Stage, origin, failure_codes[env_id], initialization_codes=(60,))

        def failure_phase(env_id):
            return 'initialization' if failure_codes[env_id] == 60 else 'planning' if failure_planning[env_id] else 'execution'
        failure_reason_by_code = {
            2: "finger_contact_force_exceeded_600_n",
            20: "push_door_overspeed_for_3_frames",
            21: "push_door_no_progress_for_300_frames",
            22: "door_hinge_angle_exceeded_94_deg",
            23: "panel_push_goal_not_reached_after_3_attempts",
            30: "through_robot_fallen",
            31: "through_door_swung_back_before_tail_clearance",
            32: "through_base_made_no_progress_for_150_frames",
            33: "original_crossing_line_has_no_body_clear_endpoint_beyond_frame",
            40: "pregrasp_path_planning_failed",
            43: "joint_grasp_path_planning_failed",
            44: "arm_path_planning_failed",
            45: "panel_contact_inverse_mapping_failed",
            46: "arm_retract_pose_sampling_failed",
            47: "pregrasp_no_feasible_joint_grasp_pitch",
            49: "panel_path_inverse_residual_exceeded",
            50: "pull_panel_entry_geometry_invalid",
            51: "pull_panel_arc_no_progress",
            52: "pull_panel_door_overspeed",
            55: "pull_initial_station_no_clearance_and_full_insertion_feasible_candidate",
            56: "approach_no_body_route_in_height_conditioned_ideal_region",
            57: "approach_no_collision_free_arm_retraction_on_fixed_base_route",
            58: "doorway_clear_endpoint_exists_but_no_certified_body_route",
            60: "initial_robot_not_settled_before_planning",
            61: "opening_gap_geometry_or_target_unavailable",
            62: "joint_grasp_search_count_exhausted",
            63: "aligned_dog_cannot_fit_door_frame_with_5cm_each_side",
        }

        def failure_reason(code, origin):
            if code == 0:
                return "max_steps_before_terminal_stage"
            if code >= 100:
                return f"{Stage(origin).name.lower()}_acceptance_timeout"
            return failure_reason_by_code.get(code, f"unknown_failure_code_{code}")

        step_counts_np = step_counts.detach().cpu().numpy()
        max_forces_np = max_finger_forces.detach().cpu().numpy()
        max_hinge_np = max_hinge_speeds.detach().cpu().numpy()
        first_actions_np = first_actions.detach().cpu().numpy()
        arrival_settle_np = fsm.base_arrival_settle_steps.detach().cpu().numpy()
        arrival_max_settle_np = fsm.base_arrival_max_settle_steps.detach().cpu().numpy()
        arrival_distance_np = fsm.pending_station_distance.detach().cpu().numpy()
        arrival_yaw_np = fsm.pending_yaw_error.detach().cpu().numpy()
        successes = 0
        base_seed = int(args.seed if args.seed is not None else 0)
        if args.debug_trace:
            from gr00t.rl.auto_open.debug_trace import summarize_acceptance_trace

            debug_trace_summaries = [summarize_acceptance_trace(rows) for rows in debug_acceptance_rows]

        def acceptance_unmet(condition):
            return (not condition["current"]) or (condition.get("window_satisfied") is False)

        for env_id in rows:
            controller = controllers[env_id]
            controller.stage = Stage(int(stages[env_id]))
            controller.stage_steps = int(stage_steps[env_id])
            if stop_request.requested and controller.stage not in (Stage.SUCCESS, Stage.FAILURE):
                interrupted_rows[env_id] = stop_request.episode(controller.stage.name, step_counts_np[env_id])
                controller.collection_interruption = interrupted_rows[env_id]
                controller.failure_reason = controller.failure_stage = None
            elif controller.stage not in (Stage.SUCCESS, Stage.FAILURE):
                controller.failure_stage = controller.stage.name
                controller.stage = Stage.FAILURE
                controller.failure_reason = f"max_steps:{args.max_steps}"
            elif controller.stage == Stage.FAILURE and controller.failure_reason is None:
                origin = int(failure_from_stages[env_id])
                code = int(failure_codes[env_id])
                controller.failure_reason = failure_reason(code, origin)
                controller.failure_stage = attributed_stage(env_id)
            if controller.stage == Stage.FAILURE:
                controller.failure_detected_stage = Stage(int(failure_detected_stages[env_id]) or int(stages[env_id])).name
                controller.failure_phase = failure_phase(env_id)
            root, root_frame, root_source = standard_collectors[env_id].recorded_root_state(
                initial_control_roots_host[env_id])
            if int(fsm.stage_visit[env_id,int(Stage.GRASP_HANDLE)].item()):
                feedback=fsm.grasp_feedback
                controller.last_acceptance_diagnostics['joint_grasp_feedback']={
                    'height_control_side':('none','fixed','moving')[int(feedback.side[env_id].item())],
                    'height_reference_m':float(feedback.height[env_id].item()) if feedback.side[env_id].item() else None,
                    'route_index':int(fsm.grasp_path.index[env_id].item()),
                    'route_length':int(fsm.grasp_path.length[env_id].item()),
                }
            if fsm.pull_door and int(fsm.stage_visit[env_id, int(Stage.MOVE_TO_GAP_STATION)].item()):
                from gr00t.rl.auto_open.gap_stance_sampling import distribution_metadata

                controller.last_acceptance_diagnostics["pull_clear_sweep_plan"] = {
                    "target_xy_world_m": fsm.pull_initial_station_xy[env_id].detach().cpu().tolist(),
                    "target_yaw_rad": float(fsm.pull_initial_station_yaw[env_id].item()),
                    "gap_center_xy_world_m": fsm.pull_gap_xy[env_id].detach().cpu().tolist(),
                    "frame_free_boundary_from_hinge_m": float(fsm.pull_frame_edge[env_id].item()),
                    "planned_base_frame_clearance_m": float(
                        fsm.pull_planned_frame_clearance[env_id].item()
                    ),
                    "wall_front_from_hinge_m": float(fsm.pull_wall_front[env_id].item()),
                    "planned_base_wall_clearance_m": float(
                        fsm.pull_planned_wall_clearance[env_id].item()
                    ),
                    "required_wall_clearance_m": fsm.pull_station_config.wall_clearance_m,
                    "extra_planning_margin_m": fsm.pull_station_config.planning_margin_m,
                    "sampling_joint_distribution": distribution_metadata(),
                    "candidate_planning": fsm.pull_initial_station_history[env_id],
                    "required_clearance_m": fsm.pull_station_config.clearance_m,
                }
                if int(fsm.stage_visit[env_id, int(Stage.INSERT_INTO_DOOR_GAP)].item()):
                    controller.last_acceptance_diagnostics["pull_panel_result"] = {
                        "cycles": fsm.pull_cycle_history[env_id],
                        "needs_base_reposition": bool(fsm.pull_finished_for_reposition[env_id].item()),
                        "comfort_radius_m": float(fsm.pry_comfort_reach_radius[env_id].item()),
                        "pry_command_mode": "fixed_angular_speed",
                        "pry_command_angular_speed_rad_s": float(fsm.pry_command_angular_speed[env_id].item()),
                        "target_door_speed_rad_s": float(fsm.push_target_angular_speed[env_id].item()),
                    }
            diagnostic_stage = int(failure_from_stages[env_id]) or int(stages[env_id])
            # A rejected plan has not executed this stage. Its previous visit's
            # acceptance values must not masquerade as this planning rejection.
            stage_acceptance = {} if failure_planning[env_id] else fsm.acceptance_diagnostics(env_id, diagnostic_stage)
            failure_acceptance[env_id] = stage_acceptance
            controller.last_acceptance_diagnostics.update(
                {
                    "stage": Stage(diagnostic_stage).name,
                    "conditions": stage_acceptance,
                    "unmet_conditions": [
                        name
                        for name, condition in stage_acceptance.items()
                        if acceptance_unmet(condition)
                    ],
                    "debug_trace": (
                        {
                            "schema_version": debug_trace_summaries[env_id]["schema_version"],
                            "rows": debug_trace_summaries[env_id]["rows"],
                            "path": "episodes/episode_000000/diagnostics.json",
                            "pointer": "/trace/acceptance",
                        }
                        if args.debug_trace
                        else None
                    ),
                    "base_arrival_settle_steps": int(arrival_settle_np[env_id]),
                    "base_arrival_max_settle_steps": int(arrival_max_settle_np[env_id]),
                    "base_arrival_distance_m": float(arrival_distance_np[env_id]),
                    "base_arrival_yaw_error_rad": float(arrival_yaw_np[env_id]),
                    "base_arrival_state_frame_index": root_frame,
                    "base_arrival_state_source": root_source,
                    "base_arrival_linear_speed_m_s": float(np.linalg.norm(root[7:10])),
                    "base_arrival_angular_speed_rad_s": float(np.linalg.norm(root[10:13])),
                    "base_arrival_planar_speed_m_s": float(np.linalg.norm(root[7:9])),
                    "base_arrival_yaw_rate_rad_s": float(abs(root[12])),
                    "base_arrival_velocity_xyz_m_s": root[7:10].astype(float).tolist(),
                    "base_arrival_angular_velocity_xyz_rad_s": root[10:13].astype(float).tolist(),
                }
            )
            controller.episode_runtime_diagnostics = _episode_runtime_diagnostics(
                args,
                controller,
                runner,
                state_rows[env_id],
                env_id,
                int(episode_seeds[env_id]),
                step_counts_np[env_id],
                max_forces_np[env_id],
                max_hinge_np[env_id],
                initial_root_states[env_id],
                initial_dof_positions[env_id],
                initial_policy_observations[env_id],
                first_actions_np[env_id],
            )
        if args.terminal_stage == "APPROACH_HANDLE" and hasattr(fsm, "approach_completion_roots"):
            from gr00t.rl.auto_open.approach_planning import completion_geometry
            for row, values in completion_geometry(env, fsm, approach_command_targets[2]).items():
                controllers[row].completion_geometry = values
        standard_finalize_start = time.perf_counter()
        if getattr(args, 'dagger', False):
            control_log = Path(args.output_dir)/'dagger_control.jsonl'
            control_records = ([json.loads(line) for line in control_log.read_text().splitlines()]
                               if control_log.exists() else [])
            terminal_clearance = dagger_terminal.clearance.detach().cpu().tolist()
            terminal_open = dagger_terminal.opened.detach().cpu().tolist()
            terminal_frames = dagger_terminal.state_frame.detach().cpu().tolist()
            terminal_middle_error = dagger_terminal.middle_error.detach().cpu().tolist()
            from gr00t.rl.data_collection.dagger_batch_io import environment_records
            for row in rows:
                controller = controllers[row]
                local_records=environment_records(control_records,row)
                controller.dagger_diagnostics = dict(
                    control_sources=[record['source'] for record in local_records if record['event']=='control'],
                    terminal=dict(tail_clearance_m=terminal_clearance[row], door_open=terminal_open[row],
                                  middle_joint_error_rad=terminal_middle_error[row],
                                  state_frame_index=terminal_frames[row]),
                    switches=[record for record in local_records if record['event'] in
                              ('stage_control', 'expert_reentry', 'panel_takeover', 'ee_handoff')])
        for env_id in rows:
            collector = standard_collectors[env_id]
            episode_seed = int(episode_seeds[env_id])
            controllers[env_id].diagnostic_trace = {"acceptance": debug_acceptance_rows[env_id],
                                                      "events": debug_event_rows[env_id]}
            _finish_standard_collection(
                args,
                collector=collector,
                controller=controllers[env_id],
                runner=runner,
                episode_seed=episode_seed,
                dataset_dir=(Path(args.dataset_dir) / f"episode-seed{episode_seed}"),
                initial_root_state=initial_root_states[env_id],
                initial_dof_position=initial_dof_positions[env_id],
                initial_gripper_position=initial_gripper_positions[env_id],
                door_randomization=standard_door_randomizations[env_id],
                door_asset_snapshot=standard_door_asset_snapshots[env_id],
                terminal_writer=terminal_writer,
            )
        timing["standard_finalize_s"] += time.perf_counter()-standard_finalize_start
        return dict(stages=stages, stage_steps=stage_steps, failure_codes=failure_codes,
                    failure_from_stages=failure_from_stages,
                    failure_detected_stages=failure_detected_stages,
                    attributed_stage=attributed_stage, failure_phase=failure_phase,
                    failure_reason=failure_reason, acceptance_unmet=acceptance_unmet,
                    debug_trace_summaries=debug_trace_summaries)

    terminal_writer = TerminalEpisodeWriter(args.output_dir)
    try:
        initial_done = torch.where((fsm.stage == int(Stage.SUCCESS)) | (fsm.stage == int(Stage.FAILURE)))[0].cpu().tolist()
        if initial_done:
            publish_completed(initial_done, device_state)
            published_rows.update(initial_done)
        for step, device_state, events in batch_loop.run_stages(
            fsm,
            planner,
            device_state,
            buffers,
            timing=timing,
            prepare=prepare_tick,
            geometry=scene_geometry,
            capture_before=capture_before,
            capture_after=capture_after,
            report=report_tick,
            dagger_args=args,
            defer_cleanup_errors=True,
        ):
            terminal_writer.poll()
            done = torch.where((fsm.stage == int(Stage.SUCCESS)) | (fsm.stage == int(Stage.FAILURE)))[0].cpu().tolist()
            fresh = [row for row in done if row not in published_rows]
            if fresh:
                publish_completed(fresh, device_state)
                published_rows.update(fresh)

        final_output = publish_completed(range(num_envs), device_state)
    finally:
        terminal_writer.close()
    if torch.is_tensor(planner.stats.get("errors")):
        planner.stats["errors"] = int(planner.stats["errors"].item())
    stages = final_output['stages']
    stage_steps = final_output['stage_steps']
    failure_codes = final_output['failure_codes']
    failure_from_stages = final_output['failure_from_stages']
    failure_detected_stages = final_output['failure_detected_stages']
    attributed_stage = final_output['attributed_stage']
    failure_phase = final_output['failure_phase']
    failure_reason = final_output['failure_reason']
    acceptance_unmet = final_output['acceptance_unmet']
    debug_trace_summaries = final_output['debug_trace_summaries']
    successes = sum(controller.stage == Stage.SUCCESS for controller in controllers)
    from gr00t.rl.startup_timing import get_startup_timing
    get_startup_timing().finish('run_completed_before_startup_window_end')
    standard_collectors[0].contact_audit.detach()
    timing.update(
        {
            f"collector_{name}": float(value)
            for name, value in {
                key: sum(float(c.timing.get(key, 0.0)) for c in standard_collectors)
                for key in {key for c in standard_collectors for key in c.timing}
            }.items()
        }
    )
    summary = {
        "batch_seed": base_seed,
        "episode_seeds": [int(seed) for seed in episode_seeds],
        "num_envs": num_envs,
        "active_env_ids": list(range(num_envs)),
        "successes": successes,
        "manual_aborted_seeds": [int(episode_seeds[row]) for row in interrupted_rows],
        "completed_episodes": num_envs - len(interrupted_rows),
        "success_rate": successes / (num_envs-len(interrupted_rows)) if num_envs > len(interrupted_rows) else None,
        "engine": "tensor_fsm",
        "requested_terminal_stage": args.terminal_stage,
        "door_open_io": args.doorman_door_open_io,
        "batch_timing": timing,
        "cleanup_errors": [str(error) for error in batch_loop.cleanup_errors],
        "planning": planner.stats,
        "failure_codes": {
            str(code): int(np.sum(failure_codes == code))
            for code in np.unique(failure_codes)
            if code
        },
        "failure_from_stages": {
            stage: sum(attributed_stage(i) == stage for i in range(num_envs)
                       if int(stages[i]) != int(Stage.SUCCESS) and i not in interrupted_rows)
            for stage in {attributed_stage(i) for i in range(num_envs)
                          if int(stages[i]) != int(Stage.SUCCESS) and i not in interrupted_rows}
        },
        "failures": [
            {
                "seed": int(episode_seeds[env_id]),
                "code": int(failure_codes[env_id]),
                "stage": attributed_stage(env_id),
                "detected_stage": Stage(int(failure_detected_stages[env_id]) or int(stages[env_id])).name,
                "failure_phase": failure_phase(env_id),
                "reason": failure_reason(
                    int(failure_codes[env_id]), int(failure_from_stages[env_id])
                ),
                "stage_steps": int(stage_steps[env_id]),
                "acceptance_conditions": failure_acceptance[env_id],
                "unmet_conditions": [
                    name
                    for name, condition in failure_acceptance[env_id].items()
                    if acceptance_unmet(condition)
                ],
            }
            for env_id in range(num_envs)
            if int(stages[env_id]) != int(Stage.SUCCESS) and env_id not in interrupted_rows
        ],
        "panel_terminal_diagnostics": {
            "finger_clearance_m": fsm.panel_last_finger_clearance.detach().cpu().tolist(),
            "lateral_error_m": fsm.panel_last_lateral_error.detach().cpu().tolist(),
            "axis_error_rad": fsm.panel_last_axis_error.detach().cpu().tolist(),
            "ee_speed_m_s": fsm.panel_last_ee_speed.detach().cpu().tolist(),
            "settle_steps": fsm.panel_contact_settle_steps.detach().cpu().tolist(),
        },
        "push_terminal_diagnostics": {
            "hinge_rad": device_state["door_joint_position"][:, fsm.hinge_idx]
            .detach()
            .cpu()
            .tolist(),
            "hinge_speed_rad_s": device_state["door_joint_velocity"][:, fsm.hinge_idx]
            .detach()
            .cpu()
            .tolist(),
            "command_hinge_rad": fsm.push_command_hinge_angle.detach().cpu().tolist(),
            "start_hinge_rad": fsm.push_start_hinge_angle.detach().cpu().tolist(),
            "ee_actual_world_m": device_state["ee_pos"].detach().cpu().tolist(),
            "ee_command_world_m": fsm.ee_command_world.detach().cpu().tolist(),
            "ee_goal_local_m": device_state["ee_goal_cart_local"].detach().cpu().tolist(),
            "no_progress_steps": fsm.push_no_progress_steps.detach().cpu().tolist(),
            "arm_detached": fsm.push_arm_detached.detach().cpu().tolist(),
            "entry_ee_world_m": fsm.push_entry_ee_world.detach().cpu().tolist(),
            "entry_command_world_m": fsm.push_entry_command_world.detach().cpu().tolist(),
            "contact_world_m": fsm.push_contact_world.detach().cpu().tolist(),
        },
        "debug_traces": {
            str(int(episode_seeds[env_id])): {
                "rows": int(debug_trace_summaries[env_id]["rows"]),
                "event_rows": len(debug_event_rows[env_id]),
                "path": f"episode-seed{int(episode_seeds[env_id])}/episodes/episode_000000/diagnostics.json",
            }
            for env_id in range(num_envs)
        }
        if args.debug_trace
        else {},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    stop_request.raise_if_requested()
    from gr00t.rl.data_collection.scene_retirement import retire_after_completed_batch
    if not retire_after_completed_batch(args, batch_loop.cleanup_errors):
        batch_loop.raise_cleanup_errors()
    print(
        "[doorman][batch-timing] "
        + " ".join(f"{name}={value:.3f}" for name, value in timing.items()),
        flush=True,
    )
    print(f"[doorman][batch] complete: {successes}/{num_envs} active", flush=True)
    if getattr(args, '_persistent_scene', False):
        return successes
    if args.headless:
        sys.stdout.flush()
        sys.stderr.flush()
        from gr00t.rl.resource_trace import finish
        finish()
        os._exit(0)
    runner.close()
    return successes


def _run_batched(args, *, controller_cls, stage_enum):
    from gr00t.rl.startup_timing import get_startup_timing,timed_call
    startup=get_startup_timing()
    initializing=startup.begin('runtime.initialize')
    startup.mark('configuration',environments=int(args.batched_envs),seeds=args.episode_seeds,
                 dagger=bool(getattr(args,'dagger',False)),camera_mode=args.collection_camera_mode,
                 usdc_use_pread=os.environ.get('USDC_USE_PREAD'),
                 derived_cache_root=os.environ.get('AUTO_OPEN_DERIVED_CACHE_ROOT'))
    DoorController = controller_cls
    Stage = stage_enum
    num_envs = int(args.batched_envs)
    if num_envs < 1:
        raise ValueError("--batched_envs must be positive")
    args.num_envs = num_envs
    if args.env_spacing is None:
        args.env_spacing = DOOR_ENV_SPACING_M
    base_seed = int(args.seed if args.seed is not None else 0)
    episode_seeds = (
        list(range(base_seed, base_seed + num_envs))
        if args.episode_seeds is None
        else [int(seed) for seed in args.episode_seeds]
    )
    if len(episode_seeds) != num_envs:
        raise ValueError("--episode_seeds must contain exactly --batched_envs values")
    if len(set(episode_seeds)) != num_envs:
        raise ValueError("--episode_seeds must not contain duplicates")
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    from gr00t.rl.auto_open.robot_appearance import (
        configure_door_arm_appearances, apply_door_arm_appearances,
    )

    timed_call('appearance.configure',configure_door_arm_appearances,args,episode_seeds)
    if getattr(args, 'dagger', False):
        # Reuse replay's pooled cameras for inference over large vector batches.
        args.rgb_camera_shared_sidecar = True
        args.rgb_camera_sidecar_pool_size = min(num_envs, int(args.replay_render_batch_size))
    from gr00t.rl.auto_open.manual_session import acquire_runner, appearance_context
    runner = acquire_runner(args, ManipLoco_Policy)
    with appearance_context(runner):
        apply_door_arm_appearances(args, runner, episode_seeds)
    env = runner.env
    configs = getattr(args, "episode_camera_configs", {})
    env.approach_camera_configs = {row: configs.get(int(seed))
                                   for row, seed in enumerate(episode_seeds)}
    if args.collection_camera_mode != "none" or getattr(args, 'dagger', False):
        manager = runner.rgb_camera_manager
        if manager is None or not manager.enabled:
            raise RuntimeError("configured collection cameras were not initialized")
        manager.set_episode_camera_configs(
            {env_id: configs[int(seed)] for env_id, seed in enumerate(episode_seeds)}
        )
    if getattr(args, 'workflow_validation', False):
        from gr00t.rl.auto_open.flow_validation import run_one_step
        startup.end(initializing)
        return run_one_step(args, runner)
    door_handle_paths = [
        str(prim.GetPath())
        for prim in env.sim.stage.Traverse()
        if prim.GetName() == "door_handle" and str(prim.GetPath()).startswith("/World/envs/")
    ]
    print(
        f"[doorman][batch-init] usd_door_handle_count={len(door_handle_paths)} "
        f"paths={door_handle_paths if num_envs <= 32 else 'omitted'}",
        flush=True,
    )
    # Generate one current PhysX contact frame from the collision-free reset
    # pose before policy inference. ContactSensor.reset() marks its buffers
    # outdated, so reading immediately would reload the previous solve.
    reset_phase=startup.begin('physics.reset_and_contact_frame')
    env.reset()
    neutral_actions = torch.zeros(
        (num_envs, env.num_actions), dtype=torch.float32, device=env.device
    )
    runner.obs, *_ = env.step(neutral_actions)
    startup.end(reset_phase)
    # One contact step still leaves the reset robot falling. Freeze the
    # approach's root-height/tilt assumptions only after supported policy hold.
    from gr00t.rl.auto_open.startup_settling import settle_initial_robot
    device_state, settling = settle_initial_robot(runner)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / 'startup_settling.json').write_text(
        json.dumps(settling, indent=2) + '\n')
    startup_ready = torch.ones(num_envs, device=env.device, dtype=torch.bool)
    startup_rejected = torch.tensor(settling['unresolved_env_ids'], device=env.device,
                                    dtype=torch.long)
    startup_ready[startup_rejected] = False
    if len(startup_rejected):
        print('[doorman][startup] initialization rejected before planning: '
              + str([episode_seeds[i] for i in settling['unresolved_env_ids']]), flush=True)
    full_state = _control_state_to_host(device_state, num_envs)
    state_rows = _slice_all_control_states(full_state, num_envs)
    shared_arm_joint_limits = read_arm_joint_limits(
        LOWLEVEL_ROOT / "resources/robots/b2z1/urdf" / "b2z1.urdf",
    )
    controller_phase=startup.begin('expert.controllers_and_geometry')
    controllers = []
    shared_robot_geometry = None
    for env_id in range(num_envs):
        controller_item=startup.begin('expert.controller',env_id=env_id,seed=episode_seeds[env_id])
        sliced_state = state_rows[env_id]
        controller = DoorController(
            runner,
            robot_side=(env.vlnverse_robot_sides[env_id]
                        if hasattr(env,'vlnverse_robot_sides') else args.robot_side),
            env_id=env_id,
            shared_arm_joint_limits=shared_arm_joint_limits,
            shared_robot_geometry=shared_robot_geometry,
            target_noise_seed=episode_seeds[env_id],
            target_noise_config=args.target_noise_config,
            arm_retract_pose_local=args.arm_retract_pose_local,
            arm_retract_position_noise_radius_m=(args.arm_retract_position_noise_radius_m),
            arm_retract_rotation_noise_deg=args.arm_retract_rotation_noise_deg,
        )
        reset_controller(
            controller,
            state=sliced_state,
            reset_env=False,
            close_gripper=False,
        )
        controller.initial_settling = {
            'ready': bool(startup_ready[env_id]),
            'policy_steps': settling['extra_policy_steps'],
            'max_policy_steps_per_attempt': settling['max_policy_steps_per_attempt'],
            'initial_root_state': settling['initial_root_states'][env_id],
            'settled_root_state': settling['settled_root_states'][env_id],
        }
        from gr00t.rl.auto_open.scene_adapters import opening_goal_from_asset, hinge_upper_limit_from_asset
        controller.hinge_upper_limit_rad=hinge_upper_limit_from_asset(
            env.sim.stage,controller._door_prim_path())
        controller.push_goal_hinge_angle=opening_goal_from_asset(
            env.sim.stage,controller._door_prim_path(),controller.push_goal_hinge_angle)
        controllers.append(controller)
        if shared_robot_geometry is None:
            shared_robot_geometry = controller.center_geometry
        startup.end(controller_item)
    geometry_cache = timed_call('expert.geometry_cache',_make_batched_geometry_cache,controllers,env.device)
    startup.end(controller_phase)

    # Initialization measures open-jaw geometry. Close the complete batch
    # before starting control so all environments share the same semantics.
    gripper_joint_id = int(env.gripper_joint_ids[0].item())
    joint_pos = env.robot.data.joint_pos.clone()
    joint_vel = env.robot.data.joint_vel.clone()
    joint_pos[:, gripper_joint_id] = torch.as_tensor(
        [controller.q_closed for controller in controllers],
        device=env.device,
        dtype=joint_pos.dtype,
    )
    joint_vel[:, gripper_joint_id] = 0.0
    env.robot.write_joint_state_to_sim(joint_pos, joint_vel)
    env.robot.set_joint_position_target(joint_pos)
    runner.obs = env.get_observations()
    device_state = runner.get_control_state()
    full_state = _control_state_to_host(device_state, num_envs)
    initial_root_states = _as_np(full_state["root_states"])[:, :7].copy()
    initial_dof_positions = _as_np(full_state["dof_pos"]).copy()
    initial_gripper_positions = _as_np(full_state["gripper_position"]).reshape(-1).copy()
    initial_policy_observations = _as_np(runner.obs).copy()
    approach_clearance = initial_approach_clearance_gpu(device_state, geometry_cache)
    station_xy = torch.as_tensor(np.stack([c.station_xy for c in controllers]), device=env.device)
    station_xy = station_xy + (
        (approach_clearance["approach_distance_m"] - 0.85)[:, None]
        * geometry_cache["door_normal"][:, :2]
    ).to(station_xy.dtype)
    # Materialize initialization metadata once; geometry and target math stay on GPU.
    clearance_host = {
        name: value.detach().cpu().tolist() for name, value in approach_clearance.items()
    }
    stations_host = station_xy.detach().cpu().numpy()
    for env_id, controller in enumerate(controllers):
        controller.initial_approach_clearance = {
            name: value[env_id] for name, value in clearance_host.items()
        }
        controller.approach_distance = clearance_host["approach_distance_m"][env_id]
        controller.station_xy = stations_host[env_id].copy()
    # panel_station_xy is a later-stage target; this rule is APPROACH_HANDLE-only.
    standard_collectors = []
    standard_door_randomizations = []
    standard_door_asset_snapshots = []
    from gr00t.rl.data_collection.auto_open_collector import (
        AutoOpenStandardEpisodeCollector,
    )
    from gr00t.rl.data_collection.contact_audit import SubstepContactAudit
    from gr00t.rl.data_collection.provenance import ProvenanceStore

    contact_audit = SubstepContactAudit.create(env)
    contact_audit.attach()
    snapshot_phase=startup.begin('recording.collectors_and_asset_snapshots')
    snapshot_attributes = {}
    for env_id, episode_seed in enumerate(episode_seeds):
        snapshot_item=startup.begin('recording.collector_and_snapshot',env_id=env_id,seed=episode_seed)
        shard_dir = Path(args.dataset_dir) / f"episode-seed{episode_seed}"
        standard_collectors.append(
            AutoOpenStandardEpisodeCollector(
                runner,
                controllers[env_id],
                episode_index=0,
                seed=episode_seed,
                video_staging_root=(shard_dir / ".staging" / "episode_000000"),
                capture_images=args.collection_camera_mode != "none",
                camera_mode=args.collection_camera_mode,
                env_id=env_id,
                contact_audit=contact_audit,
                ee_recording_mode=args.ee_recording_mode,
            )
        )
        door_prim = env.sim.stage.GetPrimAtPath(_resolved_door_prim_path(env, env_id))
        standard_door_randomizations.append(usd_json_value(dict(door_prim.GetMetadata("customData") or {})))
        standard_door_asset_snapshots.append(
            _door_asset_stage_snapshot(env.sim.stage, door_prim,
                                       attribute_cache=snapshot_attributes,
                                       store=ProvenanceStore(shard_dir))
        )
        startup.end(snapshot_item)
        if (env_id+1) % 20 == 0:
            print(f"[doorman][asset-snapshot] environments={env_id+1} "
                  f"cached_entries={len(snapshot_attributes)}", flush=True)
    print(
        "[doorman][batch-init] door_joint_position="
        f"{_as_np(full_state['door_joint_position']).round(5).tolist()} "
        "gripper_position="
        f"{_as_np(full_state['gripper_position']).round(5).reshape(-1).tolist()}",
        flush=True,
    )

    startup.end(snapshot_phase)
    approach_seeds = torch.tensor(
        [int(seed) & 0x7FFFFFFFFFFFFFFF for seed in episode_seeds],
        dtype=torch.int64, device=env.device,
    )
    hinge_xy = torch.as_tensor(np.stack([c.hinge_world[:2] for c in controllers]),
                               device=env.device, dtype=station_xy.dtype)
    from gr00t.rl.robot_control.motion_math import _quat_rotate
    handle_body = device_state['door_body_state_w'][:,geometry_cache['handle_body_idx'],:7]
    handle_center = handle_body[:,:3]+_quat_rotate(handle_body[:,3:7],geometry_cache['handle_center_local'].to(handle_body))
    from gr00t.rl.data_collection.planning import PlanningJournal
    env.planning_journal = PlanningJournal()
    # Build the FSM and planner once for approach and subsequent execution stages.
    from gr00t.rl.robot_control.vwb_execution import make_vwb_cartesian_execution
    approach_fsm = TensorDoorFSM(
        stage_enum=Stage, controllers=controllers, env=env,
        cartesian_execution=make_vwb_cartesian_execution(env, len(controllers)),
        terminal_stage=Stage[args.terminal_stage],
        pull_door=args.door_motion == "pull")
    for row, collector in enumerate(standard_collectors):
        collector.gap_measurement_height_m = approach_fsm.gap_clearance.sections[row].height_m
    # A rejected initialization is a zero-frame native failure for this seed,
    # not permission to plan from an unsettled pose or abort unrelated rows.
    approach_fsm.fail(startup_rejected, 60)
    gap_rejected = (~approach_fsm.turn_gap_valid).nonzero().flatten()
    approach_fsm.fail(gap_rejected, 61)
    startup_ready = startup_ready & approach_fsm.turn_gap_valid
    approach_planner = TensorPlanningCoordinator(controllers, Stage)
    rows = torch.arange(env.num_envs, device=env.device)
    with env.planning_journal.decision(
        rows=rows, stage=torch.full_like(rows, int(Stage.APPROACH_HANDLE)),
        stage_names={int(stage): stage.name for stage in Stage}, frame_index=0,
        label="approach_plan", sim_time_s=device_state.get("sim_time"),
        inputs={"root_states": device_state["root_states"], "dof_pos": device_state["dof_pos"]},
    ):
        approach_goal, approach_routes, _, approach_noise_record, coupled_approach_plan = plan_approach(
            env, device_state, station_xy, geometry_cache["door_normal"][:, :2],
            hinge_xy, approach_seeds,
            standoff=approach_clearance['approach_distance_m'], handle_center=handle_center, motion=args.door_motion,
            eligible=startup_ready,
        )
        env.planning_journal.diagnostics(rows, "initial_geometry", {
            "startup_ready": startup_ready,
            "robot_collision_corners_local_m": env.approach_collision_prediction.corners,
            "origins_world_m": env.scene.env_origins, "joint_names": list(env.dof_names),
            "door_centers_world_m": env._door_reset_obstacles[0],
            "door_axes_world": env._door_reset_obstacles[1], "door_half_m": env._door_reset_obstacles[2],
            **approach_noise_record})
    approach_xy, approach_yaw = approach_goal[:, :2], approach_goal[:, 2]
    startup.end(initializing)
    startup.mark('initial_plan_ready')
    return _run_tensor_fsm_loop(
        args,
        stage_enum=Stage,
        runner=runner,
        controllers=controllers,
        geometry_cache=geometry_cache,
        device_state=device_state,
        approach_command_targets=(approach_xy, approach_yaw, approach_routes),
        approach_fsm=approach_fsm,
        approach_planner=approach_planner,
        approach_noise_record=approach_noise_record,
        coupled_approach_plan=coupled_approach_plan,
        initial_root_states=initial_root_states,
        initial_dof_positions=initial_dof_positions,
        initial_policy_observations=initial_policy_observations,
        initial_gripper_positions=initial_gripper_positions,
        standard_collectors=standard_collectors,
        standard_door_randomizations=standard_door_randomizations,
        standard_door_asset_snapshots=standard_door_asset_snapshots,
        episode_seeds=episode_seeds,
    )
