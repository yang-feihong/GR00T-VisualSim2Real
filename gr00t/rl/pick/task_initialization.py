"""Task admission on one shared policy/physics batch, preserving physical gates."""

import json
import copy
import math
import time
from types import SimpleNamespace

import numpy as np
import torch

from gr00t.rl.robot_control.acceptance import TensorStabilityWindow
from gr00t.rl.robot_control.initial_stability import InitialRobotStability, INITIALIZATION_POLICY
from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.tensor_metadata import to_host
from gr00t.rl.pick.admission_policy import CONTACT_LIMIT_N, physical_checks
from gr00t.rl.pick.admission_schedule import AdmissionSchedule
from gr00t.rl.pick.basket import BasketGeometry
from gr00t.rl.pick.basket_geometry import BasketGeometryBatch
from gr00t.rl.pick.basket_initialization import (
    BasketAdmissionInputs,
    basket_object_checks_batch,
    resample_basket_payloads,
)
from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
from gr00t.rl.pick.collision import ArmCollisionSamples
from gr00t.rl.pick.external_initialization import ExternalAdmissionInputs, scene_object_checks_batch
from gr00t.rl.pick.initialization import RobotOcclusionGeometryBatch, initial_visibility
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.pick.retention import HOLD_FRAMES
from gr00t.rl.pick.randomization import NoSafeRobotSpawn, sample_candidates_batch
from gr00t.rl.pick.scene_object_geometry import SceneObjectGeometryBatch
from gr00t.rl.pick.scene_selection import AdmissionSceneCache
from gr00t.rl.pick.settled_poses.initialization import SelectedSettledClasses
from gr00t.rl.pick.tensor_planning import EpisodeEnvironmentView, episode_in_world
from gr00t.rl.simulator.isaacsim.vlnverse_scene import discover_vlnverse_scenes
from gr00t.rl.task_runtime import BatchedTaskLoop, reset_task_rows
from gr00t.rl.utils.b2z1_asset import ROBOT_URDF


def payload_pose_stability(window, state, *, reference_frame="base"):
    """Measure external objects in world space and basket payloads relative to base."""
    root = state["root_states"]
    payload = torch.cat((state["object_state"][:, None], state["distractor_states"]), 1)
    if reference_frame == "world":
        positions = payload[..., :3].reshape(-1, 3)
        orientations = payload[..., 3:7].reshape(-1, 4)
    elif reference_frame in ("base", "gripper"):
        if reference_frame == "gripper":
            root = torch.cat((state["ee_pos"], state["ee_orn"]), -1)
        inverse = root[:, None, 3:7].expand_as(payload[..., 3:7]).clone()
        inverse[..., 1:] *= -1
        inverse = inverse.reshape(-1, 4)
        positions = _quat_rotate(inverse, (payload[..., :3] - root[:, None, :3]).reshape(-1, 3))
        orientations = _quat_multiply(inverse, payload[..., 3:7].reshape(-1, 4))
    else:
        raise ValueError(f"Unknown payload stability reference frame: {reference_frame}")
    rows = torch.arange(positions.shape[0], device=root.device)
    result = window.update({"ee_pos": positions, "ee_orn": orientations}, rows)
    return tuple(value.reshape(payload.shape[:2]) for value in result)


def update_pick_pose_stability(
    state, robot_stability, mask, payload_window, *, reference_frame="base"
):
    """Shared physical settle predicates for admission and its diagnostic probe."""
    stable, robot_steps, _ = robot_stability.update(state)
    payload_stable, position_spans, orientation_spans = payload_pose_stability(
        payload_window, state, reference_frame=reference_frame
    )
    counts = payload_window.count.reshape(len(robot_steps), mask.shape[1] + 1)
    object_steps = torch.where(payload_stable[:, 0], counts[:, 0], 0)
    other_steps = torch.where((payload_stable[:, 1:] | ~mask).all(-1), counts[:, 0], 0)
    return stable, robot_steps, object_steps, other_steps, position_spans, orientation_spans


def _external_resample_proposals(episodes, rows, cache, attempt):
    from gr00t.rl.pick.distractors import sample_nearby_objects_batch
    from gr00t.rl.pick.randomization import PickRandomizationConfig, select_and_serialize_batch

    grouped, proposals = {}, {}
    attempts_by_row = dict(
        zip(rows, [attempt] * len(rows) if isinstance(attempt, int) else attempt, strict=True)
    )
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig, load_sampling_config
    for row in rows:
        episode = episodes[row]
        grouped.setdefault((episode["scene_usd_path"],json.dumps(episode.get("support_sampling_config"),sort_keys=True),episode.get("support_request","any")), []).append(row)
    for (path, sampling_json, support_request), group in grouped.items():
        episode = episodes[group[0]]
        sampling_value=json.loads(sampling_json)
        config=PickRandomizationConfig(semantic_sampling=(SemanticSamplingConfig.from_dict(sampling_value) if sampling_value else load_sampling_config()),support_request=support_request)
        from gr00t.rl.simulator.isaacsim.scene_sources import original_scene_path

        record = discover_vlnverse_scenes(
            original_scene_path(path).parents[1], scene_ids=[episode["scene_id"]]
        )[0]
        geometry = cache.get(record, None)
        seeds = [
            int(
                np.random.SeedSequence(
                    [episodes[row]["seed"], attempts_by_row[row], 0x41444D49]
                ).generate_state(1)[0]
            )
            for row in group
        ]
        try:
            candidates = sample_candidates_batch(
                record, [episodes[row]["asset"] for row in group], geometry, seeds, config,
                semantic_requests=([episodes[row]["support_semantic"] for row in group] if all("support_semantic" in episodes[row] for row in group) else None)
            )
            from gr00t.rl.pick.spawn_collision import SpawnCollision
            spawn=SpawnCollision(geometry,seeds,config)
            spawn.filter_candidates(candidates,[episodes[row]['asset'] for row in group])
            selected, counts = select_and_serialize_batch(
                candidates,
                record,
                [episodes[row]["asset"] for row in group],
                seeds,
                [episodes[row].get("support_request","any") for row in group],
                config,
            )
        except NoSafeRobotSpawn as error:
            for row in group:
                proposals[row] = NoValidInitialScene(str(error))
            continue
        accepted = []
        for offset, (row, seed, placement) in enumerate(zip(group, seeds, selected, strict=True)):
            if placement is None:
                proposals[row] = NoValidInitialScene(
                    "No valid initial scene in batched resampling",
                    {"support_semantic": candidates[offset].get("sampled_semantic"),
                     "counts": {key: value[offset] for key, value in counts.items()}},
                )
                continue
            replacement = {**episodes[row], **placement}
            replacement["seed"] = episodes[row]["seed"]
            if episodes[row].get("pick_operation") == "pick_place":
                from gr00t.rl.pick.transfer_preparation import external_support_descriptor

                replacement["external_support"] = external_support_descriptor(replacement)
            replacement["randomization_attempt_seed"] = seed
            accepted.append((row, placement, replacement))
        if not accepted:
            continue
        assets = [
            [d["asset"] for d in episodes[row].get("distractors", [])] for row, _, _ in accepted
        ]
        distractors = sample_nearby_objects_batch(
            [placement for _, placement, _ in accepted],
            assets,
            geometry,
            counts=list(map(len, assets)),
            fixed_sequence=True,
            spawn_collision=spawn,
        )
        for (row, _, replacement), asset_row, (objects, diagnostics) in zip(
            accepted, assets, distractors, strict=True
        ):
            if len(objects) != len(asset_row):
                proposals[row] = NoValidInitialScene(
                    "Installed distractor assets have no complete supported placement",
                    diagnostics,
                )
            else:
                replacement["distractors"] = objects
                replacement["distractor_sampling"] = diagnostics
                proposals[row] = replacement
    return proposals


def _basket_retry_proposals(episodes, rows, basket, attempt, geometries, state, robot_steps, robot_clear, nonfoot):
    force=state['contact_forces_w'][:,nonfoot].norm(dim=-1).amax(-1)
    needs_robot=(robot_steps<InitialRobotStability.required_frames)|~robot_clear|(force>=CONTACT_LIMIT_N)
    requested=to_host(needs_robot[rows])
    robot_rows=[row for row,needed in zip(rows,requested,strict=True) if needed]
    source=list(episodes);failures={}
    if robot_rows:
        numbers=to_host(attempt)
        proposals=_resample_basket_robot_proposals(episodes,robot_rows,geometries,
            [number for number,needed in zip(numbers,requested,strict=True) if needed])
        for row,value in proposals.items():
            if isinstance(value,NoValidInitialScene):failures[row]=value
            else:source[row]=value
    active=[row for row in rows if row not in failures]
    numbers=attempt[torch.tensor([i for i,row in enumerate(rows) if row in active],device=attempt.device,dtype=torch.long)]
    result=resample_basket_payloads(source,active,basket,numbers) if active else {}
    return {**result,**failures}


def _resample_basket_robot_proposals(episodes, rows, geometries, attempt):
    """Task range adapter; shared sampling/safety selects a new robot pose."""
    from gr00t.rl.pick.randomization import PickRandomizationConfig, sample_fixed_approach_batch, _proposal_inputs
    from gr00t.rl.pick.spawn_collision import SpawnCollision
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    from gr00t.rl.robot_control.initialization_sampling import sample_grid_positions, sample_yaws, select_pose_candidates
    from gr00t.rl.pick.scene_selection import AdmissionSceneCache
    from gr00t.rl.simulator.isaacsim.scene_sources import original_scene_path
    cache=AdmissionSceneCache(episodes,geometries)
    groups={};results={}
    for row,number in zip(rows,attempt,strict=True):
        groups.setdefault(episodes[row]['scene_usd_path'],[]).append((row,number))
    for path,group in groups.items():
        owners=[row for row,_ in group]
        source=[episodes[row] for row in owners]
        seeds=[int(np.random.SeedSequence([e['seed'],number,0x524F424F]).generate_state(1)[0])
               for e,(_,number) in zip(source,group,strict=True)]
        try:
            record=discover_vlnverse_scenes(original_scene_path(path).parents[1],scene_ids=[source[0]['scene_id']])[0]
            # Borrow the geometry actually loaded for this episode. Discovery
            # resolves source aliases/overlays and can return a different path.
            geometry=cache.get(SimpleNamespace(usd_path=path),None);config=PickRandomizationConfig()
            draws=episode_uniform(torch.tensor(seeds,device=geometry.device),0x504C4143,config.candidates,3)
            if all('external_support' in e for e in source):
                candidates=sample_fixed_approach_batch(record,geometry,seeds,[e['external_support'] for e in source],config)
            else:
                occupancy,_=_proposal_inputs(record,geometry,config)
                xy=sample_grid_positions(occupancy.positions,draws[...,0]);yaw=sample_yaws(draws[...,1])
                candidates=[dict(base_xy=xy[i],base_yaw=yaw[i],station_xy=xy[i],station_yaw=yaw[i],
                    selection_priority=draws[i,:,2],checks={'valid':torch.ones(config.candidates,device=geometry.device,dtype=torch.bool)})
                    for i in range(len(source))]
            joints=torch.tensor([e['initial_arm_joints'] for e in source],device=geometry.device)
            spawn=SpawnCollision(geometry,seeds,config,initial_joints=joints)
            spawn.filter_candidates(candidates,[e['asset'] for e in source],include_target=False)
            valid=torch.stack([c['checks']['valid'] for c in candidates])
            priority=torch.stack([c['selection_priority'] for c in candidates])
            selected,found=select_pose_candidates(valid,priority)
            host=to_host({'found':found,'xy':torch.stack([c['base_xy'] for c in candidates])[torch.arange(len(source),device=geometry.device),selected],
                'yaw':torch.stack([c['base_yaw'] for c in candidates])[torch.arange(len(source),device=geometry.device),selected],
                'station':torch.stack([c['station_xy'] for c in candidates])[torch.arange(len(source),device=geometry.device),selected],
                'station_yaw':torch.stack([c['station_yaw'] for c in candidates])[torch.arange(len(source),device=geometry.device),selected]})
            for i,row in enumerate(owners):
                results[row]=({**episodes[row],'base_xy':host['xy'][i],'base_yaw':host['yaw'][i],
                    'station_xy':host['station'][i],'station_yaw':host['station_yaw'][i]} if host['found'][i]
                    else NoValidInitialScene('No collision-free robot retry in original task range'))
        except NoSafeRobotSpawn as error:
            for row in owners:
                results[row]=NoValidInitialScene(str(error))
    return results


def initial_robot_collision_checker(env, geometries):
    from gr00t.rl.robot_control.initialization_safety import supported_robot_clearance
    from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel
    from gr00t.rl.pick.approach_collision import scene_collision
    model=RobotCollisionModel(list(env.dof_names),env.device)
    room=scene_collision(BatchedSceneGeometry.from_views(geometries),env.scene.env_origins[:,2])
    return lambda state: supported_robot_clearance(model,state,
        lambda rows,corners,margin:room.clear(rows,corners,margin),
        ground_z=env.scene.env_origins[:,2])


def admit_pick_batch(runner, episodes, geometries, output, *, attempts=INITIALIZATION_POLICY.attempts, max_checks=INITIALIZATION_POLICY.max_checks, observer=None):
    if attempts < 1:
        raise ValueError("Scene admission requires at least one attempt")
    env, count = runner.env, runner.env.num_envs
    start_held = episodes[0].get("pick_operation") == "place_only"
    basket = (
        BasketGeometry.from_robot_usd(device=env.device)
        if episodes[0].get("task_type") == "pick_basket"
        else None
    )
    payload_reference_frame = "gripper" if start_held else "world" if basket is None else "base"
    collision = None
    state = env.get_control_state()
    limits = torch.tensor(
        read_arm_joint_limits(ROBOT_URDF).copy(),
        device=env.device,
        dtype=state["root_states"].dtype,
    )
    env.pick_arm_joint_limits = limits
    schedule = AdmissionSchedule(
        count,
        env.device,
        attempts=attempts,
        max_checks=max_checks,
        warmup_steps=INITIALIZATION_POLICY.warmup_steps,
        final_warmup_steps=INITIALIZATION_POLICY.warmup_steps,
    )
    admitted = schedule.admitted
    phase_timings = []
    history, checks, planning = [[] for _ in episodes], [None] * count, list(geometries)
    env.pick_initialization_history = history
    env.pick_initialization_proposals = [[copy.deepcopy(episode)] for episode in episodes]
    views = [
        EpisodeEnvironmentView(
            env, row, state, distractor_count=len(episode.get("distractors", []))
        )
        for row, episode in enumerate(episodes)
    ]
    names = state.get('contact_body_names', list(env.contact_sensor.body_names))
    nonfoot = torch.tensor(
        [i for i, name in enumerate(names) if not name.lower().endswith("foot")], device=env.device
    )
    if start_held:
        nonfoot = torch.tensor([i for i in nonfoot.tolist() if names[i].split("/")[-1].lower() not in ("link06", "grippermover")], device=env.device)
    held_steps = torch.zeros(count, device=env.device, dtype=torch.long)
    hand_support = None
    if start_held and episodes[0]['held_pose'].get('initialization') == 'random_in_hand_v1':
        from gr00t.rl.pick.held_initialization import InHandSupport
        hand_support = InHandSupport(episodes, env.device, dt=env.dt)
    basket_inputs = (
        BasketAdmissionInputs(episodes, state["distractor_states"].shape[1] + 1, env.device)
        if basket is not None
        else None
    )
    basket_geometry = (
        BasketGeometryBatch(
            [
                SimpleNamespace(static_scene=geometry, basket=basket, episode=episode)
                for geometry, episode in zip(geometries, episodes)
            ]
        )
        if basket is not None
        else None
    )
    external_rooms = BatchedSceneGeometry.from_views(geometries) if basket is None else None
    external_geometry = (
        SceneObjectGeometryBatch(episodes, external_rooms) if basket is None else None
    )
    robot_geometry = None
    resampling_scenes = AdmissionSceneCache(episodes, geometries) if basket is None else None
    selected_classes = SelectedSettledClasses(episodes, env.device)
    origins_host = to_host(env.scene.env_origins)
    row_ids = torch.arange(count, device=env.device)
    robot_collision_check=initial_robot_collision_checker(env,geometries)
    robot_stability = InitialRobotStability(count, env.device)
    robot_steps = robot_stability.streak
    object_steps, other_steps = torch.zeros_like(robot_steps), torch.zeros_like(robot_steps)
    maximum = state["distractor_states"].shape[1]
    mask = (
        torch.arange(maximum, device=env.device)[None]
        < torch.tensor([len(item.get("distractors", [])) for item in episodes], device=env.device)[
            :, None
        ]
    )
    payload_window = TensorStabilityWindow(
        count * (maximum + 1), env.device,
        max_position_span_m=0.01, max_orientation_span_rad=math.radians(1.0),
    )
    selected_pose_fallback_active = torch.zeros_like(admitted)
    first_pose_stable = torch.full_like(schedule.age, -1)
    pose_stable_frames = torch.zeros_like(schedule.age)
    stable = torch.zeros_like(admitted)
    robot_clear = torch.zeros_like(admitted)  # Cached CAD result is filled before any retry.
    position_spans = orientation_spans = None

    def publish_timing(timing):
        phase_timings.append(timing)
        (output / "admission_timing.json").write_text(
            json.dumps(phase_timings, separators=(",", ":")) + "\n"
        )
        print(
            f"[task:init] cohort={timing['cohort']} admitted={int(admitted.sum())}/{count} "
            f"timing={timing}",
            flush=True,
        )

    maximum_cohorts = schedule.max_physics_steps // schedule.cadence + 2 * attempts * count + 2
    # Failed ready rows can resample while partners settle. Cached plans are
    # checked again against the current state before the shared batch is released.
    for cohort in range(maximum_cohorts):
        cohort_started = time.perf_counter()
        if schedule.tick >= schedule.max_physics_steps:
            schedule.expire_shared_budget()
        finishing = cohort > 0 and not bool(schedule.active.any())
        pending = row_ids if cohort == 0 else schedule.layout_rows()
        proposed = torch.zeros_like(admitted)
        proposed[pending] = True
        reset_rows = pending
        if cohort and len(pending):
            pending_host = to_host(
                {"rows": pending, "attempts": schedule.attempt_index[pending] + 1}
            )
            pending_rows = pending_host["rows"]
            try:
                proposals = (
                    _resample_basket_robot_proposals(episodes, pending_rows, geometries, pending_host["attempts"])
                    if start_held else _external_resample_proposals(
                        episodes, pending_rows, resampling_scenes, pending_host["attempts"]
                    )
                    if basket is None
                    else _basket_retry_proposals(episodes,pending_rows,basket,
                        schedule.attempt_index[pending]+1,geometries,state,robot_steps,robot_clear,nonfoot)

                )
            except NoValidInitialScene as error:
                proposals = dict.fromkeys(pending_rows, error)
            for request_index, row in enumerate(pending_rows):
                episode = episodes[row]
                try:
                    replacement = proposals[row]
                    if isinstance(replacement, NoValidInitialScene):
                        raise replacement
                    if start_held:
                        from gr00t.rl.pick.held_initialization import initialize_held_episode
                        from gr00t.rl.pick.held_initialization import sample_object_in_hand
                        pose = copy.deepcopy(replacement["held_pose"])
                        if pose.get('initialization') == 'random_in_hand_v1':
                            pose['object_in_ee'] = sample_object_in_hand(replacement['seed'], pending_host['attempts'][request_index], asset=replacement['asset'], device=env.device)
                        initialize_held_episode(replacement, pose)
                    episode.clear()
                    episode.update(replacement)
                    env.pick_initialization_proposals[row].append(copy.deepcopy(episode))
                except NoValidInitialScene as error:
                    proposed[row] = False
                    checks[row] = {
                        "attempt": pending_host["attempts"][request_index],
                        "cohort": cohort,
                        "shared_physics_step": schedule.tick,
                        "accepted": False,
                        "reason": str(error),
                        "details": error.details,
                        "checks": {"nonpenetrating_resample_available": False},
                    }
                    history[row].append(checks[row])
            reset_rows = schedule.proposals(pending, proposed[pending])
            if not len(reset_rows) and not bool(schedule.waiting.any()):
                continue
        # Reset only new proposals; other rows keep their physical state and history.
        proposal_s = time.perf_counter() - cohort_started
        warmup_started = time.perf_counter()
        preserve_robot = None
        full_reset_rows = reset_rows
        if len(reset_rows) and cohort and basket is not None and hasattr(env, "reset_payload_rows"):
            body_force = state["contact_forces_w"][:, nonfoot].norm(dim=-1).amax(-1)
            preserve_robot = (robot_steps >= robot_stability.required_frames) & robot_clear & (body_force < CONTACT_LIMIT_N)
            full_reset_rows = reset_rows[~preserve_robot[reset_rows]]
            reset_task_rows(runner, reset_rows, preserve_robot=preserve_robot)
        else:
            reset_task_rows(runner, reset_rows)
        robot_stability.clear(full_reset_rows)
        object_steps[reset_rows], other_steps[reset_rows] = 0, 0
        held_steps[reset_rows] = 0
        if hand_support is not None:
            hand_support.clear(reset_rows, episodes)
        first_pose_stable[reset_rows], pose_stable_frames[reset_rows] = -1, 0
        if payload_window is not None and len(reset_rows):
            payload_rows = (
                reset_rows[:, None] * (maximum + 1)
                + torch.arange(maximum + 1, device=env.device)[None]
            ).flatten()
            payload_window.clear(payload_rows)
        stage = torch.ones(count, device=env.device, dtype=torch.int32)
        warmup_frames = (
            0 if finishing or not bool(schedule.waiting.any()) else int(schedule.next_wait())
        )
        settle = (
            BatchedTaskLoop(
                runner,
                [item["seed"] for item in episodes],
                max_steps=warmup_frames,
                success_stage=2,
                failure_stage=3,
            )
            if warmup_frames
            else None
        )
        buffers = TensorCommandBuffers.from_env(env)
        buffers.base.zero_()
        buffers.arm_joint_mode.fill_(True)
        buffers.arm_joint.copy_(
            torch.tensor([item["initial_arm_joints"] for item in episodes], device=env.device)
        )
        from gr00t.rl.pick.scene_adapter import initial_gripper_targets

        buffers.gripper.copy_(
            initial_gripper_targets(episodes, buffers.gripper).reshape_as(buffers.gripper)
        )
        if start_held:
            buffers.gripper.zero_()  # Reset at measured aperture, then maintain closing force as in carrying.

        state = env.get_control_state()
        for step, _ in () if settle is None else settle.ticks(stage):
            if hand_support is not None:
                hand_support.place(env.pick_object, state, schedule.waiting)
            settle.publish(buffers)
            state = (hand_support.step(env, settle.step)
                     if hand_support is not None else settle.step())["state"]
            if observer is not None:
                observer(cohort, step)
            schedule.advance()
            (stable, robot_steps, object_steps, other_steps, position_spans, orientation_spans) = (
                update_pick_pose_stability(
                    state,
                    robot_stability,
                    mask,
                    payload_window,
                    reference_frame=payload_reference_frame,
                )
            )
            if start_held:
                if hand_support is not None:
                    hand_support.observe({**state, 'object_stable': object_steps >= payload_window.window_size}, schedule.waiting)
                retained = state['object_gripper_contact'] & ~state['object_support_contact'] & stable
                if hand_support is not None:
                    retained &= hand_support.released & (hand_support.support_fraction == 0)
                held_steps = torch.where(retained & (object_steps >= payload_window.window_size), held_steps + 1, 0)
            pose_stable_now = stable & (object_steps >= payload_window.window_size) & (other_steps >= payload_window.window_size)
            waiting_ready = pose_stable_now & schedule.waiting
            first_pose_stable = torch.where(
                (first_pose_stable < 0) & waiting_ready, schedule.age, first_pose_stable
            )
            pose_stable_frames += waiting_ready.to(pose_stable_frames.dtype)
        warmup_step_count = 0 if settle is None else settle.physics_steps
        proposed.zero_()
        ready = stable & (object_steps >= payload_window.window_size) & (other_steps >= payload_window.window_size)
        if start_held:
            ready &= held_steps >= HOLD_FRAMES
        due = (
            torch.where(schedule.waiting)[0]
            if schedule.tick >= schedule.max_physics_steps
            else schedule.validation_rows(ready)
        )
        proposed[due] = True
        warmup_s = time.perf_counter() - warmup_started
        planning_started = time.perf_counter()
        force = state["contact_forces_w"][:, nonfoot].norm(dim=-1).amax(-1)
        robot_clear=robot_collision_check(state)
        selected_class_ok, selected_class_error = selected_classes.checks(state["object_state"])
        # The last permitted retry keeps the actual settled pose instead of
        # rejecting solely because its reviewed posture group differs.
        final_pose_retry = (
            (schedule.check_count + 1 >= schedule.max_checks - 1)
            | (schedule.attempt_index + 1 >= schedule.attempts)
            | (schedule.tick >= schedule.max_physics_steps)
        )
        selected_pose_fallback_allowed = selected_pose_fallback_active | final_pose_retry
        selected_class_accepted = selected_class_ok | selected_pose_fallback_allowed | start_held
        changed = ~selected_class_accepted
        if start_held:
            changed |= held_steps < HOLD_FRAMES
        changed |= ~robot_clear | ~stable | (object_steps < payload_window.window_size) | (other_steps < payload_window.window_size) | (force >= CONTACT_LIMIT_N)
        payload_states = torch.cat((state["object_state"][:, None], state["distractor_states"]), 1)
        active_payloads = torch.cat(
            (torch.ones(count, 1, device=env.device, dtype=torch.bool), mask), 1
        )
        root = state["root_states"]
        relative_linear = (
            payload_states[..., 7:10]
            - root[:, None, 7:10]
            - torch.cross(
                root[:, None, 10:13].expand_as(payload_states[..., :3]),
                payload_states[..., :3] - root[:, None, :3],
                dim=-1,
            )
        )
        initial_values = {
            "warmup_pose_stable_first_step": first_pose_stable,
            "warmup_pose_stable_frames_total": pose_stable_frames,
            "selected_settled_pose_error_deg": selected_class_error,
            "selected_settled_pose_group_matched": selected_class_ok,
            "settled_pose_retry_fallback_allowed": selected_pose_fallback_allowed,
            "payload_stability_position_limit_m": torch.full_like(selected_class_error, 0.01),
            "payload_stability_orientation_limit_rad": torch.full_like(selected_class_error, math.radians(1.0)),
            "initialization_check_number": schedule.check_count + 1,
            "initialization_check_limit": torch.full_like(schedule.check_count, schedule.max_checks),
            "warmup_elapsed_physics_steps": schedule.age,
            "nonfoot_contact_force_n": force,
            "robot_stable_frames": robot_steps,
            "object_stable_frames": object_steps,
            "distractors_stable_frames": other_steps,
            "root_state_world": root,
            "actual_joint_positions_rad": state["dof_pos"],
            "ee_position_world_m": state["ee_pos"],
            "ee_orientation_world_wxyz": state["ee_orn"],
            "initial_arm_joint_target_rad": buffers.arm_joint,
            "target_state_world": state["object_state"],
            "distractor_states_world": state["distractor_states"],
            "payload_present_mask": active_payloads,
            "payload_linear_speeds_world_m_s": payload_states[..., 7:10].norm(dim=-1),
            "payload_angular_speeds_world_rad_s": payload_states[..., 10:13].norm(dim=-1),
            "payload_linear_speeds_relative_to_base_m_s": relative_linear.norm(dim=-1),
            "payload_angular_speeds_relative_to_base_rad_s": (
                payload_states[..., 10:13] - root[:, None, 10:13]
            ).norm(dim=-1),
        }
        if "dof_vel" in state:
            initial_values["actual_joint_velocities_rad_s"] = state["dof_vel"]
        if payload_window is not None:
            suffix = "world" if basket is None else "relative_to_base"
            initial_values.update(
                {
                    "payload_pose_reference_frame": [payload_reference_frame] * count,
                    f"payload_position_spans_{suffix}_m": position_spans.masked_fill(
                        ~active_payloads, torch.nan
                    ),
                    f"payload_orientation_spans_{suffix}_rad": orientation_spans.masked_fill(
                        ~active_payloads, torch.nan
                    ),
                    "payload_pose_window_frames": payload_window.count.reshape(count, maximum + 1),
                }
            )
        for name in (
            "payload_linear_speeds_world_m_s",
            "payload_angular_speeds_world_rad_s",
            "payload_linear_speeds_relative_to_base_m_s",
            "payload_angular_speeds_relative_to_base_rad_s",
        ):
            initial_values[name] = initial_values[name].masked_fill(~active_payloads, torch.nan)
        if finishing:
            proposed |= admitted & changed
        # Revalidation also consumes the same finite per-seed budget. An old
        # acceptance cannot be reused after the state changed beyond that budget.
        over_budget = proposed & (schedule.check_count >= schedule.max_checks)
        schedule.admitted[over_budget] = False
        schedule.waiting[over_budget] = False
        schedule.needs_layout[over_budget] = False
        schedule.exhausted[over_budget] = True
        for row in to_host(torch.where(over_budget)[0]):
            checks[row]["accepted"] = False
            checks[row]["reason"] = "initialization_check_budget_exhausted_after_state_change"
            checks[row]["initialization_check_limit"] = schedule.max_checks
        proposed &= ~over_budget
        if not bool(proposed.any()):
            if finishing:
                break
            publish_timing(
                {
                    "cohort": cohort,
                    "reset_environments": len(reset_rows),
                    "reset_robots": len(full_reset_rows),
                    "payload_only_resets": len(reset_rows) - len(full_reset_rows),
                    "retained_environments": count - len(reset_rows),
                    "proposal_s": proposal_s,
                    "physics_steps": warmup_step_count,
                    "warmup_s": warmup_s,
                    "planning_and_transfer_s": time.perf_counter() - planning_started,
                    "export_s": 0.0,
                }
            )
            continue
        # Collider samples are immutable asset-local data, shared by retries.
        if collision is None:
            collision = ArmCollisionSamples(env)
        if basket is not None:
            basket_predicates, basket_metrics = basket_object_checks_batch(
                basket, state, *basket_inputs.hulls
            )
            batch_force = state["contact_forces_w"][:, nonfoot].norm(dim=-1).amax(-1)
            basket_predicates["robot_supported_pose_collision_free"]=robot_clear
            basket_predicates.update(
                physical_checks(stable, object_steps, other_steps, batch_force,
                                required_frames=payload_window.window_size)
            )
            basket_predicates["selected_settled_pose_group_matched_or_final_pose"] = selected_class_accepted
            scene_geometry = basket_geometry.update(state)
            acceptance_tensor = torch.stack(list(basket_predicates.values())).all(0)
            basket_host = to_host(
                {
                    "accepted": acceptance_tensor,
                    "checks": basket_predicates,
                    "metrics": basket_metrics,
                    "values": initial_values,
                }
            )
        else:
            if start_held:
                from gr00t.rl.pick.grasp_rules import asset_rule_support
                from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
                points, point_mask = asset_rule_support([e['asset'] for e in episodes], env.device)
                obj = state['object_state']
                gap = external_rooms.rigid_surface_clearance(obj[:, None, :3], obj[:, None, 3:7],
                    points, local_point_mask=point_mask, maximum_distance_m=GRASP_CLEARANCE_M + .0001)[:, 0]
                external_inputs = SimpleNamespace(counts=[1] * count)
                external_predicates = dict(stable_in_gripper=held_steps >= HOLD_FRAMES,
                    clear_of_scene=gap >= GRASP_CLEARANCE_M)
                external_metrics = dict(held_streak=held_steps, held_scene_clearance_m=gap)
                if hand_support is not None:
                    external_predicates['initial_hand_support_removed'] = hand_support.released
                    external_metrics['initial_hand_support_steps'] = hand_support.age
            else:
                external_inputs = ExternalAdmissionInputs(
                    episodes, env.scene.env_origins, state["distractor_states"].shape[1] + 1
                )
                external_predicates, external_metrics = scene_object_checks_batch(
                    state, external_rooms, external_inputs
                )
            scene_geometry = external_geometry.update(state)
            if not start_held:
                if robot_geometry is None:
                    robot_geometry = RobotOcclusionGeometryBatch(env)
                robot_occlusion = robot_geometry.update(env.robot.data.body_state_w)
                eye, heading, fov, self_clear, scene_clear = initial_visibility(
                    state, scene_geometry, robot_occlusion
                )
            force = state["contact_forces_w"][:, nonfoot].norm(dim=-1).amax(-1)
            error = torch.full((count,), torch.nan, device=env.device) if start_held else external_metrics["object_support_error_m"][:, 0]
            external_predicates["robot_supported_pose_collision_free"]=robot_clear
            external_predicates.update(physical_checks(stable, object_steps, other_steps, force,
                                                         required_frames=payload_window.window_size))
            if not start_held:
                external_predicates["selected_settled_pose_group_matched_or_final_pose"] = selected_class_accepted
            external_acceptance_tensor = torch.stack(list(external_predicates.values())).all(0)
            acceptance_tensor = external_acceptance_tensor
            external_visibility = {} if start_held else {
                name: value
                for name, value in {
                    "heading_within_60deg": heading >= 0.5,
                    "camera_distance_m": eye,
                    "heading_cosine": heading,
                    "in_camera_frame": fov,
                    "robot_not_occluding": self_clear,
                    "scene_not_occluding": scene_clear,
                }.items()
            }
            external_values = {
                name: value
                for name, value in {
                    "nonfoot_contact_force_n": force,
                    "target_support_error_m": error,
                    "robot_stable_frames": robot_steps,
                    "object_stable_frames": object_steps,
                    "distractors_stable_frames": other_steps,
                    "root_state_world": state["root_states"],
                    "target_state_world": state["object_state"],
                }.items()
            }
            external_values.update(initial_values)
            external_host = to_host(
                {
                    "accepted": acceptance_tensor,
                    "checks": external_predicates,
                    "visibility": external_visibility,
                    "values": external_values,
                    "metrics": external_metrics,
                }
            )
            external_accepted = external_host["accepted"]
            external_checks = external_host["checks"]
            external_visibility = external_host["visibility"]
            external_values = external_host["values"]
            external_metrics = external_host["metrics"]
        stage_host = to_host(
            {
                "proposed": proposed,
                "base_height": state["root_states"][:, 2],
                "attempt_indices": schedule.attempt_index,
                "row_steps": schedule.age,
            }
        )
        planning_s = time.perf_counter() - planning_started
        export_started = time.perf_counter()
        for row, requested in enumerate(stage_host["proposed"]):
            if not requested:
                continue
            episode = episode_in_world(episodes[row], origins_host[row])
            if basket is not None:
                payloads = 1 + len(episode.get("distractors", []))
                metrics = {
                    name: value[row][:payloads] for name, value in basket_host["metrics"].items()
                }
                metrics["initial_acceptance_values"] = {
                    name: value[row] for name, value in basket_host["values"].items()
                }
                plan = scene_geometry.select(row_ids[row : row + 1])
                plan.basket_static_scene = geometries[row]
                plan.basket_model = basket
                plan.basket_geometry_factory = basket_geometry
                plan.object_support_points = basket_inputs.supports[row]
            else:
                plan = scene_geometry.select(row_ids[row : row + 1])
                plan.external_geometry_factory = external_geometry
                metrics = {
                    name: (
                        [value[row][: external_inputs.counts[row] - (name == "distractor_states")]]
                        if isinstance(value[row], list)
                        else value[row]
                    )
                    for name, value in external_metrics.items()
                    if not name.startswith("grasp_rule.")
                }
                episode["grasp_rules"] = {
                    name.split(".", 1)[1]: value[row]
                    for name, value in external_metrics.items()
                    if name.startswith("grasp_rule.")
                }
                episodes[row]["grasp_rules"] = episode["grasp_rules"]
                metrics["grasp_rules_after_settle"] = episode["grasp_rules"]
                metrics["initial_visibility"] = {
                    name: values[row] for name, values in external_visibility.items()
                }
                metrics["initial_acceptance_values"] = {
                    name: values[row] for name, values in external_values.items()
                }
            accepted = (
                basket_host["accepted"][row] if basket is not None else external_accepted[row]
            )
            checks[row] = {
                "attempt": stage_host["attempt_indices"][row],
                "cohort": cohort,
                "shared_physics_step": schedule.tick,
                "accepted": accepted,
                "settle_steps": stage_host["row_steps"][row],
                "checks": (
                    {
                        **{key: value[row] for key, value in basket_host["checks"].items()},
                    }
                    if basket is not None
                    else {key: values[row] for key, values in external_checks.items()}
                ),
                "base_height_m": stage_host["base_height"][row],
                **metrics,
            }
            history[row].append(checks[row])
            planning[row] = plan
        selected_pose_fallback_active |= proposed & acceptance_tensor & ~selected_class_ok
        validated = torch.where(proposed)[0]
        schedule.finish(validated, acceptance_tensor[validated])
        timing = {
            "cohort": cohort,
            "final_revalidation": finishing,
            "reset_environments": len(reset_rows),
            "reset_robots": len(full_reset_rows),
            "payload_only_resets": len(reset_rows) - len(full_reset_rows),
            "retained_environments": count - len(reset_rows),
            "proposal_s": proposal_s,
            "physics_steps": warmup_step_count,
            "warmup_s": warmup_s,
            "planning_and_transfer_s": planning_s,
            "export_s": time.perf_counter() - export_started,
        }
        publish_timing(timing)
    else:
        raise RuntimeError("Admission scheduling exceeded its finite cohort bound")
    for view in views:
        view.state = state
    env.pick_initial_admitted = admitted.clone()
    return state, views, collision, checks, planning
