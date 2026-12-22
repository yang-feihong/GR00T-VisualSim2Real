"""Passive per-episode collector for the AutoOpen physical data standard."""

from __future__ import annotations

from gr00t.rl.data_collection.episode import EpisodeData


from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from gr00t.rl.auto_open.gap_clearance_gpu import BACKEND_VERSION as GAP_BACKEND_VERSION
import torch

from gr00t.rl.auto_open.control import _through_tail_clearance
from gr00t.rl.robot_control.acceptance import (
    MIDDLE_PRESET_POSITION_TOLERANCE_RAD,
    MIDDLE_PRESET_STABLE_FRAMES,
)
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian

from gr00t.rl.data_collection.schema import (
    B2_JOINT_NAMES,
    CONTROL_HZ,
    dataset_tool_quaternion_from_gripper_quaternion,
    dataset_tool_pose_from_gripper_pose,
    DEFAULT_EE_RECORDING_MODE,
    dataset_tool_rotation,
    ee_recording_metadata,
    validate_ee_recording_mode,
    height_invariant_pose,
    pack_action,
    pack_observation_state,
    quaternion_wxyz_to_matrix,
    camera_streams_for_mode,
    transform_collection_images,
)
from gr00t.rl.data_collection.auto_open_standard import (
    TERMINAL_ARM_JOINT_SPEED_RAD_S,
    physical_phase_for_autoopen_stage,
)
from gr00t.rl.data_collection.recording import StreamingVideoEncoder
from .ee_commands import ACTION_SEMANTICS_VERSION
from .contact_audit import SubstepContactAudit
from .fisheye_border import FisheyeBorderAugmenter


def _numpy(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class AutoOpenStandardEpisodeCollector:
    """Record one environment without participating in AutoOpen decisions."""

    ee_recording_mode = DEFAULT_EE_RECORDING_MODE

    def __init__(
        self,
        runner,
        controller,
        *,
        episode_index: int,
        seed: int,
        video_staging_root: Path | None = None,
        capture_images: bool = True,
        camera_mode: str = "dual",
        env_id: int = 0,
        contact_audit=None,
        ee_recording_mode: str = DEFAULT_EE_RECORDING_MODE,
    ):
        self.runner = runner
        self.env = runner.env
        self.controller = controller
        # Bound from the shared GPU geometry metadata before capture.
        self.gap_measurement_height_m = None
        self.env_id = int(env_id)
        if not 0 <= self.env_id < int(self.env.num_envs):
            raise ValueError("env_id is outside the vectorized environment batch")
        self.episode_index = int(episode_index)
        self.seed = int(seed)
        self.contact_audit = contact_audit or SubstepContactAudit.create(self.env)
        self.ee_recording_mode = validate_ee_recording_mode(ee_recording_mode)
        self._owns_contact_audit = contact_audit is None
        if self._owns_contact_audit:
            self.contact_audit.attach()
        self.states = []
        self.actions = []
        self.images = defaultdict(list)
        self.video_encoders = {}
        self._fisheye_borders = {}
        self._instance_recorder = None
        self.video_staging_root = (
            None if video_staging_root is None else Path(video_staging_root)
        )
        self.capture_images = bool(capture_images)
        self.camera_mode = str(camera_mode)
        self.camera_streams = camera_streams_for_mode(self.camera_mode)
        if self.capture_images != bool(self.camera_streams):
            raise ValueError("capture_images must agree with camera_mode")
        self.audit = defaultdict(list)
        self.contacts = []
        self.events = {}
        self.timing = defaultdict(float)
        self._pending = None
        from .live_journal import LiveJournal
        self.live_journal = LiveJournal(
            None if video_staging_root is None else Path(video_staging_root).parent.parent / 'live_diagnostics',
            metadata=dict(episode_index=self.episode_index, seed=self.seed, env_id=self.env_id))
        self.last_root_state = None
        self.last_root_state_frame_index = None
        self.last_root_state_source = None
        self._previous_arm_position = None
        self._middle_preset_interval = False
        self._middle_preset_reset_complete = False
        self._middle_preset_stable_frames = 0

        dof_names = list(self.env.dof_names)
        self.arm_indices = np.asarray(
            [dof_names.index(name) for name in self.env.arm_joint_names], dtype=np.int64
        )
        self.b2_indices = np.asarray(
            [dof_names.index(name) for name in B2_JOINT_NAMES], dtype=np.int64
        )
        self.gripper_index = int(_numpy(self.env.gripper_joint_ids).reshape(-1)[0])
        body_names = list(self.env.body_names)
        self.foot_indices = np.asarray(
            [body_names.index(name) for name in self.env.cfg.foot_body_names],
            dtype=np.int64,
        )

    @property
    def contact_view_description(self):
        return self.contact_audit.description

    def checkpoint_diagnostics(self, *, force=False, metadata=None):
        if self.live_journal.enabled:
            self.live_journal.checkpoint(self._diagnostic_buffers(), len(self.actions),
                                         force=force, metadata=metadata)

    def _diagnostic_buffers(self):
        return dict(observation_state=self.states, action=self.actions,
                    contacts=self.contacts, **{'audit/'+k: v for k, v in self.audit.items()})

    def close(self):
        self.live_journal.close(self._diagnostic_buffers(), len(self.actions))
        if self._owns_contact_audit:
            self.contact_audit.detach()
        for encoder in self.video_encoders.values():
            encoder.close()
        if getattr(self, '_instance_recorder', None) is not None:
            self._instance_recorder.finish()

    def capture_before_step(
        self, state, high_level_action, *, door_gap_m, stage_name=None, begin_contact_tick=True,
        rendered_images=None,
    ):
        """Latch t[k]; optional rendered_images comes from the shared batch renderer."""
        if not np.isfinite(door_gap_m) or door_gap_m < 0:
            raise ValueError("Missing or invalid shared GPU door-gap measurement")
        if self._pending is not None:
            raise RuntimeError("previous standard-data frame has not been completed")
        stage_name = stage_name or self.controller.stage.name
        frame_index = len(self.states)
        sim_time_ns = int(round(frame_index * 20_000_000))
        if self.capture_images:
            phase_start = time.perf_counter()
            rgb_frames = (self._read_current_images() if rendered_images is None
                          else self._read_current_images(rendered_images))
            from .timing import camera_frame_timing
            if not hasattr(self, "camera_timing"):
                self.camera_timing = []
            self.camera_timing.extend(camera_frame_timing(
                self.runner.rgb_camera_manager, self.env_id, frame_index, sim_time_ns,
                self.camera_streams,
            ))
            self.timing["image_read_s"] += time.perf_counter() - phase_start
            if bool(getattr(getattr(getattr(self, 'env', None), 'cfg', None), 'rgb_camera_instance_ids', False)):
                from .instance_segmentation import InstanceSegmentationRecorder
                if getattr(self, '_instance_recorder', None) is None:
                    import tempfile
                    root = self.video_staging_root or Path(tempfile.mkdtemp(prefix='doorman-instance-'))
                    self._instance_recorder = InstanceSegmentationRecorder(root/'instance_segmentation', self.camera_streams)
                self._instance_recorder.append(self._last_camera_capture, frame_index, sim_time_ns)
            phase_start = time.perf_counter()
            images = transform_collection_images(
                self._augment_data_fisheye_borders(rgb_frames),
                self.camera_mode,
            )
            self.timing["image_transform_s"] += time.perf_counter() - phase_start
            phase_start = time.perf_counter()
            for name, image in images.items():
                if self.video_staging_root is None:
                    self.images[name].append(image)
                    continue
                encoder = self.video_encoders.get(name)
                if encoder is None:
                    encoder = StreamingVideoEncoder(
                        self.video_staging_root / name / "episode.mp4",
                        tuple(self._shape_by_key[name]),
                    )
                    self.video_encoders[name] = encoder
                encoder.append(image)
            self.timing["video_enqueue_wait_s"] += time.perf_counter() - phase_start

        phase_start = time.perf_counter()
        snapshot = self._snapshot_state(state)
        self.states.append(snapshot["packed_state"])
        self._append_state_audit(snapshot, frame_index, sim_time_ns, stage_name, door_gap_m)
        if begin_contact_tick:
            self.contact_audit.begin_tick()
        self.timing["state_snapshot_s"] += time.perf_counter() - phase_start
        self._pending = {
            "state": state,
            "snapshot": snapshot,
            "high": np.asarray(high_level_action, dtype=np.float32).copy(),
            "stage_name": stage_name,
            "frame_index": frame_index,
            "sim_time_ns": sim_time_ns,
        }

    def _augment_data_fisheye_borders(self, frames):
        """CPU encoding boundary shared by official dual and debug six replay."""
        manager = self.runner.rgb_camera_manager
        result = {}
        for name, image in frames.items():
            if name not in self._fisheye_borders:
                spec = manager.camera_spec_for_env(name, self.env_id)
                self._fisheye_borders[name] = FisheyeBorderAugmenter(
                    self.seed, name, spec
                )
            result[name] = self._fisheye_borders[name].apply(_numpy(image))
        return result

    def _read_current_images(self, rendered_images=None):
        """Read both 50 Hz sensors once per integer control tick.

        The generic preview publisher uses floating-point period comparisons,
        which can skip a nominal 20 ms instant such as 60 ms.  Dataset timing
        is an integer tick clock, so it reads the already-updated sensor data
        directly and rejects any missing modality.
        """
        manager = self.runner.rgb_camera_manager
        if manager is None or not manager.enabled:
            raise RuntimeError("standard data collection requires an RGB camera manager")
        source_names = tuple(self.camera_streams)
        images_by_name = rendered_images
        if images_by_name is None:
            images_by_name = manager.render_images(
                env_id=self.env_id,
                rig_names=source_names,
                update=True,
            )
        self._last_camera_capture = images_by_name
        frames = {}
        for name in source_names:
            images = images_by_name.get(name, ())
            if len(images) != 1:
                raise RuntimeError(
                    f"camera {name} returned {len(images)} frames at dataset tick"
                )
            frames[name] = images[0]
        return frames

    @property
    def _shape_by_key(self):
        return {
            stream["key"]: stream["shape"]
            for stream in self.camera_streams.values()
        }

    def complete_after_step(
        self,
        result,
        *,
        contacts=None,
        target_height_invariant_pose=None,
        command_height_invariant_pose=None,
        joint_mode=None,
        ee_inverse_input_world=None,
        ee_inverse_output_world=None,
    ):
        """Attach the target actually dispatched over [t[k], t[k+1])."""
        if self._pending is None:
            raise RuntimeError("capture_before_step must precede complete_after_step")
        pending = self._pending
        phase_start = time.perf_counter()
        post_state = result["state"]
        command_terminal = pending['stage_name'] in ('SUCCESS','FAILURE')
        self.last_root_state = (
            pending['snapshot']['root'] if command_terminal
            else _numpy(post_state['root_states'])[0]
        ).copy()
        self.last_root_state_frame_index = int(pending['frame_index']) + int(not command_terminal)
        self.last_root_state_source = 'pre_physics_terminal' if command_terminal else 'post_physics'
        arm_target = _numpy(post_state["arm_position_target"])[0].astype(np.float32)
        arm_raw_target = _numpy(post_state["arm_raw_position_target"])[0].astype(
            np.float32
        )
        base_dispatched = _numpy(post_state["base_command"])[0].astype(np.float32)
        gripper_dispatched = float(_numpy(post_state["gripper_command"])[0, 0])
        gripper_actuator_target = float(
            _numpy(post_state["gripper_actuator_target"])[0, 0]
        )
        inactive, reset = self._mode_flags(
            pending["snapshot"], arm_raw_target, joint_mode=joint_mode
        )
        target_pose = (
            self._target_height_invariant_pose(pending["snapshot"], arm_target)
            if target_height_invariant_pose is None
            else np.asarray(target_height_invariant_pose, dtype=np.float32)
        )
        command_position = _numpy(post_state["ee_goal_cart_world"])[0].astype(np.float32)
        command_quaternion = _numpy(post_state["ee_goal_orn_quat_world"])[0].astype(np.float32)
        if command_height_invariant_pose is None:
            root = pending["snapshot"]["root"]
            command_pose = height_invariant_pose(
                root[:3], root[3:7], command_position,
                dataset_tool_rotation(quaternion_wxyz_to_matrix(command_quaternion), ee_recording_mode=self.ee_recording_mode),
            )
        else:
            command_pose = np.asarray(command_height_invariant_pose, dtype=np.float32)
        packed_action = pack_action(
            base_command=base_dispatched,
            arm_teleop_inactive=inactive,
            arm_reset=reset,
            height_invariant_ee=command_pose,
            control_height_invariant_ee=target_pose,
            gripper_target=gripper_dispatched,
        )
        self.actions.append(packed_action)
        self.timing["action_pack_s"] += time.perf_counter() - phase_start

        phase_start = time.perf_counter()
        if contacts is None:
            contacts = self.contact_audit.end_tick()
        max_impulse = max((row.max_normal_impulse for row in contacts), default=0.0)
        max_force = max((row.max_contact_force for row in contacts), default=0.0)
        max_penetration = max(
            (row.max_penetration_depth for row in contacts), default=0.0
        )
        self.audit["max_normal_impulse"].append(max_impulse)
        self.audit["max_contact_force"].append(max_force)
        self.audit["max_penetration_depth"].append(max_penetration)
        self.audit["ccd_triggered"].append(False)
        self.audit["base_command_pre"].append(pending["high"][:3])
        self.audit["base_command_dispatched"].append(base_dispatched)
        self.audit["arm_joint_target_pre"].append(arm_raw_target)
        self.audit["arm_joint_target_dispatched"].append(arm_target)
        self.audit["arm_joint_position_target"].append(arm_target)
        self.audit["ee_goal_cart_world"].append(command_position)
        self.audit["ee_goal_orn_quat_world"].append(command_quaternion)
        self.audit["ee_command_height_invariant"].append(command_pose)
        self.audit["ee_control_height_invariant"].append(target_pose)
        self.audit["arm_cartesian_command_active"].append(not (inactive or reset))
        if ee_inverse_input_world is not None:
            self.audit["ee_inverse_input_world"].append(
                np.asarray(ee_inverse_input_world, dtype=np.float32)
            )
            self.audit["ee_inverse_output_world"].append(
                np.asarray(ee_inverse_output_world, dtype=np.float32)
            )
        self.audit["gripper_target_pre"].append(float(pending["high"][9]))
        self.audit["gripper_target_dispatched"].append(gripper_dispatched)
        self.audit["gripper_actuator_target"].append(gripper_actuator_target)
        self.audit["arm_teleop_inactive_pre"].append(inactive)
        self.audit["arm_teleop_inactive_dispatched"].append(inactive)
        self.audit["arm_reset_pre"].append(reset)
        self.audit["arm_reset_dispatched"].append(reset)
        self.audit["release_opening"].append(
            bool(_numpy(post_state.get("release_opening", np.zeros(1, dtype=bool)))[0])
        )
        self.audit["release_separating_handle_contacts"].append(
            _numpy(post_state.get("release_separating_handle_contacts", np.zeros((1, 2), dtype=bool)))[0]
        )
        self.audit["doorway_projection_gap_m"].append(
            float(_numpy(post_state.get("doorway_projection_gap_m", np.full(1, np.nan)))[0])
        )
        self._append_post_state_audit(post_state, pending["frame_index"] + 1)
        for row in contacts:
            self.contacts.append(
                {
                    "episode_index": self.episode_index,
                    "frame_index": pending["frame_index"],
                    "sim_time_ns": pending["sim_time_ns"],
                    "interval_start_sim_time_ns": pending["sim_time_ns"],
                    "interval_end_sim_time_ns": pending["sim_time_ns"] + int(round(float(self.env.dt) * 1e9)),
                    **row.__dict__,
                }
            )
        self._record_events(post_state)
        self.timing["contact_finalize_s"] += time.perf_counter() - phase_start
        self._pending = None
        self.checkpoint_diagnostics()

    def recorded_root_state(self, initial_full_root):
        """Return the last observed control boundary, including zero-step rows."""
        if self.last_root_state is not None:
            return (self.last_root_state, self.last_root_state_frame_index,
                    self.last_root_state_source)
        initial_full_root = np.asarray(initial_full_root)
        if initial_full_root.shape != (13,):
            raise ValueError('Initial diagnostic root must include pose and velocities (13 values)')
        return initial_full_root.copy(),0,'initial_before_control'

    def _append_post_state_audit(self, state, state_frame_index):
        """Record the exact t[k+1] state used by FSM acceptance after action k."""
        for key in (
            "lowlevel_policy_observation", "lowlevel_policy_action",
            "physics_substep_dof_pos", "physics_substep_dof_vel",
            "physics_substep_torque", "physics_substep_position_target",
        ):
            if key in state:
                self.audit[key].append(_numpy(state[key])[0].reshape(-1).copy())
        root = _numpy(state["root_states"])[0]
        dof_pos = _numpy(state["dof_pos"])[0]
        dof_vel = _numpy(state["dof_vel"])[0]
        ee_position = _numpy(state["ee_pos"])[0]
        ee_quaternion = _numpy(state["ee_orn"])[0]
        door_q = _numpy(state["door_joint_position"])[0]
        door_qd = _numpy(state["door_joint_velocity"])[0]
        handle_forces = _numpy(
            state.get(
                "handle_finger_contact_forces_w",
                np.zeros((1, 2, 3), dtype=np.float32),
            )
        )[0]
        handle_points = _numpy(
            state.get(
                "handle_finger_contact_points_w",
                np.full((1, 2, 3), np.nan, dtype=np.float32),
            )
        )[0]
        finger_forces = _numpy(
            state.get(
                "finger_contact_forces_w",
                np.zeros((1, 2, 3), dtype=np.float32),
            )
        )[0]
        self.audit["post_state_frame_index"].append(int(state_frame_index))
        self.audit["post_root_state"].append(root)
        self.audit["post_all_joint_position"].append(dof_pos)
        self.audit["post_all_joint_velocity"].append(dof_vel)
        self.audit["post_gripper_joint_velocity"].append(
            dof_vel[self.gripper_index]
        )
        self.audit["post_gripper_ee_pose_world_xyzw"].append(
            np.concatenate((ee_position, ee_quaternion[[1, 2, 3, 0]]))
        )
        self.audit["post_door_hinge_position"].append(
            door_q[self.controller.hinge_idx]
        )
        self.audit["post_door_hinge_velocity"].append(
            door_qd[self.controller.hinge_idx]
        )
        self.audit["post_handle_position"].append(
            door_q[self.controller.handle_joint_idx]
        )
        self.audit["post_handle_velocity"].append(
            door_qd[self.controller.handle_joint_idx]
        )
        self.audit["post_door_latch_position"].append(
            self._door_latch_position(door_q)
        )
        self.audit["post_door_latch_state"].append(self._door_latch_label(state))
        self.audit["post_handle_finger_contact_forces_world"].append(
            handle_forces.reshape(-1)
        )
        self.audit["post_handle_finger_contact_points_world"].append(
            handle_points.reshape(-1)
        )
        self.audit["post_finger_contact_forces_world"].append(
            finger_forces.reshape(-1)
        )

    def finish(self, acceptance_reasons=(), provenance=None):
        if self._pending is not None:
            raise RuntimeError("cannot finish with an incomplete control frame")
        for encoder in self.video_encoders.values():
            encoder.close()
        encode_times = [
            float(encoder.encode_wall_s) for encoder in self.video_encoders.values()
        ]
        self.timing["video_encode_worker_s_sum"] = sum(encode_times)
        self.timing["video_encode_worker_s_max"] = max(encode_times, default=0.0)
        return EpisodeData(
            episode_index=self.episode_index,
            seed=self.seed,
            observation_state=np.asarray(self.states, dtype=np.float32).reshape(-1, 58),
            action=np.asarray(self.actions, dtype=np.float32).reshape(-1, 25),
            images={name: tuple(frames) for name, frames in self.images.items()},
            raw_audit={name: np.asarray(values) for name, values in self.audit.items()},
            staged_videos={
                name: encoder.path for name, encoder in self.video_encoders.items()
            },
            image_frame_counts={
                name: encoder.frame_count for name, encoder in self.video_encoders.items()
            },
            instance_segmentation=(self._instance_recorder.finish()
                if getattr(self, '_instance_recorder', None) is not None else {}),
            raw_contacts=tuple(self.contacts),
            camera_timing=tuple(getattr(self, "camera_timing", ())),
            event_frames=dict(self.events),
            acceptance_reasons=tuple(acceptance_reasons),
            provenance={
                **dict(provenance or {}),
                **ee_recording_metadata(self.ee_recording_mode),
                "action_semantics_version": ACTION_SEMANTICS_VERSION,
                "door_latch_state_definition": {
                    "version": 2,
                    "source": getattr(self, "_latch_state_source", "not_recorded"),
                    "native_definition": "applied physics latch locked state, including release/relock memory",
                },
                "door_latch_position_source": (
                    "measured_joint_position" if self.controller.latch_joint_idx >= 0
                    else "virtual_bolt_from_actual_handle_angle_30mm_per_45deg"
                ),
                "door_gap_measurement": {
                    "version": "free_jamb_collider_section_angle_width_cap_v2",
                    "audit_field": "door_edge_gap_m",
                    "measurement_height_world_m": self.gap_measurement_height_m,
                    "backend": GAP_BACKEND_VERSION,
                    "definition": "min(section_distance, max(0, abs(angle_rad)*width_m-thickness_m))",
                },
                "fisheye_border_augmentation": {
                    name: border.metadata
                    for name, border in self._fisheye_borders.items()
                },
            },
        )

    def _door_latch_position(self, door_q):
        if self.controller.latch_joint_idx >= 0:
            return float(door_q[self.controller.latch_joint_idx])
        # Two-joint native doors have a virtual bolt, not a measured bolt DOF.
        from gr00t.rl.scene.door_physics import NativeLatchCfg
        cfg = NativeLatchCfg()
        return float(door_q[self.controller.handle_joint_idx]) * cfg.bolt_travel_m / cfg.handle_travel_rad

    def _door_latch_label(self, state):
        if "door_latch_locked" in state:
            if state["door_latch_locked"] is None:
                raise RuntimeError("Cannot record latch state before mechanism physics initialization")
            self._latch_state_source = "native_physics_locked_state"
            return "locked" if bool(_numpy(state["door_latch_locked"]).reshape(-1)[0]) else "unlocked"
        # Procedural doors without the native latch driver retain their existing
        # position-based definition, explicitly distinguished in provenance.
        if self.controller.latch_joint_idx < 0:
            raise RuntimeError('Native door requires its physical latch state')
        self._latch_state_source = "legacy_bolt_retraction_20mm"
        latch = float(_numpy(state["door_joint_position"])[0, self.controller.latch_joint_idx])
        return "unlocked" if latch >= 0.02 else "locked"

    def _snapshot_state(self, state):
        root = _numpy(state["root_states"])[0]
        dof_pos = _numpy(state["dof_pos"])[0]
        dof_vel = _numpy(state["dof_vel"])[0]
        ee_position = _numpy(state["ee_pos"])[0]
        ee_quaternion = _numpy(state["ee_orn"])[0]
        ee_rotation = quaternion_wxyz_to_matrix(ee_quaternion)
        tool_position, tool_rotation = dataset_tool_pose_from_gripper_pose(
            ee_position, ee_rotation, ee_recording_mode=self.ee_recording_mode
        )
        tool_quaternion = dataset_tool_quaternion_from_gripper_quaternion(
            ee_quaternion, ee_recording_mode=self.ee_recording_mode
        )
        body_state = _numpy(state["robot_body_state_w"])[0]
        contact_forces = _numpy(state["contact_forces_w"])[0]
        foot_forces = contact_forces[self.foot_indices]
        foot_normal_force = np.maximum(foot_forces[:, 2], 0.0)
        door_q = _numpy(state["door_joint_position"])[0]
        door_qd = _numpy(state["door_joint_velocity"])[0]
        arm_position = np.asarray(dof_pos[self.arm_indices], dtype=np.float64)
        if self._previous_arm_position is None:
            arm_velocity = np.zeros_like(arm_position)
        else:
            arm_velocity = (arm_position - self._previous_arm_position) * CONTROL_HZ
        self._previous_arm_position = arm_position.copy()
        packed_state = pack_observation_state(
            arm_position=arm_position,
            arm_velocity=arm_velocity,
            gripper_feedback=dof_pos[self.gripper_index],
            b2_position=dof_pos[self.b2_indices],
            b2_velocity=dof_vel[self.b2_indices],
            root_position_world=root[:3],
            root_quaternion_wxyz=root[3:7],
            root_linear_velocity_world=root[7:10],
            root_angular_velocity_world=root[10:13],
            actual_tool_position_world=tool_position,
            actual_tool_rotation_world=tool_rotation,
        )
        return {
            "packed_state": packed_state,
            "root": root,
            "dof_pos": dof_pos,
            "dof_vel": dof_vel,
            "arm_velocity": arm_velocity,
            "ee_position": ee_position,
            "ee_quaternion": ee_quaternion,
            "tool_position": tool_position,
            "tool_rotation": tool_rotation,
            "tool_quaternion": tool_quaternion,
            "body_state": body_state,
            "foot_forces": foot_forces,
            "foot_normal_force": foot_normal_force,
            "door_q": door_q,
            "door_qd": door_qd,
            "door_latch_state": self._door_latch_label(state),
            "handle_finger_contact_forces": _numpy(
                state.get(
                    "handle_finger_contact_forces_w",
                    np.zeros((1, 2, 3), dtype=np.float32),
                )
            )[0],
            "handle_finger_contact_points": _numpy(
                state.get(
                    "handle_finger_contact_points_w",
                    np.full((1, 2, 3), np.nan, dtype=np.float32),
                )
            )[0],
            "finger_contact_forces": _numpy(
                state.get(
                    "finger_contact_forces_w",
                    np.zeros((1, 2, 3), dtype=np.float32),
                )
            )[0],
        }

    def _append_state_audit(self, value, frame_index, sim_time_ns, stage_name, door_gap_m):
        controller = self.controller
        self.audit["episode_index"].append(self.episode_index)
        self.audit["frame_index"].append(frame_index)
        self.audit["sim_time_ns"].append(sim_time_ns)
        self.audit["base_image_capture_time_ns"].append(sim_time_ns)
        self.audit["wrist_image_capture_time_ns"].append(sim_time_ns)
        self.audit["root_position_world"].append(value["root"][:3])
        self.audit["root_quaternion_xyzw"].append(value["root"][[4, 5, 6, 3]])
        self.audit["root_linear_velocity_world"].append(value["root"][7:10])
        self.audit["root_angular_velocity_world"].append(value["root"][10:13])
        self.audit["arm_joint_position"].append(value["dof_pos"][self.arm_indices])
        self.audit["arm_joint_velocity"].append(value["arm_velocity"])
        self.audit["physx_arm_joint_velocity"].append(
            value["dof_vel"][self.arm_indices]
        )
        self.audit["gripper_feedback"].append(value["dof_pos"][self.gripper_index])
        self.audit["all_joint_position"].append(value["dof_pos"])
        self.audit["all_joint_velocity"].append(value["dof_vel"])
        self.audit["gripper_joint_velocity"].append(
            value["dof_vel"][self.gripper_index]
        )
        self.audit["gripper_ee_pose_world_xyzw"].append(
            np.concatenate(
                (value["ee_position"], value["ee_quaternion"][[1, 2, 3, 0]])
            )
        )
        self.audit["handle_finger_contact_forces_world"].append(
            value["handle_finger_contact_forces"].reshape(-1)
        )
        self.audit["handle_finger_contact_points_world"].append(
            value["handle_finger_contact_points"].reshape(-1)
        )
        self.audit["finger_contact_forces_world"].append(
            value["finger_contact_forces"].reshape(-1)
        )
        self.audit["b2_joint_position"].append(value["dof_pos"][self.b2_indices])
        self.audit["b2_joint_velocity"].append(value["dof_vel"][self.b2_indices])
        self.audit["foot_position_world"].append(
            value["body_state"][self.foot_indices, :3].reshape(-1)
        )
        self.audit["foot_contact"].append(value["foot_normal_force"] > 1.0)
        self.audit["foot_normal_force"].append(value["foot_normal_force"])
        self.audit["ee_pose_world_xyzw"].append(
            np.concatenate(
                (value["tool_position"], value["tool_quaternion"][[1, 2, 3, 0]])
            )
        )
        self.audit["door_hinge_position"].append(value["door_q"][controller.hinge_idx])
        self.audit["door_hinge_velocity"].append(value["door_qd"][controller.hinge_idx])
        self.audit["door_edge_gap_m"].append(float(door_gap_m))
        self.audit["handle_position"].append(value["door_q"][controller.handle_joint_idx])
        self.audit["handle_velocity"].append(value["door_qd"][controller.handle_joint_idx])
        latch = self._door_latch_position(value["door_q"])
        self.audit["door_latch_position"].append(latch)
        self.audit["door_latch_state"].append(value["door_latch_state"])
        self.audit["robot_clear_of_door"].append(
            bool(
                _through_tail_clearance(
                    controller, self._pending_state_view(value)
                )
                > 0.0
            )
        )
        self.audit["autoopen_stage"].append(stage_name)
        self.audit["physical_phase"].append(
            physical_phase_for_autoopen_stage(stage_name)
        )

    @staticmethod
    def _pending_state_view(snapshot):
        return {"root_states": snapshot["root"][None, :]}

    def _mode_flags(self, snapshot, arm_raw_target, *, joint_mode=None):
        if joint_mode is None:
            joint_mode = bool(
                _numpy(self.env.teleop_arm_joint_control_mask)[
                    getattr(self, "env_id", 0)
                ]
            )
        else:
            joint_mode = bool(joint_mode)
        if not joint_mode:
            self._clear_middle_preset_mode()
            return False, False

        middle_target = np.asarray(
            self.controller.middle_arm_joint_target, dtype=np.float32
        )
        returning_to_middle = np.allclose(
            np.asarray(arm_raw_target, dtype=np.float32),
            middle_target,
            rtol=0.0,
            atol=1.0e-6,
        )
        if not returning_to_middle:
            self._clear_middle_preset_mode()
            return True, False

        arm_position = np.asarray(snapshot["dof_pos"])[self.arm_indices]
        arm_velocity = np.asarray(snapshot["arm_velocity"])
        middle_reached = bool(
            np.max(np.abs(arm_position - middle_target))
            < MIDDLE_PRESET_POSITION_TOLERANCE_RAD
            and np.max(np.abs(arm_velocity))
            < TERMINAL_ARM_JOINT_SPEED_RAD_S
        )
        if not self._middle_preset_interval:
            self._middle_preset_interval = True
            self._middle_preset_reset_complete = middle_reached
            self._middle_preset_stable_frames = 0

        if self._middle_preset_reset_complete:
            return True, False

        self._middle_preset_stable_frames = (
            self._middle_preset_stable_frames + 1 if middle_reached else 0
        )
        if self._middle_preset_stable_frames >= MIDDLE_PRESET_STABLE_FRAMES:
            self._middle_preset_reset_complete = True
            return True, False
        return False, True

    def _clear_middle_preset_mode(self):
        self._middle_preset_interval = False
        self._middle_preset_reset_complete = False
        self._middle_preset_stable_frames = 0

    def _target_height_invariant_pose(self, snapshot, arm_target):
        root_position = torch.as_tensor(snapshot["root"][:3], dtype=torch.float64)[None]
        root_quaternion_xyzw = torch.as_tensor(
            snapshot["root"][[4, 5, 6, 3]], dtype=torch.float64
        )[None]
        arm = torch.as_tensor(arm_target, dtype=torch.float64)[None]
        position, rotation, _ = b2z1_gripper_pose_and_jacobian(
            root_position, root_quaternion_xyzw, arm
        )
        tool_position, tool_rotation = dataset_tool_pose_from_gripper_pose(
            position[0].numpy(), rotation[0].numpy(), ee_recording_mode=self.ee_recording_mode
        )

        return height_invariant_pose(
            snapshot["root"][:3],
            snapshot["root"][3:7],
            tool_position,
            tool_rotation,
        )

    def _record_events(self, state):
        frame = len(self.actions) - 1
        if (
            "handle_unlocked" not in self.events
            and self._door_latch_label(state) == "unlocked"
        ):
            self.events["handle_unlocked"] = frame
        if (
            "door_gap_20mm" not in self.events
            and float(self.audit["door_edge_gap_m"][-1]) >= 0.02
        ):
            self.events["door_gap_20mm"] = frame
        if "robot_clear" not in self.events and bool(self.audit["robot_clear_of_door"][-1]):
            self.events["robot_clear"] = frame
