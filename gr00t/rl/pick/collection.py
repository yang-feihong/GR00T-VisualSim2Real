"""GPU packing of the shared 58-state/25-action collection contract."""

from gr00t.rl.data_collection.robot_frames import pack_control_frame

import torch

from gr00t.rl.data_collection.ee_commands import ACTION_SEMANTICS_VERSION

from gr00t.rl.data_collection.schema import DEFAULT_EE_RECORDING_MODE, validate_ee_recording_mode


class InitializationDebugRecorder:
    """Video-only admission observer; never publishes commands or steps physics."""

    def __init__(self, runner, seeds, output, task_kind):
        from gr00t.rl.data_collection.schema import camera_streams_for_mode

        self.manager = runner.rgb_camera_manager
        self.env = runner.env
        self.seeds, self.output = tuple(seeds), output
        self.task_kind = task_kind
        self.names = tuple(camera_streams_for_mode("six", task_kind=task_kind))
        self.encoders = {}
        self.frames = []
        self.state_frames = []
        self.sampling_stride = 5

    def capture(self, cohort, step):
        state = self.env.get_control_state()
        self.state_frames.append({
            "cohort": cohort,
            "cohort_step": step,
            **{key: state[key].detach().clone() for key in (
                "root_states", "object_state", "distractor_states",
            )},
        })
        if step % self.sampling_stride:
            return
        from gr00t.rl.data_collection.recording import StreamingVideoEncoder, compose_six_camera_mosaic
        from gr00t.rl.data_collection.schema import diagnostic_view_label

        images = self.manager.render_images_batch(
            list(range(len(self.seeds))), rig_names=self.names
        )
        for row, seed in enumerate(self.seeds):
            if row not in self.encoders:
                self.encoders[row] = StreamingVideoEncoder(
                    self.output / f"seed_{seed}/initialization_six_camera_mosaic.mp4",
                    (720, 1440, 3),
                )
            self.encoders[row].append(
                compose_six_camera_mosaic(
                    (
                        (
                            f"INIT {cohort}:{step} {diagnostic_view_label(name, self.task_kind)}",
                            images[row][name][0],
                        )
                        for name in self.names
                    ),
                    seed=seed,
                    frame_index=len(self.frames),
                )
            )
        self.frames.append({"frame_index": len(self.frames), "cohort": cohort, "cohort_step": step})

    def close(self):
        for encoder in self.encoders.values():
            encoder.close()
        self.state_frames = [{key: value.cpu() if isinstance(value, torch.Tensor) else value
                              for key, value in frame.items()} for frame in self.state_frames]



class PickEpisodeCollector:
    """Passive GPU frame capture; only contact audit/serialization uses the CPU."""

    PRE_KEYS = (
        "root_states",
        "dof_pos",
        "dof_vel",
        "ee_pos",
        "ee_orn",
        "object_state",
        "distractor_states",
    )
    POST_KEYS = PRE_KEYS + (
        "arm_position_target",
        "ee_goal_cart_world",
        "ee_goal_orn_quat_world",
        "base_command",
        "gripper_command",
        "object_finger_forces",
        "object_finger_friction_forces",
        "object_finger_contact_points",
        "contact_forces_w",
        "object_gripper_contact",
        "object_support_contact",
    )

    DEBUG_POST_KEYS = (
        "workflow_retry_index",
        "closing_gap_m",
        "closing_lateral_offset_m",
        "axial_phase",
        "ee_intended_goal_world",
        "ee_published_goal_world",
        "ee_tracking_offset_world",
        "ee_command_height_offset_m",
        "lowlevel_policy_observation",
        "lowlevel_policy_action",
        "physics_substep_dof_pos",
        "physics_substep_dof_vel",
        "physics_substep_torque",
        "physics_substep_position_target",
        "ee_goal_cart_local",
        "robot_body_state_w",
        "gripper_actuator_target",
        "gripper_contact_hold_active",
        "basket_payload_normal_reaction_w",
        "basket_payload_friction_reaction_w",
    )

    def __init__(self, env, *, debug=False, ee_recording_mode=DEFAULT_EE_RECORDING_MODE, diagnostic_root=None):
        from gr00t.rl.data_collection.schema import B2_JOINT_NAMES, CONTROL_DT

        if abs(float(env.dt) - CONTROL_DT) > 1e-8:
            raise ValueError("Pick collection requires the shared 50 Hz control rate")
        from gr00t.rl.data_collection.live_journal import LiveJournal
        self.live_journal = LiveJournal(diagnostic_root, metadata=dict(num_envs=env.num_envs))
        self.env = env
        self.ee_recording_mode = validate_ee_recording_mode(ee_recording_mode)
        self.debug = debug
        self.arm_ids = env.arm_joint_ids
        self.b2_ids = torch.tensor(
            [list(env.dof_names).index(name) for name in B2_JOINT_NAMES], device=env.device
        )
        self.gripper_id = int(env.gripper_joint_ids[0])
        self._live_columns = {}
        self.previous_arm = None
        self._packed = None
        self.camera_timing = [[] for _ in range(env.num_envs)]
        (
            self.states,
            self.actions,
            self.pre,
            self.post,
            self.stages,
            self.sim_times,
            self.contacts,
        ) = [], [], [], [], [], [], []

    def append(self, before, after, stage, *, joint_mode, contacts=()):
        from dataclasses import asdict

        self._packed = None
        state, action = pack_control_frame(
            before,
            after,
            arm_ids=self.arm_ids,
            b2_ids=self.b2_ids,
            gripper_id=self.gripper_id,
            previous_arm_position=self.previous_arm,
            joint_mode=joint_mode,
            dt=float(self.env.dt),
            ee_recording_mode=self.ee_recording_mode,
        )
        self.previous_arm = before["dof_pos"][:, self.arm_ids]
        self.states.append(state)
        self.actions.append(action)
        self.pre.append({key: before[key].detach() for key in self.PRE_KEYS})
        post_keys = self.POST_KEYS + tuple(
            key for key in self.DEBUG_POST_KEYS if self.debug and key in after
        )
        self.post.append({key: after[key].detach() for key in post_keys})
        self.stages.append(stage.detach().clone() if torch.is_tensor(stage) else stage)
        self.sim_times.append(float(before["sim_time"]))
        contacts = contacts.items() if isinstance(contacts, dict) else [(0, contacts)]
        for env_id, row_contacts in contacts:
            for contact in row_contacts:
                self.contacts.append(
                    {
                        "episode_index": env_id,
                        "frame_index": len(self.states) - 1,
                        "sim_time_ns": round(float(before["sim_time"]) * 1e9),
                        "interval_start_sim_time_ns": round(float(before["sim_time"]) * 1e9),
                        "interval_end_sim_time_ns": round(float(after["sim_time"]) * 1e9),
                        **asdict(contact),
                    }
                )

        if self.live_journal.enabled:
            for group in ('pre', 'post'):
                for key, value in getattr(self, group)[-1].items():
                    self._live_columns.setdefault(group+'/'+key, []).append(value)
                    self._live_columns.setdefault(group+'/'+key+'/frame_index', []).append(len(self.states)-1)
        self.checkpoint_diagnostics()

    def _diagnostic_buffers(self):
        buffers = dict(observation_state=self.states, action=self.actions,
                       stage=self.stages, sim_time=self.sim_times, contacts=self.contacts)
        buffers.update(self._live_columns)
        return buffers

    def checkpoint_diagnostics(self, *, force=False, metadata=None):
        # Avoid even constructing column views when diagnostics are disabled.
        journal = self.live_journal
        if journal.enabled:
            import time
            if force or len(self.states)-journal.last_frame >= journal.frames or time.monotonic()-journal.last_time >= journal.seconds:
                journal.checkpoint(self._diagnostic_buffers(), len(self.states), force=True, metadata=metadata)

    def prepare_finish(self):
        """Assemble/transfer each batch field once, independent of shard count."""
        if self._packed is not None:
            return self._packed
        if not self.states:
            raise ValueError("No control frames were collected")
        self.live_journal.close(self._diagnostic_buffers(), len(self.states))
        contacts = [[] for _ in range(self.env.num_envs)]
        for contact in self.contacts:
            contacts[contact["episode_index"]].append(contact)
        self._packed = {
            "observation_state": torch.stack(self.states).cpu(),
            "action": torch.stack(self.actions).cpu(),
            "pre": {
                key: torch.stack([frame[key] for frame in self.pre]).cpu() for key in self.PRE_KEYS
            },
            "post": {
                key: torch.stack([frame[key] for frame in self.post]).cpu() for key in self.post[0]
            },
            "stages": torch.stack(self.stages).cpu()
            if torch.is_tensor(self.stages[0])
            else self.stages,
            "arm_joint_ids": self.arm_ids.cpu(),
            "b2_joint_ids": self.b2_ids.cpu(),
            "contacts": contacts,
        }
        return self._packed

    def finish(self, *, env_id=None, frame_count=None):
        if not self.states:
            raise ValueError("No control frames were collected")
        if env_id is None:
            if self.env.num_envs != 1:
                raise ValueError("Batch capture requires explicit env_id when finalizing a shard")
            env_id = 0
        if not 0 <= env_id < self.env.num_envs:
            raise ValueError("Shard environment id is outside the batch")
        count = len(self.states) if frame_count is None else frame_count
        if not 0 < count <= len(self.states):
            raise ValueError("Invalid shard frame count")

        packed = self.prepare_finish()

        def row(values):
            # Materialize an independent episode row, never retain batch storage.
            return values[:count, env_id].clone(memory_format=torch.contiguous_format)

        if torch.is_tensor(self.stages[0]):
            from gr00t.rl.pick.stages import PickStage

            stages = [PickStage(value).name for value in packed["stages"][:count, env_id].tolist()]
        else:
            stages = self.stages[:count]
        return {
            "observation_state": row(packed["observation_state"]),
            "action_semantics_version": ACTION_SEMANTICS_VERSION,
            "ee_recording_mode": self.ee_recording_mode,
            "action": row(packed["action"]),
            "pre": {key: row(value) for key, value in packed["pre"].items()},
            "post": {key: row(value) for key, value in packed["post"].items()},
            "stages": stages,
            "sim_times": self.sim_times[:count],
            "camera_timing": [row for row in self.camera_timing[env_id] if row["frame_index"] < count],
            "contacts": [
                {**contact, "episode_index": 0}
                for contact in packed["contacts"][env_id]
                if contact["frame_index"] < count
            ],
            "joint_names": list(self.env.dof_names),
            "arm_joint_ids": packed["arm_joint_ids"],
            "b2_joint_ids": packed["b2_joint_ids"],
            "gripper_joint_id": self.gripper_id,
        }


def create_pick_contact_audit(env):
    from gr00t.rl.data_collection.contact_audit import SubstepContactAudit

    return SubstepContactAudit.create(env, max_contact_data_per_env=1024)
