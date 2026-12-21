"""Task-neutral model prefix -> expert continuation on the shared batch loop.

Scheduling follows the vendored visual_wholebody deployment helpers. Physics
continues in both SYNC and RTC; takeover never resets robot or payload.
"""

import base64
import json
import math
import time
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .dagger_transport import WholebodyJSONClient


@dataclass
class DaggerHooks:
    # All callbacks run on the simulation thread. A takeover callback may replan
    # or select the task stage from live state; default resumes the frozen FSM.
    instruction: object = None  # (row, state) -> str
    should_takeover: object = None  # (step, state) -> bool, whole rank in v1
    on_takeover: object = None  # (fsm, planner, state, buffers) -> None
    instruction_batch: object = None  # (rows, state) -> str or sequence[str]


def add_dagger_arguments(parser):
    parser.add_argument("--dagger", action="store_true")
    parser.add_argument("--dagger_endpoint", default="tcp://172.23.63.45:54322")
    parser.add_argument("--dagger_model_seconds", type=float, default=10.0)
    parser.add_argument("--dagger_timeout_seconds", type=float, default=30.0)
    parser.add_argument("--dagger_mode", choices=("SYNC", "RTC"), default="SYNC")
    parser.add_argument("--dagger_image_hz", type=float, default=4.0)
    parser.add_argument("--dagger_instruction", default="")
    parser.add_argument("--dagger_target_realtime_factor", type=float, default=1.0)
    parser.add_argument('--dagger_start_mode', choices=('model', 'expert', 'random'), default='random')
    parser.add_argument('--dagger_expert_min_seconds', type=float, default=0.)
    parser.add_argument('--dagger_expert_max_seconds', type=float, default=3.)
    parser.add_argument('--dagger_model_min_seconds', type=float, default=None)
    parser.add_argument('--dagger_keep_progress_deg', type=float, default=5.)
    parser.add_argument('--dagger_adjust_progress_deg', type=float, default=15.)
    parser.add_argument('--dagger_admission_seconds', type=float, default=.5)
    parser.add_argument('--dagger_max_model_envs', type=int, default=0, help='Concurrent model envs; 0 uses all local envs')


def create_dagger(args, runner, seeds):
    if not getattr(args, "dagger", False):
        return None
    validate_dagger_task(args)
    if args.collection_camera_mode not in ('none', 'dual') or getattr(args, 'disable_rgb_cameras', False):
        raise ValueError('DAgger requires live dual inference cameras; recording mode may be none or dual')
    from gr00t.rl.auto_open.dagger_session import PushDaggerSession
    return PushDaggerSession(
        runner,
        seeds,
        output=args.output_dir,
        endpoint=args.dagger_endpoint,
        model_seconds=args.dagger_model_seconds,
        timeout=args.dagger_timeout_seconds,
        mode=args.dagger_mode,
        image_hz=args.dagger_image_hz,
        instruction=args.dagger_instruction,
        hooks=getattr(args, "dagger_hooks", None),
        target_factor=args.dagger_target_realtime_factor,
        dataset_root=args.dataset_dir,
        start_mode=getattr(args, 'dagger_start_mode', 'random'),
        expert_seconds=(getattr(args, 'dagger_expert_min_seconds', 0.),
                        getattr(args, 'dagger_expert_max_seconds', 3.)),
        model_min_seconds=getattr(args, 'dagger_model_min_seconds', None),
        keep_progress=math.radians(getattr(args, 'dagger_keep_progress_deg', 5.)),
        adjust_progress=math.radians(getattr(args, 'dagger_adjust_progress_deg', 15.)),
        admission_seconds=getattr(args,'dagger_admission_seconds',.5),
        max_model_envs=getattr(args,'dagger_max_model_envs',0),
    )


def validate_dagger_task(args):
    if getattr(args, 'dagger', False) and (
            getattr(args, 'task_kind', 'door') != 'door'
            or getattr(args, 'door_motion', 'push') != 'push'):
        raise ValueError('DAgger currently supports push-door collection only')


def finite_vector(value, size):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected finite model vector[{size}]")
    return result


def rotation6d(value):
    value = finite_vector(value, 6)
    a = value[:3]
    a = a / max(np.linalg.norm(a), 1e-12)
    b = value[3:] - a * np.dot(a, value[3:])
    b = b / max(np.linalg.norm(b), 1e-12)
    if np.linalg.norm(a) < 0.99 or np.linalg.norm(b) < 0.99:
        raise ValueError("Degenerate model rotation6d")
    return np.stack((a, b, np.cross(a, b)), axis=1)


def physical_state(env, state, row):
    """Build named v2 physical state; dataset base_pose/twist order differs."""
    from gr00t.rl.data_collection.schema import B2_JOINT_NAMES, height_invariant_pose, quaternion_wxyz_to_matrix, root_rpy

    def cpu(value):
        return value.detach().cpu().numpy()

    root = cpu(state["root_states"][row])
    q, qd = cpu(state["dof_pos"][row]), cpu(state["dof_vel"][row])
    arm_ids = [env.dof_names.index(name) for name in env.arm_joint_names]
    leg_ids = [env.dof_names.index(name) for name in B2_JOINT_NAMES]
    grip_id = int(env.gripper_joint_ids.flatten()[0])
    rotation = quaternion_wxyz_to_matrix(root[3:7])
    roll, pitch, yaw = root_rpy(root[3:7])
    pose = height_invariant_pose(
        root[:3],
        root[3:7],
        cpu(state["ee_pos"][row]),
        quaternion_wxyz_to_matrix(cpu(state["ee_orn"][row])),
    )
    return dict(
        arm_position=q[arm_ids].tolist(),
        arm_velocity=qd[arm_ids].tolist(),
        gripper_position=[float(q[grip_id])],
        leg_position=q[leg_ids].tolist(),
        leg_velocity=qd[leg_ids].tolist(),
        base_roll_pitch_height=[roll, pitch, float(root[2])],
        base_twist=np.concatenate((rotation.T @ root[7:10], rotation.T @ root[10:13])).tolist(),
        base_pose=[float(root[0]), float(root[1]), yaw],
        ee_pose=pose.tolist(),
    )


def apply_target(env, fsm, state, buffers, row, target, catalog=None):
    """Publish model actions as raw inputs, without expert compensation."""
    from scipy.spatial.transform import Rotation

    rows = torch.tensor([row], dtype=torch.long, device=env.device)
    from .dagger_actions import bypass_model_feedback
    bypass_model_feedback(fsm, rows)
    velocity = finite_vector(target["base_velocity"], 3)
    buffers.base[row] = torch.as_tensor(
        velocity if target["base_enabled"] else np.zeros(3),
        device=env.device,
        dtype=buffers.base.dtype,
    )
    gripper = float(target["gripper_position"])
    if not math.isfinite(gripper):
        raise ValueError("Nonfinite model gripper target")
    buffers.gripper[row, 0] = gripper
    mode = target["arm_mode"]
    if mode == "hold":
        # Hold the last published arm target; never run expert commands here.
        return
    if mode == "reset":
        if catalog:
            selector = target["reset_preset_id"]
            if int(selector) != selector or not 0 <= selector < len(catalog):
                raise ValueError("Invalid model reset preset ID")
            joints = finite_vector(catalog[int(selector)]["joint_target"], 6)
        else:
            # Same legacy middle preset as the local expert initialization.
            joints = finite_vector(env.cfg.doorman_arm_joint_init_center, 6)
    elif mode == "target" and "arm_position" in target:
        joints = finite_vector(target["arm_position"], 6)
    elif mode == "target":
        pose = finite_vector(target["ee_pose"], 9)
        root = state["root_states"][row].detach().cpu().numpy()
        from gr00t.rl.data_collection.schema import root_rpy

        yaw = root_rpy(root[3:7])[2]
        c, s = math.cos(yaw), math.sin(yaw)
        yaw_rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        position = yaw_rotation @ (pose[6:] + np.array([0.22, 0, 0.7]))
        position += np.array([root[0], root[1], 0])
        xyzw = torch.as_tensor(
            Rotation.from_matrix(yaw_rotation @ rotation6d(pose[:6])).as_quat(),
            device=env.device,
            dtype=buffers.base.dtype,
        )[None]
        fsm.arm_raw_pose_target(
            rows,
            torch.as_tensor(position, device=env.device, dtype=buffers.base.dtype)[None],
            xyzw[:, [3, 0, 1, 2]],
            buffers,
        )
        return
    else:
        raise ValueError(f"Unknown model arm mode: {mode}")
    buffers.arm_joint_mode[rows] = True
    buffers.arm_joint[row] = torch.as_tensor(
        joints, device=env.device, dtype=buffers.arm_joint.dtype
    )


class DaggerSession:
    def __init__(
        self,
        runner,
        seeds,
        *,
        output,
        endpoint,
        model_seconds=10.0,
        timeout=30.0,
        mode="SYNC",
        image_hz=4.0,
        target_factor=1.0,
        instruction="",
        hooks=None,
        client_factory=WholebodyJSONClient,
        dataset_root=None,
        start_clients=True,
    ):
        from .vla_reference.chunk_scheduling import ChunkSchedulingMode
        from .vla_reference.simulation_timing import (
            SimulationClock,
            SimulationImageClock,
            validate_image_hz,
        )
        from .vla_reference.trajectory_control import SE2TrajectoryController
        from .vla_reference.execution_clock import PublishedClock

        self.runner, self.env = runner, runner.env
        self.dataset_root = dataset_root
        self.seeds = tuple(seeds)
        if not self.seeds or len(self.seeds)!=self.env.num_envs:
            raise ValueError("DAgger requires one seed for each simulator environment")
        self.hooks = hooks or DaggerHooks()
        self.instruction = instruction
        self.dt = float(self.env.dt)
        if not math.isfinite(model_seconds) or model_seconds < 0:
            raise ValueError("DAgger model duration must be finite and nonnegative")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("DAgger timeout must be positive")
        if not math.isclose(self.dt, 0.02, abs_tol=1e-8):
            raise ValueError("wholebody deployment requires 50 Hz control")
        self.mode = ChunkSchedulingMode.parse(mode)
        self.image_hz = validate_image_hz(image_hz, 1 / self.dt)
        self.clock, self.image_clock = (
            SimulationClock(target_factor),
            SimulationImageClock(1 / self.dt),
        )
        self.execution_clock = PublishedClock()
        self.execution_clock.publish(1, 0, self.image_clock.timestamp(0))
        self.execution_clocks = [self.execution_clock] + [PublishedClock() for _ in seeds[1:]]
        for clock in self.execution_clocks[1:]:
            clock.publish(1, 0, self.image_clock.timestamp(0))
        self.model_steps = math.ceil(model_seconds / self.dt)
        self.timeout = timeout
        self.started = time.monotonic()
        self.history = [deque(maxlen=512) for _ in seeds]
        self.images = [deque(maxlen=512) for _ in seeds]
        self.chunks = [None] * len(seeds)
        self.sequence = [-1] * len(seeds)
        self.index = [0] * len(seeds)
        self.controllers = [SE2TrajectoryController(1 / self.dt) for _ in seeds]
        self.last_received = [self.started] * len(seeds)
        self.generation = 0
        self.last_submitted = [0] * len(seeds)
        self.sync_wait = [None] * len(seeds)
        self.completed = [False] * len(seeds)
        self.last_targets = [None] * len(seeds)
        self.command_sampled_ns = [0] * len(seeds)
        self.waiting = [True] * len(seeds)
        self.expert = False
        self.closed = False
        output.mkdir(parents=True, exist_ok=True)
        self.log = (output / "dagger_control.jsonl").open("w")
        self.log_lock = threading.RLock()
        self.clients = []
        self.client_factory, self.endpoint = client_factory, endpoint
        self.initial_observation_rows = [True]*len(seeds)
        try:
            if start_clients:
                self.open_clients()
        except BaseException:
            self.close()
            raise
        self.write(
            dict(
                event="start",
                seeds=list(seeds),
                endpoint=endpoint,
                scheduling=self.mode.value,
                model_steps=self.model_steps,
                dt=self.dt,
                image_hz=self.image_hz,
                target_realtime_factor=target_factor,
                expert_labels_during_model=False,
            )
        )

    def open_clients(self, predecessors=(), rows=None):
        from .dagger_async import AsyncModelClient
        rows = range(len(self.seeds)) if rows is None else rows
        if not self.clients:
            self.clients = [None]*len(self.seeds)
        for row in rows:
            client = self.client_factory(self.endpoint, self.timeout, mode=self.mode.value)
            client.required_sessions = getattr(self, 'max_model_envs', min(len(self.seeds), 32))
            if row < len(predecessors) and predecessors[row] is not None:
                client.predecessor = predecessors[row].client
            self.clients[row] = AsyncModelClient(client, execution_clock=self.execution_clocks[row])

    def write(self, value):
        with self.log_lock:
            self.log.write(json.dumps(value, allow_nan=False) + "\n")
            self.log.flush()

    def use_model(self, step, state, fsm, planner, buffers):
        if self.expert:
            return False
        reason = "timer" if step >= self.model_steps else None
        if (
            reason is None
            and self.hooks.should_takeover
            and self.hooks.should_takeover(step, state)
        ):
            reason = "task_hook"
        if reason is None:
            return True
        self.expert = True
        self.chunks = [None] * len(self.seeds)
        for client in self.clients:
            if client is not None:
                client.close()
        self.write(
            dict(event="takeover", step=step, simulation_seconds=step * self.dt, reason=reason)
        )
        if self.hooks.on_takeover:
            self.hooks.on_takeover(fsm, planner, state, buffers)
        return False

    def command_expert(self, step, state, fsm, buffers):
        return False

    def observe(self, step, state, rows=None):
        from .ee_commands import command_height_invariant_poses

        executed = (
            command_height_invariant_poses(
                state["root_states"],
                state["ee_goal_cart_world"],
                state["ee_goal_orn_quat_world"],
                ee_recording_mode="physical",
            )
            .detach()
            .cpu()
            .tolist()
        )
        for row in (range(len(self.seeds)) if rows is None else rows):
            physical = physical_state(self.env, state, row)
            self.history[row].append(
                dict(
                    step=step,
                    state=physical,
                    sequence=-1 if self.chunks[row] is None else self.chunks[row]["sequence"],
                    index=self.index[row],
                    executed_base_velocity=state["base_command"][row].detach().cpu().tolist(),
                    executed_ee_pose=executed[row],
                    executed_command=self.execution_metadata(row, state),
                    sampled_ns=self.image_clock.timestamp(step),
                    command_sampled_ns=self.command_sampled_ns[row],
                    state_valid=True,
                )
            )

    def execution_metadata(self, row, state):
        target = self.last_targets[row]
        if target is None:
            return None
        reset = target["arm_mode"] == "reset"
        reset_joints = None
        if reset:
            catalog = self.chunks[row].get("reset_preset_catalog")
            reset_joints = (
                catalog[int(target["reset_preset_id"])]["joint_target"]
                if catalog
                else list(self.env.cfg.doorman_arm_joint_init_center)
            )
        return dict(
            arm_teleop_inactive=float(target["arm_mode"] == "hold"),
            arm_reset=float(reset),
            gripper_target=float(state["gripper_command"][row, 0]),
            reset_joint_target=reset_joints,
        )

    def capture_images(self, step, rows=None):
        import cv2

        from gr00t.rl.data_collection.schema import transform_dataset_images

        rows = list(range(len(self.seeds))) if rows is None else list(rows)
        if not rows:
            return
        rendered = self.runner.rgb_camera_manager.render_images_batch(
            rows, rig_names=["base_0_rgb", "left_wrist_0_rgb"]
        )
        timestamp = self.image_clock.timestamp(step)
        for row in rows:
            images = transform_dataset_images(
                {key: value[0] for key, value in rendered[row].items()}
            )

            def jpeg(key):
                ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(images[key], cv2.COLOR_RGB2BGR))
                if not ok:
                    raise RuntimeError("DAgger JPEG encoding failed")
                return base64.b64encode(encoded).decode("ascii")

            self.images[row].append(
                dict(
                    base_jpeg=jpeg("observation.images.base_0_rgb"),
                    wrist_jpeg=jpeg("observation.images.left_wrist_0_rgb"),
                    base_time_ns=timestamp,
                    wrist_time_ns=timestamp,
                )
            )

    def submit(self, row, step, state, *, infer=True, pending=None):
        instruction = (
            self.hooks.instruction(row, state) if self.hooks.instruction else self.instruction
        )
        if not isinstance(instruction, str):
            raise ValueError("DAgger instruction hook must return str")
        observation = dict(
            epoch=1, source_step=step, instruction=instruction,
            samples=list(self.history[row]), frames=list(self.images[row]),
            observed_wall_time_ns=time.monotonic_ns(), infer=infer, execution_enabled=True)
        if pending is None:
            self.clients[row].submit_latest(observation)
        else:
            pending[row] = observation
        self.write(dict(event="observation_queued", row=row, step=step, generation=self.generation))

    def install(self, row, step):
        from .vla_reference.chunk_scheduling import chunk_install_start_index

        chunk = self.clients[row].pop_latest()
        if chunk is None:
            current = self.chunks[row]
            executing = current is not None and self.index[row] < len(current['targets'])
            if not executing and time.monotonic() - self.last_received[row] > self.timeout:
                raise TimeoutError("DAgger model result became stale")
            return
        if (
            chunk["epoch"] != 1
            or not 0 <= chunk["source_step"] <= step
            or chunk["sequence"] <= self.sequence[row]
            or not math.isclose(float(chunk["dt"]), self.dt, abs_tol=1e-6)
        ):
            raise ValueError("Stale or incompatible DAgger action chunk")
        if not chunk["targets"]:
            raise ValueError("Empty DAgger action chunk")
        skip = chunk_install_start_index(
            self.mode,
            current_step=step,
            source_step=chunk["source_step"],
            execution_started=self.chunks[row] is not None,
        )
        self.sequence[row] = chunk["sequence"]
        self.last_received[row] = time.monotonic()
        self.write(
            dict(
                event="chunk",
                row=row,
                step=step,
                sequence=chunk["sequence"],
                source_step=chunk["source_step"],
                targets=len(chunk["targets"]),
                skipped_steps=skip,
            )
        )
        if skip < len(chunk["targets"]):
            self.chunks[row], self.index[row] = chunk, skip

    def command(self, step, state, fsm, buffers, *, rows=None, manage_cartesian=True):
        from .vla_reference.chunk_scheduling import may_install_chunk
        from .vla_reference.trajectory_control import trajectory_reference

        rows = list(range(len(self.seeds))) if rows is None else list(rows)
        if manage_cartesian and hasattr(fsm, 'prepare_cartesian_feedback'):
            fsm.prepare_cartesian_feedback(state)
        from .dagger_actions import bypass_model_feedback
        bypass_model_feedback(fsm, torch.tensor(rows, device=self.env.device, dtype=torch.long))
        initial = [row for row in rows if self.initial_observation_rows[row]]
        if initial:
            self.observe(step, state, initial)
            self.capture_images(step, initial)
            pending = {}
            for row in initial:
                self.initial_observation_rows[row] = False
                self.submit(row, step, state, pending=pending)
            self.publish_observations(pending)
        for row in rows:
            chunk = self.chunks[row]
            exhausted = chunk is None or self.index[row] >= len(chunk["targets"])
            if may_install_chunk(
                self.mode, execution_enabled=True, current_chunk_exhausted=exhausted
            ):
                try:
                    self.install(row, step)
                except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
                    if not self.model_error(row, step, exc):
                        raise
                    buffers.base[row] = 0.
                    continue
            chunk = self.chunks[row]
            target = (
                None
                if chunk is None or self.index[row] >= len(chunk["targets"])
                else chunk["targets"][self.index[row]]
            )
            self.completed[row] = False
            self.waiting[row] = target is None
            if target is None:
                self.last_targets[row] = dict(arm_mode="hold")
                # Reference apply_vla_action(None): zero base, hold arm/gripper.
                buffers.base[row] = 0.0
                continue
            if "base_pose" in target and target["base_enabled"]:
                poses = np.asarray(
                    [entry["base_pose"] for entry in chunk["targets"]], dtype=np.float64
                )
                reference, velocity = trajectory_reference(poses, self.index[row], self.dt)
                actual = np.asarray(physical_state(self.env, state, row)["base_pose"])
                target = dict(
                    target,
                    base_velocity=self.controllers[row].command(
                        control_epoch=1,
                        sim_step=step,
                        actual_pose=actual,
                        target_pose=reference,
                        reference_velocity_world=velocity,
                    ),
                )
            apply_target(
                self.env, fsm, state, buffers, row, target, chunk.get("reset_preset_catalog")
            )
            self.last_targets[row] = target
            # Rendering may take longer than a network timeout to consume a
            # healthy SYNC chunk. Start the idle-result budget after progress.
            self.last_received[row] = time.monotonic()
            self.index[row] += 1
            self.completed[row] = self.index[row] >= len(chunk["targets"])
        if manage_cartesian and hasattr(fsm, 'complete_cartesian_feedback'):
            fsm.complete_cartesian_feedback(buffers)

    def model_error(self, row, step, error):
        return False

    def publish_observations(self, pending):
        from .dagger_async import publish_observations
        publish_observations(self.clients, pending)

    def after_publish(self, step, rows=None):
        """Confirm adoption at publication, before pacing, recording or physics."""
        for row in (range(len(self.seeds)) if rows is None else rows):
            client = self.clients[row]
            if client is None:
                continue
            current = self.chunks[row]
            client.executed(-1 if current is None else current["sequence"], self.index[row])
            self.command_sampled_ns[row] = self.image_clock.timestamp(step)

    def after_step(self, step, state, rows=None):
        from .vla_reference.chunk_scheduling import (
            observation_due,
            should_submit_camera_observation,
        )

        self.clock.advance(self.dt)
        rows = list(range(len(self.seeds))) if rows is None else list(rows)
        for row in rows:
            self.execution_clocks[row].publish(1, step, self.image_clock.timestamp(step))
        self.observe(step, state, rows)
        if step >= self.model_steps:
            return
        if observation_due(step, self.image_hz, 1 / self.dt):
            self.generation += 1
            self.capture_images(step, rows)
        pending = {}
        for row in rows:
            submit, self.sync_wait[row] = should_submit_camera_observation(
                self.mode,
                image_generation=self.generation,
                last_submitted_generation=self.last_submitted[row],
                execution_enabled=True,
                completed_chunk=self.completed[row],
                sync_wait_after_generation=self.sync_wait[row],
            )
            if observation_due(step, self.image_hz, 1 / self.dt):
                # Keep image/state history flowing during SYNC execution;
                # infer=False caches input without requesting another chunk.
                self.submit(row, step, state, infer=submit, pending=pending)
            if submit:
                self.last_submitted[row] = self.generation
        self.publish_observations(pending)

    def record(self, step, active, source):
        self.write(
            dict(
                event="control",
                step=step,
                source=source,
                active=active.detach().cpu().tolist(),
                sequence=[-1 if chunk is None else chunk["sequence"] for chunk in self.chunks]
                if source == "model"
                else None,
                action_index=[max(0, i - 1) for i in self.index] if source == "model" else None,
                waiting=list(self.waiting) if source == "model" else None,
                **self.control_metadata(),
            )
        )

    def control_metadata(self):
        return {}

    def close(self):
        if self.closed:
            return
        self.closed = True
        for client in self.clients:
            if client is not None:
                client.close()
        self.log.close()
        if self.dataset_root is not None:
            import shutil
            from pathlib import Path

            for seed in self.seeds:
                metadata = Path(self.dataset_root) / f"episode-seed{seed}" / "meta"
                metadata.mkdir(parents=True, exist_ok=True)
                if not hasattr(self,'actions') and len(self.seeds)==1:
                    shutil.copyfile(self.log.name,metadata/'dagger_control.jsonl')
                    continue
                from .dagger_batch_io import environment_records
                records=[json.loads(line) for line in Path(self.log.name).read_text().splitlines()]
                local=environment_records(records,self.seeds.index(seed))
                (metadata/'dagger_control.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in local))
