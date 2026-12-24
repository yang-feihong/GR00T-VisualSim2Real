"""Task-independent GPU batch lifetime, command publication, and policy stepping.

Task adapters own scene geometry, reference generation, and completion criteria.
They do not own simulator stepping or per-seed process scheduling.
"""

import time
from dataclasses import dataclass

import torch
from gr00t.rl.data_collection.cancellation import get_stop_request


def reset_task_rows(runner, rows, *, preserve_robot=None):
    """Reset selected simulation rows without advancing other rows' policy history."""
    env = runner.env
    device = torch.device(env.device)
    if (
        rows.ndim != 1
        or rows.dtype != torch.long
        or rows.device.type != device.type
        or (device.index is not None and rows.device.index != device.index)
    ):
        raise ValueError("Task reset rows must be a device-side index vector")
    if not len(rows):
        return
    if preserve_robot is not None:
        if (
            preserve_robot.shape != (env.num_envs,)
            or preserve_robot.dtype != torch.bool
            or preserve_robot.device != rows.device
        ):
            raise ValueError("Robot preservation requires one boolean per environment")
        payload_rows = rows[preserve_robot[rows]]
        full_rows = rows[~preserve_robot[rows]]
        if len(payload_rows):
            env.reset_payload_rows(payload_rows)
        if len(full_rows):
            reset_task_rows(runner, full_rows)
        elif len(payload_rows):
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.synchronize_rgb_cameras_after_reset()
        return
    if len(rows) == env.num_envs:
        observations, _ = env.reset()
        runner.obs = observations["policy"] if isinstance(observations, dict) else observations
        return
    mask = torch.ones(env.num_envs, device=rows.device, dtype=torch.bool)
    mask[rows] = False
    keep = torch.where(mask)[0]
    previous = runner.obs[keep].clone()
    history = env.obs_history_buf[keep].clone()
    env._reset_idx(rows)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.synchronize_rgb_cameras_after_reset()
    observations = env.get_observations()
    env.obs_history_buf[keep] = history
    observations[keep] = previous
    runner.obs = observations


def place_environment_origins(scene, origins):
    """Author the same seed-scoped placement before any task assets are spawned."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    stage = sim_utils.get_current_stage()
    rows = origins.detach().cpu().tolist()
    for path, origin in zip(scene.env_prim_paths, rows, strict=True):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"Missing environment prim {path}")
        xform = UsdGeom.Xformable(prim)
        translations = [
            op
            for op in xform.GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
        ]
        op = (
            translations[0]
            if translations
            else xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        )
        op.Set(Gf.Vec3d(*origin))
    scene.cloner._positions = rows
    scene._default_env_origins = origins.clone()


@dataclass(frozen=True)
class BatchIdentity:
    seeds: tuple[int, ...]

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("A batch requires nonempty, distinct episode seeds")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("Episode seeds must be nonnegative")

    @staticmethod
    def partition(seeds, gpu_ids):
        """Assign balanced contiguous slices to persistent GPU ranks."""
        seeds, gpu_ids = tuple(seeds), tuple(gpu_ids)
        BatchIdentity(seeds)
        if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or min(gpu_ids) < 0:
            raise ValueError("GPU ids must be distinct and nonnegative")
        ranks = min(len(seeds), len(gpu_ids))
        width, extra = divmod(len(seeds), ranks)
        assignments = []
        start = 0
        for rank in range(ranks):
            stop = start + width + (rank < extra)
            assignments.append((gpu_ids[rank], seeds[start:stop]))
            start = stop
        return tuple(assignments)


class BatchedTaskLoop:
    """One policy/physics submission for all environments on a rank, per tick.

    Only the active mask is shared: stages, failures and path cursors remain
    independent per environment. Serialization may iterate rows; control does not.
    """

    def __init__(self, runner, seeds, *, max_steps, success_stage, failure_stage):
        self.runner = runner
        self.env = runner.env
        self.identity = BatchIdentity(tuple(int(seed) for seed in seeds))
        if self.env.num_envs != len(self.identity.seeds):
            raise ValueError("Batch seed count must match the simulator environment count")
        if max_steps < 1 or int(success_stage) == int(failure_stage):
            raise ValueError("Invalid batch budget or terminal stages")
        self.max_steps = int(max_steps)
        self.success_stage, self.failure_stage = int(success_stage), int(failure_stage)
        self.step_counts = torch.zeros(self.env.num_envs, device=self.env.device, dtype=torch.int32)
        self.first_actions = torch.full(
            (self.env.num_envs, self.env.num_actions), torch.nan, device=self.env.device
        )
        self.policy_physics_s = 0.0
        self.publish_s = 0.0
        self._cartesian_pending = None
        self.physics_steps = 0
        self._tick_open = False
        self.cleanup_errors = []

    def raise_cleanup_errors(self):
        if self.cleanup_errors:
            raise RuntimeError('Collection resource cleanup failed: ' + '; '.join(
                str(error) for error in self.cleanup_errors)) from self.cleanup_errors[0]

    def ticks(self, stage):
        if stage.shape != (self.env.num_envs,) or stage.device != self.step_counts.device:
            raise ValueError("Stage must be a GPU batch vector on the environment device")
        for step in range(self.max_steps):
            if get_stop_request().requested:
                return
            active = (stage != self.success_stage) & (stage != self.failure_stage)
            if not bool(active.any()):
                return
            self.step_counts[active] = step + 1
            self._tick_open = True
            yield step, active
            if self._tick_open:
                raise RuntimeError("A task tick finished without its batch policy/physics step")

    def publish(self, buffers):
        started = time.perf_counter()
        buffers.flush(self.env)
        self.env._clip_teleop_targets()
        self.env._update_effective_teleop_inputs(force=True)
        execution = getattr(buffers, 'cartesian_execution', None)
        buffers.cartesian_execution = None
        self._cartesian_pending = None
        if execution is not None:
            rows = execution.rows[execution.available & (execution.publish_count > 0)
                                  & ~self.env.teleop_arm_joint_control_mask]
            if len(rows):
                execution.accept_dispatched_local(rows, self.env.curr_ee_goal_cart[rows], float(self.env.dt))
                self._cartesian_pending = execution, rows
        elapsed = time.perf_counter() - started
        self.publish_s += elapsed
        return elapsed

    def step(self):
        if not self._tick_open:
            raise RuntimeError("Physics must be stepped exactly once per batch tick")
        manager = getattr(self.runner, 'rgb_camera_manager', None)
        if manager is not None and hasattr(manager, 'end_shared_capture'):
            manager.end_shared_capture()
        started = time.perf_counter()
        result = self.runner.step_once()
        self.policy_physics_s += time.perf_counter() - started
        if self._cartesian_pending is not None:
            execution, rows = self._cartesian_pending
            self._cartesian_pending = None
            execution.record_dispatched_world(rows, result['state']['ee_goal_cart_world'][rows])
            observe_response = getattr(execution, 'observe_dispatched_response', None)
            if observe_response is not None:
                observe_response(rows, result['state'], float(self.env.dt))
            execution.annotate_reference(result['state'], rows)
        elif 'ee_goal_cart_world' in result.get('state', {}):
            # Model/joint-only ticks cannot expose a stale expert reference.
            goal = result['state']['ee_goal_cart_world']
            result['state']['ee_reference_valid'] = torch.zeros(
                len(goal), device=goal.device, dtype=torch.bool)
        if self.physics_steps == 0:
            self.first_actions.copy_(result["low_level_action"])
        self.physics_steps += 1
        self._tick_open = False
        return result

    def run_stages(
        self,
        fsm,
        planner,
        state,
        buffers,
        *,
        timing,
        prepare=None,
        geometry=None,
        capture_before=None,
        capture_after=None,
        report=None,
        dagger_args=None,
        dagger=None,
        defer_cleanup_errors=False,
    ):
        """Execute the existing command/advance/event API for every task graph.

        Optional DAgger control owns the model prefix and freezes the expert
        lifecycle until takeover. Capture and physics remain shared in both modes.
        """
        if dagger is None and dagger_args is not None:
            from gr00t.rl.data_collection.dagger import create_dagger

            dagger = create_dagger(dagger_args, self.runner, self.identity.seeds)
        try:
            from gr00t.rl.resource_trace import get_trace
            trace = get_trace()
            last_resource_context = float("-inf")
            for step, active in self.ticks(fsm.stage):
                if trace is not None and time.monotonic()-last_resource_context >= 1.:
                    last_resource_context = time.monotonic()
                    stages = fsm.stage.detach().cpu().tolist()
                    with trace.lock:
                        trace.context.update(frame_index=step,
                            stages=[fsm.Stage(s).name for s in stages], seeds=list(self.identity.seeds))
                    trace.emit('control_boundary')
                model_control = dagger is not None and dagger.use_model(
                    step, state, fsm, planner, buffers
                )
                remaining = (fsm.stage != self.success_stage) & (fsm.stage != self.failure_stage)
                self.step_counts[active & ~remaining] = self.physics_steps
                active = active & remaining
                if not bool(active.any()):
                    break
                if isinstance(model_control, torch.Tensor):
                    model_mask=model_control & active
                    held=dagger.handoff_hold & active
                    expert_mask=active & ~model_mask & ~held
                    with fsm.control_rows(expert_mask):
                        if prepare is not None:
                            prepare(state,expert_mask)
                        context={} if geometry is None else geometry(state)
                    stage_before=fsm.stage.clone()
                    started=time.perf_counter()
                    fsm.prepare_cartesian_feedback(state)
                    from gr00t.rl.data_collection.dagger_actions import bypass_model_feedback
                    bypass_model_feedback(fsm, torch.where(model_mask | held)[0])
                    with fsm.control_rows(expert_mask):
                        fsm.command(state,buffers,manage_cartesian=False,**context)
                    dagger.command(step,state,fsm,buffers,manage_cartesian=False)
                    fsm.complete_cartesian_feedback(buffers)
                    dagger.command_expert(step,state,fsm,buffers)
                    buffers.base[~active]=0.
                    timing['command_s']+=time.perf_counter()-started
                    timing['teleop_prepare_s']+=self.publish(buffers)
                    dagger.after_publish(step)
                    if capture_before is not None:
                        capture_before(step,active,state)
                    started=time.perf_counter()
                    result=self.step()
                    timing['policy_physics_s']+=time.perf_counter()-started
                    if capture_after is not None:
                        capture_after(step,active,result)
                    state=result['state']
                    dagger.record(step,active)
                    dagger.after_step(step+1,state)
                    started=time.perf_counter()
                    with fsm.control_rows(expert_mask):
                        context={} if geometry is None else geometry(state)
                        events=fsm.advance(state,**context)
                    timing['advance_s']+=time.perf_counter()-started
                    if report is not None:
                        report(step,stage_before,events)
                    started=time.perf_counter()
                    fsm.recording_frame=self.physics_steps
                    if not get_stop_request().requested:
                        planner.plan_events(fsm,state,events)
                    timing['planning_s']+=time.perf_counter()-started
                    yield step,state,events
                    continue
                if not model_control and prepare is not None:
                    prepare(state, active)
                context = {} if model_control or geometry is None else geometry(state)
                stage_before = fsm.stage.clone()
                started = time.perf_counter()
                expert_handoff = False
                if model_control:
                    dagger.command(step, state, fsm, buffers)
                else:
                    expert_handoff = dagger is not None and dagger.command_expert(step, state, fsm, buffers)
                    if not expert_handoff:
                        fsm.command(state, buffers, **context)
                timing["command_s"] += time.perf_counter() - started
                timing["teleop_prepare_s"] += self.publish(buffers)
                if model_control:
                    dagger.after_publish(step)
                if capture_before is not None:
                    capture_before(step, active, state)
                started = time.perf_counter()
                result = self.step()
                timing["policy_physics_s"] += time.perf_counter() - started
                if capture_after is not None:
                    capture_after(step, active, result)
                state = result["state"]
                if dagger is not None:
                    dagger.record(step, active, "model" if model_control else "expert")
                if model_control:
                    dagger.after_step(step + 1, state)
                    events = {}
                elif expert_handoff:
                    if hasattr(fsm, 'update_control_joint_velocity'):
                        fsm.update_control_joint_velocity(state)
                    events = {}
                else:
                    context = {} if geometry is None else geometry(state)
                    started = time.perf_counter()
                    events = fsm.advance(state, **context)
                    timing["advance_s"] += time.perf_counter() - started
                if report is not None:
                    report(step, stage_before, events)
                if not model_control and not get_stop_request().requested:
                    started = time.perf_counter()
                    fsm.recording_frame = self.physics_steps
                    planner.plan_events(fsm, state, events)
                    timing["planning_s"] += time.perf_counter() - started
                yield step, state, events
        finally:
            manager = getattr(self.runner, 'rgb_camera_manager', None)
            closers = []
            if manager is not None and hasattr(manager, 'end_shared_capture'):
                closers.append(manager.end_shared_capture)
            if dagger is not None:
                closers.append(dagger.close)
            for close in closers:
                try:
                    close()
                except Exception as error:
                    self.cleanup_errors.append(error)
            if not defer_cleanup_errors:
                self.raise_cleanup_errors()
