"""Stage specifications and tensor lifecycle shared by all task graphs."""

from dataclasses import dataclass
from enum import IntEnum
from contextlib import contextmanager


def failure_stage_name(stage_enum, stage, code, *, initialization_codes=()):
    """Startup admission is distinct from planning a task stage during startup."""
    return "INITIALIZATION" if int(code) in initialization_codes else stage_enum(int(stage)).name


@contextmanager
def planning_failure_scope(fsm, target_stages):
    """Attribute a rejected plan to its consumer, without changing the FSM."""
    previous = getattr(fsm, "_planning_failure_stages", None)
    fsm._planning_failure_stages = target_stages
    try:
        yield
    finally:
        fsm._planning_failure_stages = previous


def planning_inputs(state, rows, env=None):
    """Snapshot replay inputs consistently for stage plans and expert reentry."""
    inputs = {key: value[rows] for key, value in state.items()
              if value is not None and key in ("root_states", "dof_pos", "ee_pos", "ee_orn",
                         "object_state", "distractor_states", "door_joint_position",
                         "door_body_state_w", "door_root_pose_w",
                         "ee_goal_cart_world", "ee_goal_orn_quat_world", "arm_joint_control_mask",
                         "ee_reference_cart_world", "ee_reference_orn_quat_world", "ee_reference_valid",
                         "ee_reference_cart_hi", "ee_reference_orn_quat_hi", "ee_reference_height_invariant",
                         "gripper_command", "gripper_position")}
    # Exact query poses and limiter origins are decision inputs too. Joint
    # angles alone cannot reconstruct measured door-body drift or the
    # stateful two-limiter handoff after the episode has ended.
    actuator = {}
    for name in ("arm_joint_safety_targets", "teleop_arm_joint_limited_targets",
                 "teleop_arm_joint_control_mask", "_arm_pos_targets_for_step",
                 "teleop_ee_height_invariant_mask", "ee_goal_center_offset"):
        value = getattr(env, name, None)
        if value is not None:
            actuator[name] = value[rows]
    for name in ("arm_joint_ids", "dof_pos_limits", "teleop_arm_joint_speed_limits"):
        value = getattr(env, name, None)
        if value is not None:
            # Explicit batch dimension: a six-element shared array must
            # remain an array when this decision happens to own six rows.
            actuator[name] = value[None].expand(len(rows), *value.shape)
    for name in ("arm_joint_target_speed_limit", "dt"):
        value = getattr(env, name, None)
        if value is not None:
            actuator[name] = value
    if actuator:
        inputs["arm_actuator"] = actuator
    return inputs


@dataclass(frozen=True)
class StageSpec:
    control: str
    acceptance: str
    budget_steps: int | None
    successors: tuple[IntEnum, ...]


def validate_stage_graph(stage_enum, specs, interfaces):
    stages = set(stage_enum)
    if set(specs) != stages or set(interfaces) != stages:
        raise ValueError("Every stage requires a specification and standard execution interface")
    for stage, spec in specs.items():
        if not spec.control or not spec.acceptance:
            raise ValueError(f"Missing stage definition: {stage.name}")
        if spec.budget_steps is not None and spec.budget_steps <= 0:
            raise ValueError(f"Invalid stage budget: {stage.name}")
        if not set(spec.successors) <= stages:
            raise ValueError(f"Unknown successor: {stage.name}")


class TensorStageLifecycle:
    """Existing door FSM row transitions, including per-visit diagnostic reset."""

    def mask(self, stage):
        return self.stage == int(stage)

    def transition(self, rows, stage):
        self.stage[rows] = int(stage)
        self.stage_steps[rows] = 0
        if hasattr(self, "stage_visit"):
            self.stage_visit[rows, int(stage)] += 1
        for (stage_id, _), entry in getattr(self, "_acceptance", {}).items():
            if stage_id != int(stage):
                continue
            for name in (
                "current",
                "true_frames",
                "streak",
                "max_streak",
                "sole_blocker_frames",
                "failed_streak",
                "max_failed_streak",
            ):
                entry[name][rows] = 0
            entry["value"][rows] = float("nan")
            for name in ("min_value", "min_failed_value"):
                entry[name][rows] = float("inf")
            for name in ("max_value", "max_failed_value"):
                entry[name][rows] = -float("inf")
            for name in (
                "min_value_step",
                "max_value_step",
                "min_failed_value_step",
                "max_failed_value_step",
                "max_failed_streak_end_step",
            ):
                entry[name][rows] = -1

    def fail(self, rows, code):
        if not len(rows):
            return
        if not hasattr(self, "failure_detected_stage"):
            self.failure_detected_stage = self.stage.new_zeros(self.stage.shape)
            self.failure_is_planning = self.stage.new_zeros(self.stage.shape).bool()
        self.failure_detected_stage[rows] = self.stage[rows]
        targets = getattr(self, "_planning_failure_stages", None)
        self.failure_is_planning[rows] = targets is not None
        origin = self.stage[rows] if targets is None else targets[rows]
        self.failure_from_stage[rows] = origin.to(self.failure_from_stage.dtype)
        self.failure_code[rows] = int(code)
        self.stage[rows] = int(self.Stage.FAILURE)


class StagePlanningEvents:
    """Dispatch the existing FSM event dictionary to stage-entry GPU planners."""

    planning_target_stages = {}

    def planning_failure_stages(self, fsm, method, label=None):
        targets = fsm.stage.clone()
        stage = self.planning_target_stages.get(method)
        if stage is not None:
            targets[:] = int(getattr(fsm.Stage, stage))
        return targets

    def plan_events(self, fsm, state, events):
        unknown = set(events) - set(self.planning_events) - {"success", "timeout"}
        if unknown:
            raise ValueError(f"Unregistered stage planning events: {sorted(unknown)}")
        for label, method in self.planning_events.items():
            rows = events.get(label)
            if rows is not None and len(rows) and method is not None:
                self.execute_plan(method, fsm, state, rows, label=label)

    def execute_plan(self, method, fsm, state, rows, *, label=None):
        """The common recording boundary for every stage-entry planning request."""
        from gr00t.rl.resource_trace import get_trace, resource_phase, report_boundary
        from gr00t.rl.data_collection.planning import PlanningJournal
        from gr00t.rl.data_collection.progress import reporting_planning_work, timing_planning_work
        if not len(rows):
            return
        if not hasattr(self, "planning_journal"):
            self.planning_journal = PlanningJournal()
        logs = [(name, len(getattr(self, name, ())))
                for name in ("carry_diagnostics", "path_diagnostics")]
        inputs = planning_inputs(state, rows, getattr(fsm, "env", None))
        targets = self.planning_failure_stages(fsm, method, label)
        trace = get_trace()
        metadata = {}
        if trace is not None:
            ids = rows.detach().cpu().tolist()
            seeds = trace.context.get('seeds', [])
            metadata = dict(rows=ids, seeds=[seeds[i] for i in ids] if len(seeds) == len(fsm.stage) else [],
                request_stages=[fsm.Stage(s).name for s in fsm.stage[rows].detach().cpu().tolist()],
                target_stages=[fsm.Stage(s).name for s in targets[rows].detach().cpu().tolist()],
                frame_index=int(getattr(fsm, 'recording_frame', 0)))
        with resource_phase('planning.'+method, **metadata), planning_failure_scope(fsm, targets), reporting_planning_work(getattr(self, 'planning_work_progress', None)), timing_planning_work(
            method, len(rows), int(getattr(fsm, 'recording_frame', 0)),
        ), self.planning_journal.decision(
            rows=rows, stage=fsm.stage[rows], stage_names={int(s): s.name for s in fsm.Stage},
            frame_index=getattr(fsm, "recording_frame", 0), label=label or method, inputs=inputs,
            sim_time_s=state.get("sim_time"),
            target_stage=targets[rows],
        ):
            result = getattr(self, method)(fsm, state, rows)
            for name, start in logs:
                for item in getattr(self, name, ())[start:]:
                    if name == "carry_diagnostics":
                        owners, diagnostic_label, accepted, values = item
                        values = {**values, "accepted": accepted}
                    else:
                        diagnostic_label, owners, values = item
                    self.planning_journal.diagnostics(owners, diagnostic_label, values)
        if trace is not None:
            report_boundary('planning_retained_tensors', method=method, **metadata,
                planning_journal_cuda_storage_bytes=sum(e.get('_retained_cuda_bytes', 0) for e in self.planning_journal.entries),
                planning_journal_entries=len(self.planning_journal.entries))
        return result

    def finish_recording(self, rows=None):
        """Materialize the append-only trace once, independently of summary policy."""
        if hasattr(self, "planning_journal"):
            if rows is None:
                for controller, records in zip(self.controllers,
                        self.planning_journal.episodes(len(self.controllers)), strict=True):
                    controller.planning_records = records
            else:
                for row in rows:
                    self.controllers[row].planning_records = self.planning_journal.episode(row)
