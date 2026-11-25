"""Stage specifications and tensor lifecycle shared by all task graphs."""

from dataclasses import dataclass
from enum import IntEnum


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
        self.failure_from_stage[rows] = self.stage[rows].to(self.failure_from_stage.dtype)
        self.failure_code[rows] = int(code)
        self.stage[rows] = int(self.Stage.FAILURE)


class StagePlanningEvents:
    """Dispatch the existing FSM event dictionary to stage-entry GPU planners."""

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
        from gr00t.rl.data_collection.planning import PlanningJournal
        from gr00t.rl.data_collection.progress import reporting_planning_work, timing_planning_work
        if not len(rows):
            return
        if not hasattr(self, "planning_journal"):
            self.planning_journal = PlanningJournal()
        logs = [(name, len(getattr(self, name, ())))
                for name in ("carry_diagnostics", "path_diagnostics")]
        inputs = {key: value[rows] for key, value in state.items()
                  if value is not None and key in ("root_states", "dof_pos", "ee_pos", "ee_orn",
                             "object_state", "distractor_states", "door_joint_position",
                             "door_body_state_w", "door_root_pose_w",
                             "ee_goal_cart_world", "ee_goal_orn_quat_world", "arm_joint_control_mask",
                             "gripper_command", "gripper_position")}
        # Exact query poses and limiter origins are decision inputs too. Joint
        # angles alone cannot reconstruct measured door-body drift or the
        # stateful two-limiter handoff after the episode has ended.
        env = getattr(fsm, "env", None)
        actuator = {}
        for name in ("arm_joint_safety_targets", "teleop_arm_joint_limited_targets",
                     "teleop_arm_joint_control_mask", "_arm_pos_targets_for_step"):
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
        with reporting_planning_work(getattr(self, 'planning_work_progress', None)), timing_planning_work(
            method, len(rows), int(getattr(fsm, 'recording_frame', 0)),
        ), self.planning_journal.decision(
            rows=rows, stage=fsm.stage[rows], stage_names={int(s): s.name for s in fsm.Stage},
            frame_index=getattr(fsm, "recording_frame", 0), label=label or method, inputs=inputs,
            sim_time_s=state.get("sim_time"),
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
        return result

    def finish_recording(self):
        """Materialize the append-only trace once, independently of summary policy."""
        if hasattr(self, "planning_journal"):
            for controller, records in zip(self.controllers,
                    self.planning_journal.episodes(len(self.controllers)), strict=True):
                controller.planning_records = records
