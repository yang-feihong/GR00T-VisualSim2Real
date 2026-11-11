"""Isolated controlled measurement adaptations; all planning/physics use current pick code.

This entry contains no copy of the pick controller or IK solver. Changes to the
production FSM, grasp feedback, preset transfer, policy or simulator are inherited
on every execution. Only the clean-test setup, measurement and endpoint differ.
"""
import math
import sys
from pathlib import Path
from dataclasses import replace
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'gr00t/rl/third_party/visual_wholebody_lowlevel'))
from gr00t.rl.pick.object_benchmark.protocol import HOLD_SECONDS, TAIL_SECONDS, frames_for_seconds

def install_protocol():
    import torch
    import gr00t.rl.pick.gaze as gaze

    def fixed_offsets(seeds, device, config=None):
        return torch.zeros(len(seeds), 4, device=device)
    gaze.sample_approach_offsets_batch = fixed_offsets
    from gr00t.rl.task_runtime import place_environment_origins

    def compact_origins(self):
        n = len(self.pick_episode)
        width = math.ceil(math.sqrt(n))
        row = torch.arange(n, device=self.device)
        origins = torch.zeros(n, 3, device=self.device)
        origins[:, 0] = (row % width - (width - 1) / 2) * 8.0
        origins[:, 1] = (row // width - (math.ceil(n / width) - 1) / 2) * 8.0
        place_environment_origins(self.scene, origins)
    from gr00t.rl.pick import scene_adapter
    original_environment = scene_adapter.create_pick_environment

    def controlled_environment(*args, **kwargs):
        from gr00t.rl.pick.environment import PickEnvironment
        PickEnvironment._configure_canonical_doorman_env_origins = compact_origins
        return original_environment(*args, **kwargs)
    scene_adapter.create_pick_environment = controlled_environment
    import gr00t.rl.pick.grasp_rules as rules
    original_mode_rules = rules.mode_rules

    def free_space_modes(object_height, top_height):
        top = top_height <= 0.72
        side = ~top
        return {'top_allowed': top, 'side_allowed': side, 'mode_available': torch.ones_like(top), 'preferred_mode': torch.where(top, 0, 1)}
    rules.mode_rules = free_space_modes
    import gr00t.rl.pick.task_initialization as init
    original_admit = init.admit_pick_batch

    def fixed_admission(*args, **kwargs):
        kwargs['attempts'] = 1
        return original_admit(*args, **kwargs)
    init.admit_pick_batch = fixed_admission
    import gr00t.rl.pick.stages as stages
    original_terminal = stages.configure_debug_terminal

    def endpoint(fsm, requested, *, debug):
        assert original_terminal(fsm, requested, debug=debug) == 'SUCCESS'
        spec = fsm.stage_specs[fsm.Stage.TRANSFER_PRESET]
        fsm.stage_specs[fsm.Stage.TRANSFER_PRESET] = replace(spec, successors=(fsm.Stage.SUCCESS, *spec.successors[1:]))
        print('CONTROLLED_STOP_AFTER_TRANSFER_AND_HOLD; NOT_FULL_WORKFLOW', flush=True)
        return 'TRANSFER_PRESET'
    stages.configure_debug_terminal = endpoint
    from gr00t.rl.pick.transfer import TransferRuntime
    from gr00t.rl.pick.task_config import MIDDLE_PRESET
    original_preset = TransferRuntime.preset

    def common_preset(self, rows, stage):
        if stage != self.fsm.Stage.TRANSFER_PRESET:
            return original_preset(self, rows, stage)
        goal = self.external.new_tensor(MIDDLE_PRESET).expand(len(rows), -1).clone()
        angles = goal.new_tensor([c.episode['controlled_stability']['carry_roll_deg'] for c in self.fsm.controllers])
        goal[:, 5] += angles[rows] * math.pi / 180
        return goal
    TransferRuntime.preset = common_preset
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    original_acceptance = TensorPickFSM.record_acceptance

    def held_acceptance(self, stage, rows, conditions, *, required_streak=1):
        if 'carried_object_relative_error_m' in conditions:
            conditions = dict(conditions)
            predicate = conditions.pop('carried_object_relative_error_m')[0]
            conditions['target_retention_guard'] = (predicate, predicate.float(), '==', 1)
        if int(stage) in (int(self.Stage.LIFT_OBJECT), int(self.Stage.VERIFY_RETENTION), int(self.Stage.TRANSFER_PRESET)):
            conditions = dict(conditions)
            state = self._lab_current_state
            inverse = state['object_state'][rows, 3:7].clone()
            inverse[:, 1:] *= -1
            from gr00t.rl.auto_open.planning_geometry import _quat_rotate
            normal = _quat_rotate(inverse, self.target.new_tensor([0, 0, 1]))
            bottom = state['object_state'][rows, 2] + (self.closing_hulls[rows] * normal[:, None]).sum(-1).masked_fill(~self.closing_hull_mask[rows], torch.inf).amin(-1)
            clearance = bottom - self.support_z[rows]
            conditions.pop('object_lift_m', None)
            conditions.pop('object_height_above_ground_m', None)
            conditions.pop('object_pose_stable', None)
            conditions.pop('object_speed_m_s', None)
            conditions['object_free_above_support_m'] = (clearance >= 0.01, clearance, '>=', 0.01)
            if int(stage) in (int(self.Stage.VERIFY_RETENTION), int(self.Stage.TRANSFER_PRESET)):
                pair = self._lab_contact_supported[rows]
                conditions['bilateral_contact'] = (pair, pair.float(), '==', 1)
        if int(stage) in (int(self.Stage.VERIFY_RETENTION), int(self.Stage.TRANSFER_PRESET)):
            if not hasattr(self, '_lab_hold_counts'):
                self._lab_hold_counts = torch.zeros(self.num_envs, max((int(s) for s in self.Stage)) + 1, device=self.device, dtype=torch.long)
            passed = torch.ones(len(rows), device=self.device, dtype=torch.bool)
            for value in conditions.values():
                passed &= value[0]
            self._lab_hold_counts[rows, int(stage)] = torch.where(passed, self._lab_hold_counts[rows, int(stage)] + 1, 0)
            frames = self._lab_hold_counts[rows, int(stage)]
            minimum = frames_for_seconds(HOLD_SECONDS, float(self.env.dt))
            conditions = {**conditions, 'controlled_two_second_hold': (frames >= minimum, frames, '>=', minimum)}
        return original_acceptance(self, stage, rows, conditions, required_streak=required_streak)
    TensorPickFSM.record_acceptance = held_acceptance
    original_transition = TensorPickFSM.transition

    def no_drop_retry(self, rows, stage):
        if int(stage) == int(self.Stage.RECOVER_DROPPED_OBJECT):
            self.workflow_retries[rows] -= 1
            return
        return original_transition(self, rows, stage)
    TensorPickFSM.transition = no_drop_retry
    original_step = TensorPickFSM.advance

    def filter_terminal_events(self, *args, **kwargs):
        state = args[0]
        held = self.mask(self.Stage.LIFT_OBJECT) | self.mask(self.Stage.VERIFY_RETENTION) | self.mask(self.Stage.TRANSFER_PRESET)
        inverse = state['ee_orn'].clone()
        inverse[:, 1:] *= -1
        from gr00t.rl.auto_open.planning_geometry import _quat_rotate
        relative = _quat_rotate(inverse, state['object_state'][:, :3] - state['ee_pos'])
        old = self.grasp_object_relative.clone()
        drift = (relative - old).norm(dim=-1)
        window = self.contact_window
        forces = state['object_finger_forces']
        points = state['object_finger_contact_points']
        magnitudes = forces.norm(dim=-1)
        present = (magnitudes >= window.min_force_n if window.inclusive else magnitudes > window.min_force_n) & torch.isfinite(points).all(-1)
        clock = window.clock + 1
        seen = torch.where(present, clock, window.last_seen)
        recent = clock - seen <= window.memory_frames
        if not hasattr(self, '_lab_extent'):
            self._lab_extent = self.target.new_tensor([c.episode['asset']['size_m'] for c in self.controllers]).norm(dim=-1) / 2 + 0.14
            self.env.lab_contact_supported_slip_frames = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self.env.lab_max_capture_offset_m = torch.zeros(self.num_envs, device=self.device)
        supported = recent.all(-1) & ((state['object_state'][:, :3] - state['ee_pos']).norm(dim=-1) <= self._lab_extent)
        self._lab_contact_supported = supported
        self._lab_current_state = state
        self.env.lab_contact_supported_slip_frames += (held & supported & (drift >= 0.015)).long()
        self.env.lab_max_capture_offset_m = torch.maximum(self.env.lab_max_capture_offset_m, torch.where(held, drift, 0.0))
        rows = torch.where(held & supported)[0]
        self.grasp_object_relative[rows] = relative[rows]
        events = original_step(self, *args, **kwargs)
        self.grasp_object_relative[torch.where(held)[0]] = old[torch.where(held)[0]]
        return {key: rows if key in ('success', 'timeout') else rows[self.active_mask()[rows]] for key, rows in events.items()}
    TensorPickFSM.advance = filter_terminal_events
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    import gr00t.rl.pick.tensor_planning as planning
    original_rule_grasp = planning.plan_rule_grasp

    def compact_staging(*args, **kwargs):
        kwargs['pregrasp_standoff_m'] = 0.04
        return original_rule_grasp(*args, **kwargs)
    planning.plan_rule_grasp = compact_staging

    def start_at_pregrasp(self, fsm, state):
        rows = fsm.rows[fsm.active_mask()]
        fsm.stage[rows] = int(fsm.Stage.MOVE_TO_GRASP)
        fsm.stage_entry_from[rows] = int(fsm.Stage.MOVE_TO_GRASP)
        fsm.stage_visit[rows, int(fsm.Stage.APPROACH_OBJECT)] = 0
        fsm.stage_visit[rows, int(fsm.Stage.MOVE_TO_GRASP)] = 1
        fsm.hold_xy[rows] = state['root_states'][rows, :2]
        fsm.hold_yaw[rows] = 0.0
        self.plan_move_to_grasp(fsm, state, rows)
    TensorPickPlanningCoordinator.install_initial_external_stations = start_at_pregrasp
    TensorPickPlanningCoordinator.install_initial_external_gaze = lambda self, fsm: None
    from gr00t.rl.task_runtime import BatchedTaskLoop

    def observe_terminal_ticks(self, stage):
        tail = 0
        tail_frames = frames_for_seconds(TAIL_SECONDS, float(self.env.dt))
        for step in range(self.max_steps + tail_frames):
            active = (stage != self.success_stage) & (stage != self.failure_stage)
            if bool(active.any()):
                if step >= self.max_steps:
                    return
                self.step_counts[active] = step + 1
            else:
                if tail >= tail_frames:
                    return
                tail += 1
            self._tick_open = True
            yield (step, active)
            if self._tick_open:
                raise RuntimeError('Missing one shared physics submission')
    BatchedTaskLoop.ticks = observe_terminal_ticks
    from gr00t.rl.pick.collection import PickEpisodeCollector
    original_finish = PickEpisodeCollector.finish

    def finish_with_terminal_observation(self, *, env_id=None, frame_count=None):
        record = original_finish(self, env_id=env_id, frame_count=frame_count)
        row = 0 if env_id is None else env_id
        count = len(record['stages'])
        packed = self.prepare_finish()
        end = min(count + frames_for_seconds(TAIL_SECONDS, float(self.env.dt)), len(self.states))
        keys = ['root_states', 'object_state', 'ee_pos', 'ee_orn', 'dof_pos', 'object_finger_forces', 'object_finger_contact_points']
        record['terminal_observation'] = {'start_frame': count, 'frames': end - count, 'dt_s': float(self.env.dt), 'post': {key: packed['post'][key][count:end, row].clone(memory_format=torch.contiguous_format) for key in keys}}
        record['controlled_retention_protocol'] = 'free_bilateral_hold_v4'
        if hasattr(self.env, 'lab_contact_supported_slip_frames'):
            record['retention_diagnostics'] = {'contact_supported_slip_frames': int(self.env.lab_contact_supported_slip_frames[row].cpu()), 'max_capture_offset_m': float(self.env.lab_max_capture_offset_m[row].cpu())}
        return record
    PickEpisodeCollector.finish = finish_with_terminal_observation
    print('CONTROLLED_FREE_BILATERAL_HOLD_V4; TERMINAL_OBSERVATION_1S', flush=True)
    print('CONTROLLED_FIXED_NATIVE_GEOMETRY; COMMON_CARRY; TWO_SECOND_HOLDS; NO_DROP_RETRY', flush=True)

def main():
    install_protocol()
    from gr00t.rl.scripts.doorman_auto_open import main as run_pick
    run_pick()
if __name__ == '__main__':
    main()
