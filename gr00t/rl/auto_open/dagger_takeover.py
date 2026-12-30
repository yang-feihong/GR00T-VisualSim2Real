"""Push-door expert re-entry through the existing formal stage planners."""

import torch

from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution
from gr00t.rl.robot_control.motion_math import _quat_rotate, _yaw_from_wxyz, _yaw_quat


class PushTakeover:
    def __init__(self, seeds, keep_progress, adjust_progress, log):
        self.seed_tensor = torch.tensor([int(seed)&0x7FFFFFFFFFFFFFFF for seed in seeds],dtype=torch.int64)
        self.keep_progress, self.adjust_progress = keep_progress, adjust_progress
        self.log = log
        self.cleanup = None
        self.reapproach = None
        self.distribution = None
        self.last_objective = None

    def objective(self, fsm, state, rows=None):
        rows = torch.arange(fsm.num_envs, device=fsm.device) if rows is None else rows
        b = fsm._doorway_open(state, rows)
        through = fsm._dog_tail_clearance(state, rows) >= 0
        from gr00t.rl.auto_open.gap_clearance_scene import minimum_handle_gap_open
        # Push re-entry only needs an unlocked door. Opening targets and the
        # held-grasp completion margin remain owned by the formal FSM.
        a = (minimum_handle_gap_open(fsm, state, rows) if fsm.pull_door
             else fsm.handle_unlocked(state, rows))
        # Phase 3 means crossing is complete, not terminal acceptance: the
        # expert still has to confirm middle preset and physical stability.
        return torch.where(through, 3, torch.where(b, 2, a.long()))

    def _initialize(self, fsm):
        if self.cleanup is None:
            self.cleanup = torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.bool)
            self.reapproach = torch.zeros_like(self.cleanup)
            fsm.dagger_reapproach_pending = self.reapproach
            self.last_objective = torch.full((fsm.num_envs,), -1, device=fsm.device, dtype=torch.int64)
            # The existing release/stow stage yields to redispatch instead of
            # automatically entering panel motion when cleanup was requested.
            fsm.dagger_cleanup_pending = self.cleanup

    def panel_base(self, fsm, state, rows):
        from gr00t.rl.auto_open.panel_base_readiness import panel_base_measurement
        return panel_base_measurement(fsm,state,rows)

    def handle_station(self, fsm, state, rows, *, locked=False):
        from gr00t.rl.auto_open.station_approval import retained, approve
        ready = (torch.zeros(len(rows), device=rows.device, dtype=torch.bool)
                 if locked else retained(fsm, state, rows))
        pending = rows[~ready]
        if not len(pending):
            return ready
        requested = rows
        rows = pending
        handle = state['door_body_state_w'][rows, fsm.handle_body_idx, :7]
        center = handle[:, :3]+_quat_rotate(handle[:, 3:7], fsm.handle_center_local[rows])
        angle = fsm.hinge_axis_sign[rows]*state['door_joint_position'][rows, fsm.hinge_idx]
        normal = _quat_rotate(_yaw_quat(angle), fsm.door_normal[rows])[:, :2]
        tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
        sign = torch.where(((fsm.hinge_world[rows, :2]-center[:, :2])*tangent).sum(-1) >= 0, 1., -1.)
        root = state['root_states'][rows]
        delta = root[:, :2]-center[:, :2]
        yaw = torch.atan2(-normal[:, 1], -normal[:, 0])-_yaw_from_wxyz(root[:, 3:7])
        yaw = torch.atan2(yaw.sin(), yaw.cos())
        coordinates = torch.stack(((delta*normal).sum(-1), sign*(delta*tangent).sum(-1),
                                   sign*torch.rad2deg(yaw)), -1)
        if self.distribution is None:
            self.distribution = JointStanceDistribution(
                state['door_body_state_w'][:, fsm.handle_body_idx, 2]
                +_quat_rotate(state['door_body_state_w'][:, fsm.handle_body_idx, 3:7],
                              fsm.handle_center_local)[:,2]-fsm.env.scene.env_origins[:,2], 'push')
        admitted = (self.distribution.contains(coordinates, rows=rows, minimum_rate=.8)
                    if locked else self.distribution.contains_with_margin(coordinates, rows=rows))
        if not locked:
            approve(fsm, state, rows[admitted])
        ready[torch.isin(requested, rows[admitted])] = True
        self.log(dict(event='handle_station_admission', rows=requested.tolist(),
                      ready=ready.tolist(), current_point_only=locked,
                      minimum_rate=.8 if locked else .95,
                      newly_approved_rows=[] if locked else rows[admitted].tolist()))
        return ready

    def instructions(self, fsm, state, rows):
        """Describe the remaining task from live state, not the frozen expert stage."""
        unlocked = fsm.handle_unlocked(state, rows)
        codes = torch.full_like(rows, 2)
        locked = rows[~unlocked]
        if len(locked):
            codes[~unlocked] = self.handle_station(fsm, state, locked).long()
        language = ('Approach the door handle', 'Open the door', 'Enter the room')
        return [language[code] for code in codes.tolist()]

    def _plan(self, planner, method, fsm, state, rows):
        if method == 'plan_pose_path':
            recovery = getattr(fsm, 'handle_command_recovery', None)
            if recovery is not None:
                rows = rows[~recovery.active[rows]]
        if len(rows):
            planner.execute_plan(method, fsm, state, rows)

    def _hold_base_here(self, fsm, state, rows):
        fsm.base_hold_nominal_xy[rows] = state['root_states'][rows, :2]
        fsm.base_hold_nominal_yaw[rows] = _yaw_from_wxyz(state['root_states'][rows, 3:7])

    def _approach(self, fsm, planner, state, rows):
        if not len(rows):
            return
        from gr00t.rl.auto_open.approach_planning import plan_approach
        from gr00t.rl.auto_open.control import APPROACH_ARRIVAL
        handle = state['door_body_state_w'][:, fsm.handle_body_idx, :7]
        center = handle[:, :3]+_quat_rotate(handle[:, 3:7], fsm.handle_center_local)
        nominal = fsm.station_xy.clone()
        angle = fsm.hinge_axis_sign*state['door_joint_position'][:, fsm.hinge_idx]
        normal = _quat_rotate(_yaw_quat(angle), fsm.door_normal)[:, :2]
        clearance = ((nominal-center[:, :2])*normal).sum(-1)
        goals, _, _, _, coupled = plan_approach(fsm.env, state, nominal, normal,
            fsm.hinge_world[:, :2], self.seed_tensor.to(fsm.device),
            standoff=clearance, handle_center=center, motion='push',
            eligible=torch.zeros(fsm.num_envs,device=fsm.device,dtype=torch.bool).scatter_(0,rows,True))
        timeline, _, admitted, report = coupled
        for name in ('poses','velocities','length','index','first_segment_end'):
            getattr(fsm.approach_trajectory,name)[rows] = getattr(timeline,name)[rows]
        fsm.transition(rows, fsm.Stage.APPROACH_HANDLE)
        from gr00t.rl.robot_control.stages import planning_failure_scope
        with planning_failure_scope(fsm, fsm.stage.clone()):
            fsm.fail(rows[~report['body_route_available'][rows]], 56)
            fsm.fail(rows[report['body_route_available'][rows] & ~admitted[rows]], 57)
        planned = rows[admitted[rows]]
        fsm.coupled_approach_ee.install_tensor(planned, fsm.env.coupled_approach_hi_positions[planned],
            fsm.env.coupled_approach_hi_orientations[planned], timeline.length[planned])
        fsm.install_approach_station(goals[rows, :2], goals[rows, 2], rows=rows)
        fsm.reset_base_arrival(rows, APPROACH_ARRIVAL)

    def _stowed(self, fsm, state, rows):
        from gr00t.rl.robot_control.motion_math import _quat_distance, _quat_multiply
        from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
        local = fsm.active_arm_retract_pose_local[rows]
        reference = fsm.env.get_goal_reference_quat()[rows]
        p = fsm.env.get_goal_reference_origin()[rows]+_quat_rotate(
            reference, local[:, :3]+fsm.env.get_goal_center_offset_local()[rows])
        q = _quat_multiply(reference, _euler_xyz_quat(local[:, 3:6]))
        return ((state['ee_pos'][rows]-p).norm(dim=-1) <= .01) \
            & (_quat_distance(state['ee_orn'][rows], q) < .05) \
            & ((state['gripper_position'][rows, 0]-fsm.q_closed[rows]).abs() < .03)

    def resume(self, step, fsm, planner, state, rows=None):
        from contextlib import nullcontext
        self._initialize(fsm)
        rows = torch.arange(fsm.num_envs, device=fsm.device) if rows is None else rows
        if not len(rows):
            return
        fsm.recording_frame = step
        if hasattr(fsm, 'previous_dof_position'):
            fsm.previous_dof_position[rows] = state['dof_pos'][rows]
        if hasattr(fsm, 'arm_stability'):
            fsm.arm_stability.clear(rows)
        journal = getattr(planner, 'planning_journal', None)
        from gr00t.rl.robot_control.stages import planning_inputs
        context = (journal.decision(rows=rows, stage=fsm.stage[rows],
            stage_names={int(s):s.name for s in fsm.Stage}, frame_index=step,
            label='dagger_expert_reentry', sim_time_s=state.get('sim_time'),
            inputs=planning_inputs(state, rows, fsm.env))
            if journal is not None else nullcontext())
        with context:
            from gr00t.rl.auto_open.takeover_plans import invalidate_expert_motion
            invalidate_expert_motion(fsm, planner, rows)
            self._resume(step, fsm, planner, state, rows)

    def _resume(self, step, fsm, planner, state, rows):
        from gr00t.rl.auto_open.joint_grasp_execution import handle_grasp_state, handle_cleanup_state
        from gr00t.rl.auto_open.dagger_panel import plan_takeover_panel
        phase = torch.as_tensor(self.objective(fsm,state),device=fsm.device).expand(fsm.num_envs)
        self.cleanup[rows] = False
        self.reapproach[rows] = False
        press_recovery = getattr(fsm, 'dagger_locked_press_recovery', None)
        if press_recovery is not None:
            press_recovery[rows] = False
        base_ready=torch.ones(fsm.num_envs,device=fsm.device,dtype=torch.bool)
        panel_phase=rows[phase[rows]==1]
        if len(panel_phase):
            from gr00t.rl.auto_open.panel_base_readiness import PANEL_FRAME_WIDTH_FAILURE_CODE
            admission=self.panel_base(fsm,state,panel_phase)
            base_ready[panel_phase]=admission['ready']&admission['fits']
            self.log(dict(event='panel_base_admission',step=step,rows=panel_phase.tolist(),
                **{key:value.tolist() for key,value in admission.items()}))
            failed=panel_phase[~admission['fits']]
            if len(failed):fsm.fail(failed,PANEL_FRAME_WIDTH_FAILURE_CODE)
            rows=rows[~torch.isin(rows,failed)]
            if not len(rows):return
        if hasattr(planner, 'joint_grasp_model'):
            fsm.joint_grasp_model = planner.joint_grasp_model
            fsm.joint_grasp_scene = planner.joint_grasp_scene
            fsm.joint_grasp_lever = planner.joint_grasp_lever
        self._hold_base_here(fsm, state, rows)
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        if hasattr(fsm, 'ee_command_world'):
            fsm.ee_command_world[rows], fsm.ee_orientation_command[rows] = ee_command_start(state, rows, fsm.env)
            fsm.ee_command_valid[rows] = True
        locked = rows[phase[rows] == 0]
        locked_ready = torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.bool)
        if len(locked):
            locked_ready[locked] = self.handle_station(fsm, state, locked, locked=True)
        held = torch.zeros(fsm.num_envs,device=fsm.device,dtype=torch.bool)
        held[rows] = handle_grasp_state(fsm,state,rows)[0]
        from gr00t.rl.auto_open.handle_constraints import fingertip_axis_coverage
        invalid_grasp = torch.zeros_like(held)
        invalid_grasp[rows], tip_bounds = fingertip_axis_coverage(fsm, state, rows)
        bearing = torch.zeros_like(held)
        occupied = torch.zeros_like(held)
        bearing[rows],occupied[rows] = handle_cleanup_state(fsm,state,rows)
        # Lateral overlap alone at a distant approach pose is not a grasp.
        invalid_grasp &= held | bearing | occupied
        held &= ~invalid_grasp
        self.log(dict(event='handle_grasp_geometry', step=step, rows=rows.tolist(),
            covers_axis=invalid_grasp[rows].tolist(), fingertip_lateral_bounds_m=tip_bounds.tolist()))
        # Failure to prove a useful grasp is not proof of release. An edge or
        # single-jaw contact still requires return/release before panel/through
        # motion; only a valid grasp may continue deliberate handle opening.
        engaged = held | bearing | occupied
        # Locked-door re-entry first chooses arm work versus base relocation.
        # A single bearing jaw or occupied pocket suffices unless a tip spans
        # the handle axle. Do not require the ordinary bilateral/closed grasp.
        held[locked] = (bearing[locked] | occupied[locked]) & ~invalid_grasp[locked]
        arm = locked[locked_ready[locked]]
        pressing = arm[held[arm]]
        if len(pressing):
            if press_recovery is None:
                press_recovery = torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.bool)
                fsm.dagger_locked_press_recovery = press_recovery
            press_recovery[pressing] = True
            fsm.begin_handle_operation(state, pressing)
        self._plan(planner, 'plan_grasp', fsm, state, arm[~held[arm]])
        relocate = locked[~locked_ready[locked]]
        withdraw_locked = relocate[bearing[relocate]]
        self.cleanup[withdraw_locked] = True
        self.reapproach[withdraw_locked] = True
        reset_locked = withdraw_locked[
            state['door_joint_position'][withdraw_locked, fsm.handle_joint_idx].abs() >= .05]
        if len(reset_locked):
            fsm.begin_reset_handle(state, reset_locked, recover=True)
            self._plan(planner, 'plan_pose_path', fsm, state, reset_locked)
        release_locked = withdraw_locked[~torch.isin(withdraw_locked, reset_locked)]
        self._plan(planner, 'plan_restore', fsm, state, release_locked)
        free_locked = relocate[~bearing[relocate]]
        if len(free_locked):
            self._approach(fsm, planner, state, free_locked)
        crossed = rows[(phase[rows] == 3) & ~engaged[rows]]
        if len(crossed):
            fsm.begin_middle_after_crossing(crossed)
            self.log(dict(event="middle_preset_after_crossing",step=step,rows=crossed.tolist()))
        # Keep a valid current grasp to finish the sampled opening margin.
        # Push A only requires unlock; keeping a grasp also requires a safe base.
        continue_open = held & (phase == 1) & base_ready & (
            state['door_joint_position'][:, fsm.hinge_idx].abs()
            < fsm.turn_gap_acceptance_angle)
        regrasp = invalid_grasp & (phase == 1)
        handle = rows[continue_open[rows] | regrasp[rows]]
        ready = torch.zeros_like(held)
        station_check = handle[~held[handle] & ~regrasp[handle]]
        if len(station_check):
            ready[station_check] = self.handle_station(fsm,state,station_check)
        ready[handle[held[handle] | regrasp[handle]]] = True
        approach = handle[~ready[handle] & ~held[handle]]
        # An invalid grasp is not a released hand. Unresolved handle engagement
        # must finish the shared release/stow before reapproaching.
        withdraw = approach[engaged[approach]]
        free = approach[~engaged[approach]]
        if len(free):
            self._approach(fsm,planner,state,free)
        self._plan(planner,'plan_grasp',fsm,state,handle[ready[handle] & ~held[handle]])
        grasped = handle[ready[handle] & held[handle]]
        if len(grasped):
            fsm.begin_handle_operation(state,grasped)
            opening = grasped[fsm.stage[grasped] == int(fsm.Stage.OPEN_DOOR_WITH_HANDLE)]
            self._plan(planner,'plan_pose_path',fsm,state,opening)
        cleanup = rows[engaged[rows] & ~continue_open[rows] & ~regrasp[rows] & (phase[rows] > 0)]
        cleanup = torch.unique(torch.cat((cleanup, withdraw)))
        self.cleanup[cleanup] = True
        reset = cleanup[(held[cleanup] | bearing[cleanup])
            & (state['door_joint_position'][cleanup,fsm.handle_joint_idx].abs() >= .05)]
        if len(reset):
            fsm.begin_reset_handle(state,reset,recover=True)
            self._plan(planner,'plan_pose_path',fsm,state,reset)
        release = cleanup[~torch.isin(cleanup,reset)]
        self._plan(planner,'plan_restore',fsm,state,release)
        through = rows[(phase[rows] == 2) & ~engaged[rows]]
        if len(through):
            fsm.begin_pass_through_doorway(through)
            self._plan(planner,'plan_doorway_traversal',fsm,state,through)
        panel_rows = rows[(phase[rows] == 1) & ~engaged[rows]]
        alignment = panel_rows[~base_ready[panel_rows]]
        panel = panel_rows[base_ready[panel_rows]]
        reposition = alignment
        if len(panel):
            fsm.transition(panel,fsm.Stage.MOVE_TO_PANEL_STANDOFF)
            accepted,choice,progress = plan_takeover_panel(planner,fsm,state,panel,
                keep_progress=self.keep_progress,adjust_progress=self.adjust_progress)
            self.log(dict(event='panel_takeover',step=step,rows=panel.tolist(),
                          choice=choice.tolist(),progress_rad=progress.tolist()))
            fsm.stage_steps[panel[accepted]] = 1
            retained = panel[accepted & (choice == 1)]
            if len(retained):
                from gr00t.rl.auto_open.geometry import _batched_panel_finger_clearance_gpu
                from gr00t.rl.auto_open.panel_readiness import panel_standoff_measurement
                clearance = state['ee_pos'].new_zeros(fsm.num_envs)
                clearance[retained] = _batched_panel_finger_clearance_gpu(state,planner.gpu_stage_constants['geometry'],
                    retained,normal_sign=fsm.panel_contact_normal_sign[retained],
                    surface_world=fsm.panel_push_tip_surface_world[retained])
                measured = panel_standoff_measurement(fsm,state,retained,clearance)
                push = retained[measured['sample'] & measured['gripper_closed']]
                if len(push):
                    fsm.begin_push_panel_open(state,push,clearance)
            reposition = torch.cat((reposition,panel[~accepted]))
        if len(reposition):
            stowed = self._stowed(fsm,state,reposition)
            if len(reposition[stowed]):
                fsm.begin_move_to_panel_station(state,reposition[stowed])
            self.cleanup[reposition[~stowed]] = True
            self._plan(planner,'plan_restore',fsm,state,reposition[~stowed])
        self.last_objective[rows] = phase[rows]
        self.log(dict(event='expert_reentry',step=step,rows=rows.tolist(),
            objective=phase[rows].tolist(),stage=fsm.stage[rows].tolist(),held=held[rows].tolist(),
            handle_bearing=bearing[rows].tolist(),handle_pocket_occupied=occupied[rows].tolist(),
            cleanup=self.cleanup[rows].tolist()))

    def expert_boundary(self, step, fsm, planner, state, rows=None):
        self._initialize(fsm)
        rows = torch.arange(fsm.num_envs,device=fsm.device) if rows is None else rows
        phase = torch.as_tensor(self.objective(fsm,state),device=fsm.device).expand(fsm.num_envs)
        stage = fsm.stage
        settled = getattr(fsm, 'release_stable_steps', torch.zeros_like(stage)) >= 10
        # B owns its continuation: after withdrawal, approach directly rather
        # than re-entering station/grasp/phase selection at the same boundary.
        approaching = rows[(self.reapproach &
            (stage == int(fsm.Stage.STOW_ARM_AND_CLOSE_GRIPPER)) & settled)[rows]]
        if len(approaching):
            self.cleanup[approaching] = False
            self.reapproach[approaching] = False
            self._approach(fsm, planner, state, approaching)
            rows = rows[~torch.isin(rows, approaching)]
        cleanup_done = self.cleanup & (stage == int(fsm.Stage.STOW_ARM_AND_CLOSE_GRIPPER)) & settled
        resume = cleanup_done | ((phase == 2) & ((stage != int(fsm.Stage.PASS_THROUGH_DOORWAY))
            | fsm.through_arm_only) & ~self.cleanup)
        crossed = (phase == 1) & (self.last_objective == 0)
        withdrawing = torch.isin(stage,torch.tensor([int(fsm.Stage.RESET_HANDLE),
            int(fsm.Stage.STOW_ARM_AND_CLOSE_GRIPPER)],device=fsm.device))
        opening = torch.isin(stage,torch.tensor([int(fsm.Stage.PRESS_HANDLE),
            int(fsm.Stage.OPEN_DOOR_WITH_HANDLE)],device=fsm.device))
        self.cleanup[rows[crossed[rows] & withdrawing[rows]]] = True
        resume |= crossed & ~withdrawing & ~opening
        # Completion cannot bypass an outstanding handle cleanup either.
        resume |= (phase == 3) & ~self.cleanup & (stage != int(fsm.Stage.SUCCESS)) \
            & (stage != int(fsm.Stage.PASS_THROUGH_DOORWAY))
        dispatch = rows[resume[rows]]
        if len(dispatch):
            self.resume(step,fsm,planner,state,dispatch)
        self.last_objective[rows] = phase[rows]
