"""Takeover point retention over the formal panel contact/arc planners."""

import math
import torch

from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.panel_motion import panel_fingertip_reference, panel_second_point_local
from gr00t.rl.auto_open.panel_push_forecast import panel_candidate_bank
from gr00t.rl.auto_open.doorway_clearance import door_open


def current_candidate(planner, fsm, state, rows, context):
    """Project the current hand's tangent/height onto the real panel surface.

    Preserve the current point without imposing the new-point sampling lattice
    or its conservative hinge/height strata. Formal arrival and arc checks still
    certify the tool and its motion, including the handle and other obstacles.
    """
    baseline, q, normal, tangent, jaw = (v.double() for v in context[:5])
    cache = planner.gpu_stage_constants
    p = state['ee_pos'][rows].double()
    target = p + ((baseline-p)*normal).sum(-1)[:, None]*normal
    offsets = _quat_rotate(q[:, None], jaw)
    tip, surface = panel_fingertip_reference(target, offsets,
        _quat_rotate(q, fsm.depth_axis_local[rows].double()), normal,
        cache['panel_standoff_target_clearance'][rows])
    s = ((surface-fsm.hinge_world[rows])*tangent).sum(-1)
    depth = _quat_rotate(q, fsm.depth_axis_local[rows].double())
    axis_error = torch.acos((depth*(-normal)).sum(-1).clamp(-1., 1.))
    valid = ((s > 0) & (s < cache['panel_hinge_to_free_edge'][rows])
             & (surface[:, 2] >= cache['panel_bottom_z'][rows])
             & (surface[:, 2] <= cache['panel_top_z'][rows])
             & (axis_error <= math.radians(30.)+fsm.grasp_orientation_tolerance[rows]))
    second = _quat_rotate(q, panel_second_point_local(state, rows, fsm.panel_station_moving_body).double())
    params = torch.stack((s, torch.zeros_like(s), torch.zeros_like(s)), -1)
    return dict(targets=target[:, None], quats=q[:, None], tip_offset=tip[:, None],
        tip_surface=surface[:, None], second_tip_offset=second[:, None],
        geometry_valid=valid[:, None], parameters=params[:, None],
        radial_bounds=torch.stack((s, s), -1)[:, None], prefer_longest=True)


def search_candidates(planner, fsm, state, rows, context):
    desired, q, normal, tangent, jaw, handle_bounds = context
    c = planner.gpu_stage_constants
    bank = panel_candidate_bank(desired, q, normal, tangent, jaw,
        fsm.depth_axis_local[rows], fsm.hinge_world[rows], state['root_states'][rows],
        fsm.env.get_goal_center_offset_local()[rows], c['panel_standoff_target_clearance'][rows],
        c['panel_hinge_to_free_edge'][rows], c['panel_bottom_z'][rows], c['panel_top_z'][rows],
        c['panel_contact_edge_margin'][rows], fsm.push_comfort_reach_radius[rows],
        handle_bounds, fsm.hinge_axis_sign[rows],
        second_tip_local=panel_second_point_local(state, rows, fsm.panel_station_moving_body),
        height_upper_offset_m=.30)
    bank['prefer_longest'] = True
    return bank


def enough_progress(fsm, rows, result, threshold):
    stop = result['stop']
    reached_b = door_open(fsm.doorway_projection.gap(stop, rows), stop)
    return result['accepted'] & ((stop-result['start'] >= threshold) | reached_b)


def install_result(planner, fsm, state, result):
    rows, bank, selected = result['rows'], result['bank'], result['selected']
    owners = torch.arange(len(rows), device=rows.device)
    q = bank['quats'][owners, selected]
    fsm.push_planned_stop_hinge[rows] = result['stop'].to(fsm.push_planned_stop_hinge)
    fsm.panel_push_tip_offset_local[rows] = _quat_rotate(
        _quat_conjugate(q), bank['tip_offset'][owners, selected]).to(fsm.panel_push_tip_offset_local)
    fsm.panel_push_tip_surface_world[rows] = bank['tip_surface'][owners, selected].to(fsm.panel_push_tip_surface_world)
    fsm.panel_push_tip_hinge_angle[rows] = result['start'].to(fsm.panel_push_tip_hinge_angle)
    planner._publish_panel_contact(fsm, state, rows,
        bank['targets'][owners, selected].to(fsm.panel_contact_target_world),
        q.to(fsm.panel_contact_command_orientation_world),
        result['normal'].to(fsm.panel_contact_target_world))


def plan_takeover_panel(planner, fsm, state, rows, *, keep_progress, adjust_progress):
    """Retain, adjust or reposition each row with batched formal arc queries."""
    accepted = torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
    choice = torch.zeros(len(rows),device=rows.device,dtype=torch.int64)
    progress = torch.zeros(len(rows),device=rows.device)
    # Two fixed policy passes, independent of environment count.
    for current, threshold in ((True,keep_progress),(False,adjust_progress)):
        owners = torch.where(~accepted)[0]
        if not len(owners):
            break
        pending = rows[owners]
        context = planner._panel_contact_context(fsm,state,pending,current=current)
        bank = (current_candidate if current else search_candidates)(planner,fsm,state,pending,context)
        result = planner._forecast_panel_push(fsm,state,pending,*context,
            candidate_bank=bank,evaluate_only=True)
        joint_mode = state.get('arm_joint_control_mask')
        if joint_mode is not None:
            retry_ids=torch.where(~result['accepted'] & joint_mode[pending])[0]
            if len(retry_ids):
                retry_context=tuple(value[retry_ids] for value in context)
                retry_bank={key:(value[retry_ids] if isinstance(value,torch.Tensor) else value)
                            for key,value in bank.items()}
                retry=planner._forecast_panel_push(fsm,state,pending[retry_ids],*retry_context,
                    candidate_bank=retry_bank,evaluate_only=True,recover_arc_branches=True)
                for key in ('selected','accepted','stop','complete'):
                    if key in result:result[key][retry_ids]=retry[key]
        good = enough_progress(fsm,pending,result,threshold)
        progress[owners] = (result['stop']-result['start']).to(progress)
        if bool(good.any()):
            subset = {key:(value[good] if isinstance(value,torch.Tensor) else value)
                      for key,value in result.items() if key != 'bank'}
            subset['bank'] = {key:(value[good] if isinstance(value,torch.Tensor) else value)
                              for key,value in bank.items()}
            install_result(planner,fsm,state,subset)
            accepted[owners[good]] = True
            choice[owners[good]] = 1 if current else 2
    failed = rows[~accepted]
    fsm.panel_contact_plan_valid[failed] = False
    fsm.panel_arrival_path.clear(failed)
    return accepted,choice,progress
