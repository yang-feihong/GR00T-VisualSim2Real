"""Qualify pregrasp candidates with the same passive joint grasp planner."""
import math
import torch
from gr00t.rl.auto_open.joint_grasp import plan_joint_grasp
from gr00t.rl.auto_open.pregrasp_reachability import PRESS_HANDLE_TARGET_ANGLE_RAD, PRESS_HANDLE_LATCH_RELEASE_M
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.robot_control.motion_math import _axis_angle_quat, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _normalize, _quat_rotate


def _segment_indices(count):
    """Pack ragged inclusive samples without copying a maximum to the host."""
    length = count + 1
    owner = torch.repeat_interleave(torch.arange(len(count), device=count.device), length)
    offset = torch.cumsum(length, 0) - length
    sample = torch.arange(owner.shape[0], device=count.device) - offset[owner]
    return owner, sample / count[owner]


def grasp_followup_pose_family(
    grasp, grasp_q, axle, axis, hinge, hinge_angle, handle_start, handle_target
):
    """Pack the existing press, door-turn and handle-return IK lookahead."""
    grasp_q = _normalize(grasp_q)
    positions, orientations, owners = [], [], []
    axis = _normalize(axis)

    def rotation_segment(point, quat, pivot, rotation_axis, rotation_angle):
        radius = torch.linalg.vector_norm(torch.cross(point - pivot, rotation_axis, dim=-1), dim=-1)
        count = (
            torch.maximum(
                torch.ceil(rotation_angle.abs() / math.radians(1)),
                torch.ceil(rotation_angle.abs() * radius / 0.004),
            )
            .clamp_min(1)
            .long()
        )
        owner, fraction = _segment_indices(count)
        rotation = _axis_angle_quat(rotation_axis[owner], rotation_angle[owner] * fraction)
        positions.append(pivot[owner] + _quat_rotate(rotation, (point - pivot)[owner]))
        orientations.append(_quat_multiply(rotation, quat[owner]))
        owners.append(owner)
        final = _axis_angle_quat(rotation_axis, rotation_angle)
        return pivot + _quat_rotate(final, point - pivot), _quat_multiply(final, quat)

    target = torch.maximum(handle_start, handle_target)
    rotation_segment(grasp, grasp_q, axle, axis, target - handle_start)
    release = torch.minimum(
        torch.maximum(
            torch.full_like(target, math.radians(45) * PRESS_HANDLE_LATCH_RELEASE_M / 0.03),
            handle_start,
        ),
        target,
    )
    z_axis = torch.zeros_like(axis)
    z_axis[:, 2] = 1
    door_rotation = _axis_angle_quat(z_axis, hinge_angle)
    return_axle = hinge + _quat_rotate(door_rotation, axle - hinge)
    return_axis = _quat_rotate(door_rotation, axis)
    for branch in (release, (release + target) / 2, target):
        rotation = _axis_angle_quat(axis, branch - handle_start)
        point = axle + _quat_rotate(rotation, grasp - axle)
        quat = _quat_multiply(rotation, grasp_q)
        point, quat = rotation_segment(point, quat, hinge, z_axis, hinge_angle)
        rotation_segment(point, quat, return_axle, return_axis, handle_start - branch)
    # Stable owner sort retains segment and sample order for every candidate.
    owner = torch.cat(owners)
    order = torch.argsort(owner, stable=True)
    return torch.cat(positions)[order], torch.cat(orientations)[order], owner[order]


def grasp_followup_inverse(planner, fsm, state, rows, grasp, grasp_q, seeds):
    """One press/turn/return IK predicate for offline reachability and execution."""
    device=rows.device
    bodies=state['door_body_state_w']
    hypothetical={key:state[key][rows].clone() for key in ('root_states','dof_pos')}
    hypothetical['dof_pos'][:,planner.arm_joint_ids]=seeds.to(hypothetical['dof_pos'])
    panel_q=bodies[rows,fsm.panel_body_idx,3:7]
    press_axis=_quat_rotate(panel_q,fsm.handle_joint_axis_panel_local[rows])
    handle_start=state['door_joint_position'][rows,fsm.handle_joint_idx]
    hinge_angle=fsm.hinge_axis_sign[rows]*(fsm.turn_gap_angle[rows]+math.radians(2)+fsm.turn_gap_margin[rows])
    pp,qq,follow_owner=grasp_followup_pose_family(grasp,grasp_q,
        bodies[rows,fsm.handle_body_idx,:3],press_axis,fsm.hinge_world[rows],hinge_angle,
        handle_start,torch.full_like(handle_start,PRESS_HANDLE_TARGET_ANGLE_RAD))
    result,packed,_=planner._inverse_pose_bank(fsm,hypothetical,follow_owner,
        pp[:,None],qq[:,None],torch.ones(len(pp),device=device,dtype=torch.long))
    pe=result.position_error.norm(dim=-1);qe=result.orientation_error.norm(dim=-1)
    bad=~torch.isfinite(pe)|~torch.isfinite(qe)|(pe>PLANNING_POSITION_TOLERANCE_M)|(qe>1e-4)
    total=torch.zeros(len(rows),device=device,dtype=torch.long)
    total.scatter_add_(0,follow_owner[packed],bad.long())
    return total,pe,qe,pp[packed],qq[packed],follow_owner[packed]


def _search_grasp(planner,fsm,state,rows,model,scene,*,roadmap_only=False):
    """Qualify complete grasp trajectories and their followup motion.

    Pitch is an endpoint orientation, never a mandatory pregrasp position.
    Preserve the selected, certified trajectory for execution without replanning.
    """
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    cache=planner.gpu_stage_constants;g=cache['geometry'];count=cache['quat'].shape[1]
    device=rows.device
    checked=torch.zeros((len(rows),count),device=device,dtype=torch.bool)
    joint_ok=torch.zeros_like(checked);followup_ok=torch.zeros_like(checked)
    bad_samples=torch.zeros_like(checked,dtype=torch.long)
    candidate_positions=torch.zeros((len(rows),count,3),device=device,dtype=torch.float64)
    candidate_orientations=torch.zeros((len(rows),count,4),device=device,dtype=torch.float64)
    diagnostics={};found=torch.zeros(len(rows),device=device,dtype=torch.bool)
    search_exhausted=torch.zeros_like(found)
    capacity=fsm.grasp_path.capacity
    selected=JointGraspPlan(
        torch.zeros((len(rows),capacity,3),device=device,dtype=torch.float64),
        torch.zeros((len(rows),capacity,4),device=device,dtype=torch.float64),
        torch.zeros((len(rows),capacity),device=device,dtype=torch.float64),
        torch.ones(len(rows),device=device,dtype=torch.long),found.clone(),{})
    # No pregrasp inverse gate: an unreachable historical pregrasp must not
    # reject a reachable side grasp. Errors below describe only actual followup.
    errors=dict(candidate=torch.empty(0,device=device,dtype=torch.long),
        position_error=torch.empty(0,device=device),orientation_error=torch.empty(0,device=device),
        positions=torch.empty((0,3),device=device),orientations=torch.empty((0,4),device=device))
    for pitch in range(count):
        ix=torch.where(~found)[0]
        if not len(ix):break
        env=rows[ix]
        handle=state['door_body_state_w'][env,fsm.handle_body_idx].double()
        center=handle[:,:3]+_quat_rotate(handle[:,3:7],g['handle_center_local'][env].double())
        axis=_quat_rotate(handle[:,3:7],g['handle_axis_local'][env].double())
        free=_quat_rotate(handle[:,3:7],g['handle_free_axis_local'][env].double())
        def endpoint_filter(positions,orientations,eligible,seeds):
            owner,endpoint=torch.where(eligible)
            accepted=torch.zeros_like(eligible)
            if not len(owner):return accepted
            grasp=positions[owner,endpoint].to(state['ee_pos'])
            grasp_q=orientations[owner,endpoint].to(state['ee_orn'])
            total,pe,qe,pp,qq,follow_owner=grasp_followup_inverse(
                planner,fsm,state,env[owner],grasp,grasp_q,seeds[owner,endpoint])
            accepted[owner,endpoint]=total==0
            # Keep every candidate's evidence, including alternative endpoints.
            original=ix[owner]
            bad_samples[:,pitch].scatter_add_(0,original,total)
            for key,value in dict(candidate=original[follow_owner]*count+pitch,
                    position_error=pe,orientation_error=qe,positions=pp,orientations=qq).items():
                errors[key]=torch.cat((errors[key],value.to(errors[key])))
            return accepted
        from gr00t.rl.robot_control.planning_budget import PlanningBudgetExceeded
        try:
            plan=plan_joint_grasp(state,env,model,scene,
                center,axis,g['handle_radius'][env].double(),g['handle_half_length'][env].double(),
                fsm.q_open[env].double(),fsm.q_closed[env].double(),cache['quat'][env,pitch],
                planner.arm_joint_ids,planner.joint_limits,capacity=capacity,free_axis=free,
                lever=planner.joint_grasp_lever,control_dt=float(fsm.env.dt),
                door_normal=g['door_normal'][env],panel_body_index=fsm.panel_body_idx,endpoint_filter=endpoint_filter,roadmap_only=roadmap_only)
        except PlanningBudgetExceeded:
            # Keep proposals already found for other owners/pitches. The caller
            # still completes their mandatory full-model output certificate.
            search_exhausted[ix]=True
            break
        checked[ix,pitch]=True;joint_ok[ix,pitch]=plan.valid
        candidate_positions[ix,pitch]=plan.positions[:,-1].to(candidate_positions)
        candidate_orientations[ix,pitch]=plan.orientations[:,-1].to(candidate_orientations)
        for key,value in plan.diagnostics.items():
            if key not in diagnostics:
                diagnostics[key]=torch.zeros((len(rows),count,*value.shape[1:]),device=device,dtype=value.dtype)
            diagnostics[key][ix,pitch]=value
        good=torch.where(plan.valid)[0]
        if len(good):
            dest=ix[good]
            followup_ok[dest,pitch]=True
            for key in ('positions','orientations','apertures','lengths'):
                getattr(selected,key)[dest]=getattr(plan,key)[good].to(getattr(selected,key))
            selected.valid[dest]=True
            found[dest]=True
        planner._record_stats('coupled_grasp',len(ix),errors=(~plan.valid).sum())
    valid=joint_ok&followup_ok
    return dict(valid=valid,pose_ok=checked.clone(),joint_checked=checked,
                joint_ok=joint_ok,followup_ok=followup_ok,failed_samples=bad_samples,
                errors=errors,diagnostics=diagnostics,plan=selected,search_budget_exhausted=search_exhausted,
                candidate_positions=candidate_positions,candidate_orientations=candidate_orientations)



def qualify_grasp(planner,fsm,state,rows):
    """Local reduced search, full admission, then batched recovery under one budget."""
    from copy import copy
    from gr00t.rl.auto_open.grasp_geometry import reduced_grasp_model
    from gr00t.rl.robot_control.planning_budget import planning_budget, PlanningBudgetExceeded, mandatory_certification, check_planning_budget
    from gr00t.rl.auto_open.grasp_certification import certify_grasp
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    scene=planner.joint_grasp_scene
    scene.update(state);planner.joint_grasp_lever.update(state)
    planner.joint_grasp_lever.outer_scene=scene
    scene._outer_scene_mesh_bank=None
    if not hasattr(planner,'grasp_search_model'):
        planner.grasp_search_model=reduced_grasp_model(planner.joint_grasp_model)
    local_scene=copy(scene);local_scene.room=None
    # Cold kernel compilation belongs in initialization, not this request budget.
    if rows.is_cuda:torch.cuda.synchronize(rows.device)
    result=None
    exhausted=torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
    recovery=torch.zeros(len(rows),device=rows.device,dtype=torch.long)
    count=planner.gpu_stage_constants['quat'].shape[1]
    def attempt(rr,model,obstacles,roadmap):
        check_planning_budget()
        trial=_search_grasp(planner,fsm,state,rr,model,obstacles,roadmap_only=roadmap)
        proposed=trial['plan'].valid.clone()
        ix=torch.where(proposed)[0]
        if len(ix):
            bank=JointGraspPlan(*(getattr(trial['plan'],key)[ix] for key in
                ('positions','orientations','apertures','lengths','valid')),diagnostics={})
            with mandatory_certification():
                admitted=certify_grasp(planner,fsm,state,rr[ix],bank)
            trial['plan'].valid[ix]=admitted
            trial['valid'][ix]&=admitted[:,None]
        return trial,proposed
    with planning_budget(8.):
        try:
            result,proposed=attempt(rows,planner.grasp_search_model,local_scene,False)
            exhausted |= result['search_budget_exhausted']
            for use_original in (False,True):
                ix=torch.where(~result['plan'].valid & (proposed!=use_original))[0]
                if not len(ix):continue
                trial,_=attempt(rows[ix],planner.joint_grasp_model if use_original else planner.grasp_search_model,scene,True)
                recovery[ix]=2 if use_original else 1
                exhausted[ix] |= trial['search_budget_exhausted']
                for key in ('valid','pose_ok','joint_checked','joint_ok','followup_ok','failed_samples','candidate_positions','candidate_orientations'):
                    result[key][ix]=trial[key]
                for key,value in trial['diagnostics'].items():
                    if key not in result['diagnostics']:
                        result['diagnostics'][key]=value.new_zeros((len(rows),*value.shape[1:]))
                    result['diagnostics'][key][ix]=value
                for key in ('positions','orientations','apertures','lengths','valid'):
                    getattr(result['plan'],key)[ix]=getattr(trial['plan'],key)
                for key,value in trial['errors'].items():
                    if key=='candidate':value=ix[value//count]*count+value%count
                    result['errors'][key]=torch.cat((result['errors'][key],value))
        except PlanningBudgetExceeded:
            if result is not None:
                exhausted=~result['plan'].valid
            else:
                # No complete certificate was obtained. Return a stationary,
                # rejected bank in the same public qualification schema.
                from gr00t.rl.robot_control.ee_commands import ee_command_start
                p,q=ee_command_start(state,rows);capacity=fsm.grasp_path.capacity
                valid=torch.zeros((len(rows),count),device=rows.device,dtype=torch.bool)
                plan=JointGraspPlan(p[:,None].expand(-1,capacity,-1).double().clone(),
                    q[:,None].expand(-1,capacity,-1).double().clone(),
                    state['gripper_command'][rows,:1].expand(-1,capacity).double().clone(),
                    torch.ones(len(rows),device=rows.device,dtype=torch.long),valid.any(-1),{})
                result=dict(plan=plan,valid=valid,pose_ok=valid.clone(),joint_checked=valid.clone(),
                    joint_ok=valid.clone(),followup_ok=valid.clone(),failed_samples=valid.long(),
                    candidate_positions=p[:,None].expand(-1,count,-1).double().clone(),
                    candidate_orientations=q[:,None].expand(-1,count,-1).double().clone(),diagnostics={},
                    errors=dict(candidate=rows.new_empty(0),position_error=p.new_empty(0),
                        orientation_error=p.new_empty(0),positions=p.new_empty((0,3)),orientations=q.new_empty((0,4))))
                exhausted[:]=True
    exhausted &= ~result['plan'].valid
    result['diagnostics'].update(recovery_mode=recovery,budget_exhausted=exhausted)
    return result
