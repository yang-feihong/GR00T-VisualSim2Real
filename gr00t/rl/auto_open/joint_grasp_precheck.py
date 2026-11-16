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


def qualify_pregrasp(planner,fsm,state,rows):
    """Predict FK pregrasp starts, joint grasp routes, and existing followup IK.

    Scene indices refer to actual environments; hypothetical robot states live
    in a separate compact table. No robot or door state is written to simulation.
    """
    cache=planner.gpu_stage_constants;g=cache['geometry'];count=cache['position'].shape[1]
    candidates=rows.repeat_interleave(count);number=len(candidates);device=rows.device
    starts=cache['position'][rows].flatten(0,1);start_q=cache['quat'][rows].flatten(0,1)
    inverse,owner,_=planner._inverse_pose_bank(fsm,state,candidates,starts[:,None],start_q[:,None],torch.ones(number,device=device,dtype=torch.long))
    p_error=torch.empty(number,device=device,dtype=inverse.position_error.dtype)
    q_error=torch.empty_like(p_error)
    p_error[owner]=inverse.position_error.norm(dim=-1);q_error[owner]=inverse.orientation_error.norm(dim=-1)
    pose_ok=torch.isfinite(p_error)&torch.isfinite(q_error)&(p_error<=PLANNING_POSITION_TOLERANCE_M)&(q_error<=1e-4)
    fk_p=torch.empty_like(starts);fk_q=torch.empty_like(start_q)
    fk_p[owner]=inverse.command_position_world.to(starts.dtype);fk_q[owner]=inverse.command_orientation_world_wxyz.to(start_q.dtype)
    fk_joints=state['dof_pos'][candidates][:,planner.arm_joint_ids].clone()
    fk_joints[owner]=inverse.arm_joint_positions.to(fk_joints.dtype)
    checked=torch.zeros(number,device=device,dtype=torch.bool);joint_ok=torch.zeros_like(checked)
    followup_ok=torch.zeros_like(checked);bad_samples=(~pose_ok).long()
    errors=dict(candidate=torch.arange(number,device=device),position_error=p_error,orientation_error=q_error,
                positions=starts,orientations=start_q)
    diagnostics={}
    found=torch.zeros(len(rows),device=device,dtype=torch.bool)
    original_index=torch.arange(number,device=device)
    # Preserve first-feasible pitch priority. Each wave batches every unresolved
    # environment; successful environments do not compute unused later pitches.
    for pitch in range(count):
        ix=torch.where(pose_ok & (original_index%count==pitch) & ~found[original_index//count])[0]
        if not len(ix):continue
        env=candidates[ix]
        hypothetical={name:state[name][env].clone() for name in ('root_states','dof_pos')}
        hypothetical['ee_pos']=fk_p[ix];hypothetical['ee_orn']=fk_q[ix]
        hypothetical['gripper_position']=fsm.q_open[env,None].clone()
        hypothetical['ee_goal_cart_world']=fk_p[ix]
        hypothetical['ee_goal_orn_quat_world']=fk_q[ix]
        hypothetical['gripper_command']=fsm.q_open[env,None].clone()
        hypothetical['dof_pos'][:,planner.arm_joint_ids]=fk_joints[ix]
        planner.joint_grasp_scene.update(state);planner.joint_grasp_lever.update(state)
        handle=state['door_body_state_w'][env,fsm.handle_body_idx].double()
        center=handle[:,:3]+_quat_rotate(handle[:,3:7],g['handle_center_local'][env].double())
        axis=_quat_rotate(handle[:,3:7],g['handle_axis_local'][env].double())
        free=_quat_rotate(handle[:,3:7],g['handle_free_axis_local'][env].double())
        plan=plan_joint_grasp(hypothetical,env,planner.joint_grasp_model,planner.joint_grasp_scene,
            center,axis,g['handle_radius'][env].double(),g['handle_half_length'][env].double(),
            fsm.q_open[env].double(),fsm.q_closed[env].double(),start_q[ix],planner.arm_joint_ids,
            planner.joint_limits,capacity=fsm.grasp_path.capacity,free_axis=free,lever=planner.joint_grasp_lever,
            state_rows=torch.arange(len(ix),device=device),control_dt=float(fsm.env.dt),door_normal=g["door_normal"][env],panel_body_index=fsm.panel_body_idx)
        checked[ix]=True;joint_ok[ix]=plan.valid
        for key,value in plan.diagnostics.items():
            if key not in diagnostics:
                diagnostics[key]=torch.zeros((len(rows),count,*value.shape[1:]),device=device,dtype=value.dtype)
            diagnostics[key].reshape(number,*value.shape[1:])[ix]=value
        good=torch.where(plan.valid)[0]
        if len(good):
            original=ix[good];actual=candidates[original]
            last=plan.lengths[good].long()-1
            grasp=plan.positions[good,last].to(starts.dtype);grasp_q=plan.orientations[good,last].to(start_q.dtype)
            bodies=state['door_body_state_w'];panel_q=bodies[actual,fsm.panel_body_idx,3:7]
            press_axis=_quat_rotate(panel_q,fsm.handle_joint_axis_panel_local[actual])
            handle_start=state['door_joint_position'][actual,fsm.handle_joint_idx]
            hinge_angle=fsm.hinge_axis_sign[actual]*(fsm.turn_gap_angle[actual]+math.radians(2)+fsm.turn_gap_margin[actual])
            positions,orientations,follow_owner=grasp_followup_pose_family(grasp,grasp_q,
                bodies[actual,fsm.handle_body_idx,:3],press_axis,fsm.hinge_world[actual],hinge_angle,
                handle_start,torch.full_like(handle_start,PRESS_HANDLE_TARGET_ANGLE_RAD))
            # The inverse uses hypothetical-state rows here; scene owners are
            # only used by the joint planner above, never by this pure IK check.
            result,packed,_=planner._inverse_pose_bank(fsm,hypothetical,good[follow_owner],
                positions[:,None],orientations[:,None],torch.ones(len(positions),device=device,dtype=torch.long))
            pe=result.position_error.norm(dim=-1);qe=result.orientation_error.norm(dim=-1)
            bad=~torch.isfinite(pe)|~torch.isfinite(qe)|(pe>PLANNING_POSITION_TOLERANCE_M)|(qe>1e-4)
            total=torch.zeros(len(good),device=device,dtype=torch.long)
            total.scatter_add_(0,follow_owner[packed],bad.long())
            followup_ok[original]=total==0;bad_samples[original]+=total
            errors['candidate']=torch.cat((errors['candidate'],original[follow_owner[packed]]))
            errors['position_error']=torch.cat((errors['position_error'],pe))
            errors['orientation_error']=torch.cat((errors['orientation_error'],qe))
            errors['positions']=torch.cat((errors['positions'],positions[packed]))
            errors['orientations']=torch.cat((errors['orientations'],orientations[packed]))
        planner._record_stats('pregrasp_joint_grasp',len(ix),errors=(~plan.valid).sum())
        found[ix//count]=joint_ok[ix]&followup_ok[ix]
    valid=pose_ok&joint_ok&followup_ok
    shape=(len(rows),count)
    return dict(valid=valid.reshape(shape),pose_ok=pose_ok.reshape(shape),joint_checked=checked.reshape(shape),
                joint_ok=joint_ok.reshape(shape),followup_ok=followup_ok.reshape(shape),
                failed_samples=bad_samples.reshape(shape),errors=errors,diagnostics=diagnostics)
