"""Physical EE reference continuation, separate from dispatched commands."""
import torch


def inherit_ee_path_start(p,q,start,start_q,active):
    """Carry the physical command through an FK guide's numerical residual.

    This corrects the FK realization of the command-owned inverse seed; it
    does not add a waypoint at measurement or reset an executing reference.
    """
    from gr00t.rl.robot_control.path_acceptance import prefix_weight
    from gr00t.rl.robot_control.motion_math import _quat_conjugate,_quat_multiply
    from gr00t.rl.robot_control.planning_geometry import _nlerp
    weight=prefix_weight(p.double(),q.double(),.05)*active[:,None]
    positions=(p.double()+weight[...,None]*(start.double()-p[:,0].double())[:,None]).to(p)
    correction=_quat_multiply(start_q.double(),_quat_conjugate(q[:,0].double()))
    identity=correction.new_tensor([1.,0.,0.,0.]).expand_as(correction)
    turn=_nlerp(identity[:,None],correction[:,None],weight)
    orientations=_quat_multiply(turn,q.double()).to(q)
    positions[:,0]=torch.where(active[:,None],start.to(p),p[:,0])
    orientations[:,0]=torch.where(active[:,None],start_q.to(q),q[:,0])
    return positions,orientations


def prepare_ee_command_path(positions, orientations, lengths, start, start_q, *, capacity,
                            position_step_m=.003, rotation_step_rad=.025):
    """Sample a continuous physical reference independently of any IK solution.

    Retain every original waypoint and hold tick. A supplied physical start
    differing from reference zero gets the existing sampled connecting segment.
    IK residual/contact departure allowances apply to this final path at the
    caller's existing acceptance boundary. Capacity overflow is explicit.
    """
    from gr00t.rl.robot_control.planning_geometry import _slerp
    from gr00t.rl.robot_control.precision import command_tensor

    # All interpolation is local differences in double precision; quantize only
    # the final references. The first reference remains the supplied start.
    p = torch.cat((start[:, None].double(), positions.double()), 1)
    q = torch.cat((start_q[:, None].double(), orientations.double()), 1)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    edge = torch.arange(positions.shape[1], device=p.device)[None]
    active = edge < lengths[:, None]
    distance = (p[:, 1:] - p[:, :-1]).norm(dim=-1)
    a, b = q[:, 1:], q[:, :-1]
    chord = torch.minimum((a-b).norm(dim=-1), (a+b).norm(dim=-1))
    angle = 4 * torch.asin((chord / 2).clamp(0, 1))
    required = torch.maximum(distance / position_step_m, angle / rotation_step_rad)
    finite = (torch.isfinite(p[:, 1:]).all(-1) & torch.isfinite(q[:, 1:]).all(-1)
              & (orientations.double().norm(dim=-1) > 1e-12))
    valid = ((~active | finite).all(-1) & torch.isfinite(start).all(-1)
             & torch.isfinite(start_q).all(-1) & (start_q.norm(dim=-1) > 1e-12)
             & (lengths >= 1) & (lengths <= positions.shape[1]))
    steps = torch.where(active, torch.nan_to_num(required, nan=0., posinf=capacity)
                        .ceil().clamp(1, capacity+1).long(), 0)
    # An identical inherited start adds no tick; ordinary hold samples still do.
    steps[:, 0] = torch.where((distance[:, 0] <= 1e-12) & (angle[:, 0] <= 1e-12),
                              0, steps[:, 0])
    ends = steps.cumsum(1)
    new_lengths = steps.sum(1) + 1
    ticks = torch.arange(capacity, device=p.device)[None].expand(len(p), -1)
    ticks = torch.minimum(ticks, (new_lengths-1)[:, None])
    segment = torch.searchsorted(ends.contiguous(), ticks.contiguous(), right=False)
    segment = segment.clamp_max(positions.shape[1]-1)
    previous = torch.nn.functional.pad(ends[:, :-1], (1, 0)).gather(1, segment)
    fraction = (ticks-previous).double() / steps.gather(1, segment).clamp_min(1)

    def gather(value, index):
        return value.gather(1, index[..., None].expand(-1, -1, value.shape[-1]))

    p0, p1 = gather(p, segment), gather(p, segment+1)
    pp = p0 + (p1-p0) * fraction[..., None]
    qq = _slerp(gather(q, segment), gather(q, segment+1), fraction)
    pp[:, 0], qq[:, 0] = start.double(), start_q.double()
    return (command_tensor(pp), command_tensor(qq), new_lengths.clamp_max(capacity),
            valid & (new_lengths <= capacity))


def ee_command_start(state, rows, env=None):
    """Continue physical intent; middleware retains its own command correction.

    Only a joint-to-Cartesian handoff may seed a path from measurement.
    A missing Cartesian command is an error, never permission to silently
    re-anchor a running Cartesian trajectory to measured feedback.
    """
    joint = state.get('arm_joint_control_mask')
    if joint is None and env is not None:
        joint = getattr(env, 'teleop_arm_joint_control_mask', None)
    if joint is None:
        joint = torch.zeros(state['ee_pos'].shape[0], device=rows.device, dtype=torch.bool)
    joint = torch.as_tensor(joint, device=rows.device)[rows].bool()
    measured_p = torch.as_tensor(state['ee_pos'], device=rows.device)[rows]
    measured_q = torch.as_tensor(state['ee_orn'], device=rows.device)[rows]
    p, q = state.get('ee_goal_cart_world'), state.get('ee_goal_orn_quat_world')
    if p is None or q is None:
        if not bool(joint.all()):
            raise ValueError('Cartesian continuation requires the previous EE command')
        return measured_p, measured_q
    p = torch.as_tensor(p, device=rows.device)[rows]
    q = torch.as_tensor(q, device=rows.device)[rows]
    physical = state.get('ee_reference_cart_world')
    valid = state.get('ee_reference_valid')
    if valid is not None:
        valid = torch.as_tensor(valid, device=rows.device)[rows].bool()
        if physical is None:
            if bool(valid.any()):
                raise ValueError('Valid EE reference requires ee_reference_cart_world')
        else:
            physical = torch.as_tensor(physical, device=rows.device)[rows].to(p)
            p = torch.where(valid[:, None], physical, p)
            reference_q = state.get('ee_reference_orn_quat_world')
            if reference_q is not None:
                reference_q = torch.as_tensor(reference_q, device=rows.device)[rows].to(q)
                q = torch.where(valid[:, None], reference_q, q)
    elif physical is not None:
        raise ValueError('Physical EE reference requires ee_reference_valid')
    elif (execution := getattr(env, 'cartesian_execution', None)) is not None:
        # Compatibility for callers outside the common task loop. Explicit
        # state always takes priority, including an explicitly invalid row.
        physical = execution.reference_world(rows).to(p)
        valid = execution.available[rows].to(p.device)
        p = torch.where(valid[:, None], physical, p)
        q = torch.where(valid[:, None], execution.reference_orientation_world(rows).to(q), q)
    return (torch.where(joint[:, None], measured_p, p),
            torch.where(joint[:, None], measured_q, q))


def previous_ee_target(state,rows):
    """Strict previous-target continuation for grasp/retract planning.

    Feedback may seed inverse queries elsewhere, but cannot supply a Cartesian
    boundary, including when the caller reports a joint-control handoff.
    """
    p=state.get('ee_goal_cart_world');q=state.get('ee_goal_orn_quat_world')
    reference=state.get('ee_reference_cart_world');valid=state.get('ee_reference_valid')
    reference_q=state.get('ee_reference_orn_quat_world')
    if reference is not None and valid is None:
        raise ValueError('Physical EE reference requires ee_reference_valid')
    if p is None or q is None:
        if reference is None or reference_q is None or not bool(valid[rows].all()):
            raise ValueError('Cartesian continuation requires the previous EE command')
        return reference[rows],reference_q[rows]
    p,q=p[rows],q[rows]
    if reference is not None:
        mask=valid[rows,None]
        p=torch.where(mask,reference[rows].to(p),p)
        if reference_q is not None:q=torch.where(mask,reference_q[rows].to(q),q)
    return p,q


def ee_contact_origin(state, rows):
    """Measured geometry metadata; never a replacement motion waypoint."""
    result=dict(contact_ee_pos=state['ee_pos'][rows],contact_ee_orn=state['ee_orn'][rows])
    if 'gripper_aperture' in state:
        result['contact_gripper_aperture']=state['gripper_aperture'][rows]
    return result


def ee_command_route_state(state, rows, env=None):
    p, q = ee_command_start(state, rows, env)
    return dict(ee_pos=p, ee_orn=q, root_states=state['root_states'][rows],
                **ee_contact_origin(state,rows))
