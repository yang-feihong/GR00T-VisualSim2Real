"""Selected EE goal -> shared obstacle route -> exact timed command samples."""
import torch
from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.planning_geometry import _slerp


@planning_precision
def sample_target_route(planner,state,rows,end,end_q,capacity,*,minimum_steps=None,geometry=None,eligible=None):
    """Keep the goal fixed; reject over-capacity paths instead of truncating.

    An existing minimum duration stretches the route clock without imposing
    any transit waypoint. Every resampled path uses the same contact-departure
    rule as the roadmap, including its one-second initial-contact allowance.
    """
    from gr00t.rl.robot_control.ee_planning import plan_ee_path, sampled_ee_contact_clear
    from gr00t.rl.robot_control.ee_commands import ee_command_start, ee_command_route_state
    p0,q0=ee_command_start(state, rows, planner.planning_environment)
    positions=p0[:,None].expand(-1,capacity,-1).clone()
    orientations=q0[:,None].expand(-1,capacity,-1).clone()
    lengths=torch.ones_like(rows);found=torch.zeros_like(rows,dtype=torch.bool)
    valid_goal=torch.isfinite(end).all(-1)&torch.isfinite(end_q).all(-1)
    if eligible is not None:
        valid_goal &= eligible
    active=torch.where(valid_goal)[0]
    if not len(active):return positions,orientations,lengths,found
    rr=rows[active];dt=planner.planning_environment.dt
    if geometry is None:
        points,quats,sizes,clear=planner._retract_route(state,rr,end[active],end_q[active])
    else:
        g=geometry.select(active)
        local=ee_command_route_state(state, rr, planner.planning_environment)
        local['arm_joint_positions']=state['dof_pos'][rr][:,planner.arm_joint_ids]
        points,quats,sizes,clear=plan_ee_path(local,end[active],end_q[active],planner.joint_limits,g,g,dt=dt)
    p,q,n,overflow=planner.pull_geometry._sample(points,quats,sizes)
    count=n if minimum_steps is None else torch.maximum(n,minimum_steps[active]+1)
    tick=torch.arange(capacity,device=rows.device)[None]
    clock=tick.to(p).div((count-1).clamp_min(1)[:,None]).clamp_max(1)*(n-1).clamp_min(0)[:,None]
    before=clock.floor().long().clamp_max(p.shape[1]-1);after=(before+1).clamp_max(p.shape[1]-1)
    fraction=clock-before.to(clock)
    def gather(value,index):return value.gather(1,index[:,:,None].expand(-1,-1,value.shape[-1]))
    pp=torch.lerp(gather(p,before),gather(p,after),fraction[:,:,None])
    qq=_slerp(gather(q,before),gather(q,after),fraction)
    valid=clear&~overflow&(count<=capacity)
    check=torch.where(valid)[0]
    if len(check):
        if geometry is None:
            valid[check] &= planner._retract_route_clear(state,rr[check],pp[check],qq[check],count[check])
        else:
            g=geometry.select(active[check])
            valid[check] &= sampled_ee_contact_clear(g,g,pp[check],qq[check],count[check],dt)
    positions[active],orientations[active],lengths[active],found[active]=pp,qq,count,valid
    return positions,orientations,lengths,found
