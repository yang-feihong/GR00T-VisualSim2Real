"""One outward contact-phase search, reversed for the inverse grasp task."""
import torch
from .ee_gradient_route import optimize_route,QUERIES
from .joint_route_guidance import ReleaseGuide
from .contact_route_direction import reverse_active,ArrivalGuide
from gr00t.rl.robot_control.ee_commands import previous_ee_target


def plan_endpoint_route(model,scene,lever,state,rows,end,end_q,terminal_aperture,
                        opened,joint_ids,joint_limits,*,dt=.02,capacity=1024,
                        release=False,panel_index=1,state_rows=None):
    """Optimize a given boundary pair with the same logic in either direction.

    The outward problem adjusts Z/aperture before contact-free departure.
    Its time inverse approaches contact-free, then holds XY/attitude while
    adjusting Z/aperture to grasp. Phase progress is optimized, not prescribed.
    Previous commands own the real start; feedback supplies inverse seeds only.
    """
    state_rows=rows if state_rows is None else state_rows
    actual_start,actual_q=previous_ee_target(state,state_rows)
    actual_start,actual_q=actual_start.double(),actual_q.double()
    actual_initial=state['gripper_command'][state_rows,0].double()
    start,start_q=actual_start,actual_q
    end,end_q=end.double(),end_q.double()
    initial=actual_initial;opened,closed=opened.double(),terminal_aperture.double()
    if not release:
        start,end=end,start
        start_q,end_q=end_q,start_q
        initial,closed=closed,initial
    length=torch.full_like(rows,QUERIES)
    roots=state['root_states'][state_rows].double()
    joints=state['dof_pos'][state_rows][:,joint_ids].double()
    from .ee_route_initialization import initialize_route
    p,q,a,witness,command_joints,fraction,init_metrics=initialize_route(model,scene,lever,rows,
        start,start_q,end,end_q,initial,opened,closed,roots,joints,joint_limits,release=True)
    guide=ReleaseGuide(model,scene,scene,lever,rows,opened,closed,dt,roots,command_joints,joint_limits)
    guide.in_place_release=True;guide.release_panel_index=panel_index
    guide.initial_release_progress=fraction
    # The grasp's inherited real start is the outward problem's terminal
    # boundary. Preserve its original IK residual fade in this direction.
    guide.terminal_residual_fade=not release
    from .route_progress import sample_progress
    progress=torch.linspace(0,1,QUERIES,device=rows.device,dtype=p.dtype)[None].expand(len(rows),-1)
    moved=((progress-fraction[:,None])/(1-fraction[:,None]).clamp_min(1e-6)).clamp(0,1)
    reference_p=torch.cat((sample_progress(p,moved)[...,:2],p[...,2:]),-1)
    reference_q=sample_progress(q,moved,quaternion=True)
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    with torch.no_grad():
        reference_ik=solve_pose_grid(reference_p,reference_q,roots,command_joints,joint_limits,sample_seeds=witness)
    guide.reference_positions=reference_p.detach();guide.reference_orientations=reference_q.detach()
    guide.reference_joints=reference_ik.arm_joint_positions.detach()
    result=optimize_route(p,q,a,length,rows,model,scene,opened,closed,dt=dt,
        capacity=capacity,panel_index=panel_index,guide=guide)
    pp,qq,aa,ll=result
    with torch.no_grad():
        rechecked=guide.certify(pp,qq,aa,ll)
    valid=rechecked&(guide.selected_objective_evaluation>=0)&(ll>0)&(ll<=pp.shape[1])
    scene._ee_gradient_last_metrics.update({f'initialization_{key}':value for key,value in init_metrics.items()})
    scene._ee_gradient_last_metrics['final_rechecked']=valid.detach()
    scene._ee_gradient_last_metrics['command_time_reversed']=torch.full_like(valid,not release)
    if hasattr(guide,'certificate_components'):
        for key in guide.certificate_components[0]:
            scene._ee_gradient_last_metrics[f'certificate_{key}_history']=torch.stack(
                [entry[key] for entry in guide.certificate_components],-1)
    if not release:
        result=tuple(reverse_active(value,ll)for value in (pp,qq,aa))+(ll,)
        guide=ArrivalGuide(guide,ll)
    return (*result,valid,guide)
