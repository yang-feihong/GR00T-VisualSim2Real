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
        start,start_q,end,end_q,initial,opened,closed,roots,joints,joint_limits)
    guide=ReleaseGuide(model,scene,lever,rows,opened,closed,dt,roots,command_joints,joint_limits)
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
    from .ik_reference_continuation import reference_continuation
    with torch.no_grad():
        # Both seeds solve the same Cartesian path in actual command order.
        # The alternate seed is a boundary inverse already found by the shared
        # initializer. No joint path is interpolated or commanded.
        n=len(rows)
        boundary_seed=witness[:,0]if release else witness[:,-1]
        bank=torch.stack((joints,boundary_seed),0).reshape(2*n,6)
        values=reference_continuation(
            reference_p[None].expand(2,-1,-1,-1).reshape(2*n,QUERIES,3),
            reference_q[None].expand(2,-1,-1,-1).reshape(2*n,QUERIES,4),
            roots[None].expand(2,-1,-1).reshape(2*n,13),bank,joint_limits,
            reverse=not release)
        values=tuple(value.reshape(2,n,*value.shape[1:])for value in values)
        candidates,pe,qe=values[:3]
        from gr00t.rl.robot_control.path_acceptance import prefix_weight,terminal_weight
        from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M
        start_weight=prefix_weight(reference_p,reference_q,.05)[None]
        end_weight=(terminal_weight(reference_p,reference_q,
            torch.full((n,),QUERIES,device=rows.device,dtype=torch.long),.05)[None]
            if not release else torch.zeros_like(start_weight))
        ptol=torch.maximum(torch.full_like(pe,PLANNING_POSITION_TOLERANCE_M),pe[:,:,:1]*start_weight)
        ptol=torch.maximum(ptol,pe[:,:,-1:]*end_weight)
        qtol=1e-4+qe[:,:,:1]*start_weight+qe[:,:,-1:]*end_weight
        violation=((pe-ptol).clamp_min(0)+.05*(qe-qtol).clamp_min(0)).amax(-1)
        roughness=(candidates[:,:,1:]-candidates[:,:,:-1]).square().sum((-1,-2))
        alternate=(violation[0]>0)&((violation[1]<violation[0])|
            ((violation[1]==violation[0])&(roughness[1]<roughness[0])))
        # Use the same nearby numerical-branch preference as endpoint_inverse.
        # A lower path residual alone must not purchase a farther initial
        # configuration. This changes initialization ranking only; all hard
        # trajectory gates and the inherited Cartesian command stay unchanged.
        actual_first=candidates[:,:,-1]if not release else candidates[:,:,0]
        initial_distance=(actual_first-joints[None]).square().sum(-1)
        alternate&=initial_distance[1]<=initial_distance[0]
        selected=alternate.long();owner=torch.arange(n,device=rows.device)
        reference_joints,reference_position_error,reference_orientation_error,achieved_p,achieved_q=(
            value[selected,owner]for value in values)
        init_metrics.update(reference_inverse_seed_bank_selected=selected,
            reference_inverse_seed_bank_violation=violation.transpose(0,1),
            reference_inverse_seed_bank_roughness=roughness.transpose(0,1),
            reference_inverse_seed_bank_initial_distance_squared_rad=initial_distance.transpose(0,1))
    # Restore the Cartesian initial guess toward the same continuous inverse
    # branch. Fixed actual endpoints and the existing contact-phase XY/attitude
    # are preserved. This is numerical feasibility restoration, not a joint-
    # interpolated trajectory or an expansion of the endpoint allowance.
    from .ee_gradient_route import nlerp
    # Overrelax numerical pose restoration slightly into the feasible side.
    # This only changes the Cartesian initial guess; all endpoint and final
    # pose tolerances remain unchanged.
    shift=achieved_p-reference_p
    gain=1.25*(.03/(1.25*shift.norm(dim=-1)).clamp_min(.03)).clamp_max(1)
    projected_p=reference_p+shift*gain[...,None]
    chord=torch.minimum((reference_q-achieved_q).norm(dim=-1),(reference_q+achieved_q).norm(dim=-1))
    angle=4*(chord/2).clamp_max(1).asin()
    projected_q=nlerp(reference_q,achieved_q,1.25*(.20/(1.25*angle).clamp_min(.20)).clamp_max(1))
    projected_p[...,:2]=torch.where((moved==0)[...,None],start[:,None,:2],projected_p[...,:2])
    projected_q=torch.where((moved==0)[...,None],start_q[:,None],projected_q)
    projected_p[:,0],projected_p[:,-1]=start,end
    projected_q[:,0],projected_q[:,-1]=start_q,end_q
    unphase=fraction[:,None]+(1-fraction[:,None])*progress
    p=torch.cat((sample_progress(projected_p,unphase)[...,:2],projected_p[...,2:]),-1)
    q=sample_progress(projected_q,unphase,quaternion=True)
    p[:,0],p[:,-1]=start,end
    q[:,0],q[:,-1]=start_q,end_q
    init_metrics.update(reference_restoration_translation_m=(projected_p-reference_p).norm(dim=-1).amax(-1),
                        reference_restoration_orientation_rad=angle.amax(-1))
    reference_p=torch.cat((sample_progress(p,moved)[...,:2],p[...,2:]),-1)
    reference_q=sample_progress(q,moved,quaternion=True)
    guide.reference_positions=reference_p.detach();guide.reference_orientations=reference_q.detach()
    guide.reference_joints=reference_joints.detach()
    guide.joints=reference_joints[:,0].detach()
    init_metrics.update(reference_max_position_error_m=reference_position_error.amax(-1),
                        reference_max_orientation_error=reference_orientation_error.amax(-1))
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
