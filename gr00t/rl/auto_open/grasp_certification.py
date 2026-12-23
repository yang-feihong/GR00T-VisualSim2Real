"""Full-model validation of the path to an already admitted grasp target."""
import torch
from gr00t.rl.auto_open.joint_grasp import grasp_route_geometry, rotate
from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
from .joint_route_guidance import certify_continuous_ik


def certify_grasp(planner, fsm, state, rows, plan):
    model,scene,lever=planner.joint_grasp_model,planner.joint_grasp_scene,planner.joint_grasp_lever
    g=planner.gpu_stage_constants['geometry']
    p,q,a=(getattr(plan,key).float().double() for key in ('positions','orientations','apertures'))
    length=plan.lengths
    # Endpoint contact, clearance, IK and followup were admitted before routing.
    interior=torch.arange(p.shape[1],device=p.device)[None]<(length-1)[:,None]
    handle=state['door_body_state_w'][rows,fsm.handle_body_idx].double()
    center=handle[:,:3]+rotate(handle[:,3:7],g['handle_center_local'][rows].double())
    axis=rotate(handle[:,3:7],g['handle_axis_local'][rows].double())
    from .route_collision_acceptance import collision_counts
    # Final full-model validation observes the same contact phase as routing.
    # Inward capture is checked by the common outward predicates in reverse;
    # panel contact is ignored only during the specified in-place phase.
    from types import SimpleNamespace
    from .contact_route_direction import reverse_active
    from .release_constraints import release_departure_sample,release_constraint_counts
    from .jaw_transit_acceptance import jaw_transit_counts
    rp,rq,ra=(reverse_active(value,length)for value in (p,q,a))
    handoff=release_departure_sample(rp,rq,length)
    clear=collision_counts(model,scene,lever,rows,rp,rq,ra,length,float(fsm.env.dt),
        panel_index=fsm.panel_body_idx,release_handoff=handoff)==0
    phase=SimpleNamespace(model=model,scene=scene,lever=lever,rows=rows,release_phase_samples=handoff)
    phase_ok=release_constraint_counts(phase,rp,rq,ra,length,
        owners=torch.arange(len(rows),device=rows.device))==0
    transit_ok=jaw_transit_counts(model,lever,rows,p,q,a,length).sum(-1)==0
    witness=getattr(plan,'joint_witness',None)
    ik,_,_=certify_continuous_ik(p,q,length,state['root_states'][rows].double(),
        state['dof_pos'][rows][:,planner.arm_joint_ids].double(),planner.joint_limits.double(),float(fsm.env.dt),
        witness=witness,checked_mask=interior,terminal_fade=True)
    return plan.valid & clear & phase_ok & transit_ok & ik & closure_is_monotone(a,length)
