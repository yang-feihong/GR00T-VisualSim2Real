"""Segmented linear-yaw shortlist and task-local CAD screening across owners."""
from copy import copy
import torch
from gr00t.rl.robot_control.insertion_math import quat_rotate, _yaw_rotate
from gr00t.rl.robot_control.convex_mesh_collision import scene_mesh_pairs
from gr00t.rl.robot_control.precision import planning_tensor


def arm_entry_cost(wall,state,rows,scene,seeds,goals,samples=17):
    """Coarse finite-frame envelopes rank proposals; never admit/reject outputs."""
    from gr00t.rl.robot_control.kinematics import oriented_boxes_overlap
    u=torch.linspace(0,1,samples,device=goals.device,dtype=goals.dtype)
    joints=torch.lerp(seeds[:,None],goals[:,None],u[None,:,None]).flatten(0,1)
    env=rows[:,None].expand(-1,samples).flatten()
    poses=wall._poses(state['root_states'][env].double(),joints,state['gripper_position'][env,0].double())
    position=torch.stack([p for p,r in poses],1);rotation=torch.stack([r for p,r in poses],1)
    center=wall.bounds.mean(1);half=(wall.bounds[:,1]-wall.bounds[:,0])/2
    world=position+(rotation@center[None,...,None]).squeeze(-1)
    hit=torch.zeros(len(joints),device=goals.device,dtype=torch.bool)
    for index,c,a,h in scene.box_groups:
        obstacle=scene._world_box(index,c,a,h)
        enabled=(~scene.moving_with_panel[env,index,None])&(h[env].amin(-1)>0)
        overlap=oriented_boxes_overlap(world[:,:,None],rotation[:,:,None],half[None,:,None],
            obstacle.centers[env,None],obstacle.axes[env,None],obstacle.half[env,None],separation_margin=.01)
        hit|=(overlap&enabled[:,None]).any((1,2))
    clear=(~hit).reshape(len(goals),samples)
    return 10*(~clear[:,-1]).to(goals)+2*(~clear).to(goals).mean(-1)


def select_gap_sequence(cache,state,rows,field,geometry,tip,scene,joint_ids,limits,wall,panel_index,max_lines=32,samples=33):
    from gr00t.rl.auto_open.pull_gap_precomputation import reconstruct_linear_arc
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    owner,rank,yaw,change,span,eligible,k=linear_yaw_shortlist(field,max_lines)
    n=field['yaw_feasible'].shape[0]
    if not len(owner):
        return dict(valid=torch.zeros(n,device=rows.device,dtype=torch.bool),yaw_deg=field['angles_deg']*0,
            slope_deg_per_door_deg=span*0,tested_lines=field['angle_lengths']*0,coarse_valid_lines=field['angle_lengths']*0)
    sequence=dict(valid=torch.ones(len(owner),device=rows.device,dtype=torch.bool),yaw_deg=yaw,
        slope_deg_per_door_deg=change/span[owner].clamp_min(1e-12))
    local_field={key:value[owner] if torch.is_tensor(value) and value.ndim and value.shape[0]==n and key!='yaw_deg' else value for key,value in field.items()}
    arc=reconstruct_linear_arc(cache,planning_tensor(state),rows[owner],local_field,sequence,scene,
        samples=samples,geometry=geometry.select(owner),tip=tip[owner])
    p,q=arc['positions'],arc['orientations']
    env=rows[owner[:,None].expand(-1,samples).flatten()]
    # These are affine pose carriers of reduced convex parts, not hand OBBs.
    corners=geometry.centers[:,:,None]+torch.einsum('njac,njka->njkc',geometry.axes,
        p.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])[None,None]*geometry.halves[:,:,None])
    vertices=geometry.mesh_spec.from_carriers(corners,geometry.mesh_coefficients)
    flat_owner=owner[:,None].expand(-1,samples).flatten()
    vertices=p.flatten(0,1)[:,None,None]+quat_rotate(q.flatten(0,1)[:,None,None],vertices[flat_owner])
    hinge=cache.hinge_world[env].double();turn=arc['delta'].flatten()
    measured=hinge[:,None,None]+_yaw_rotate(-turn[:,None,None].expand(vertices.shape[:-1]),vertices-hinge[:,None,None])
    pairs,strict=scene_mesh_pairs(scene,env,measured,geometry.mesh_spec,.003-1e-7,panel_index=panel_index,panel_only=True,affine_topology=True)
    clear=strict.all(-1)&pairs.flatten(1).all(-1)
    local_scene=copy(scene);local_scene.room=None
    pairs,strict=scene_mesh_pairs(local_scene,env,vertices,geometry.mesh_spec,.003,panel_index=panel_index,hinge=hinge,delta=turn,affine_topology=True)
    clear&=strict.all(-1)&pairs.flatten(1).all(-1)
    passed=clear.reshape(len(owner),samples).all(-1)
    roots=state['root_states'][rows[owner]].double();seeds=state['dof_pos'][rows[owner]][:,joint_ids].double()
    inverse=solve_pose_targets(p[:,0],q[:,0],base_position_world=roots[:,:3],
        base_orientation_world_xyzw=roots[:,[4,5,6,3]],initial_arm_joint_positions=seeds,
        joint_limits=limits,deduplicate_requests=True)
    cost=(inverse.arm_joint_positions-seeds).norm(dim=-1)+.1*torch.deg2rad(change.abs())
    cost+=arm_entry_cost(wall,state,rows[owner],scene,seeds,inverse.arm_joint_positions)
    bank=cost.new_full((n,k),torch.inf)
    bank[owner,rank]=cost.masked_fill(~passed,torch.inf)
    index=bank.argmin(-1)
    source=torch.zeros((n,k),device=rows.device,dtype=torch.long)
    source[owner,rank]=torch.arange(len(owner),device=rows.device)
    selected=source[torch.arange(n,device=rows.device),index]
    counts=torch.zeros(n,device=rows.device,dtype=torch.long).scatter_add_(0,owner,passed.long())
    return dict(valid=field['valid']&(counts>0),yaw_deg=yaw[selected],
        slope_deg_per_door_deg=sequence['slope_deg_per_door_deg'][selected],
        tested_lines=eligible.sum(-1),coarse_valid_lines=counts)


def _yaw_brackets(psi,origin,step,count):
    coordinate=((psi-origin)/step).clamp(0,count-1)
    nearest=coordinate.round()
    coordinate=torch.where((coordinate-nearest).abs()<1e-7,nearest,coordinate)
    lower=coordinate.floor().long();weight=coordinate-lower
    return lower.clamp_max(count-1),(lower+1).clamp_max(count-1),weight


def linear_yaw_shortlist(field,max_lines=32):
    """Keep bounded, directed straight lines without crossing unsupported yaw bins."""
    support=field['yaw_feasible'];angles=field['angles_deg'];axis=field['yaw_deg'];length=field['angle_lengths']
    n,a,y=support.shape;device=support.device
    time=torch.arange(a,device=device)
    active=time[None]<length[:,None]
    if y<2 or not torch.allclose(axis[1:]-axis[:-1],(axis[1]-axis[0]).expand(y-1)) or axis[1]<=axis[0]:
        raise ValueError('The task yaw axis must be uniformly increasing')
    first,last=support[:,0],support[torch.arange(n,device=device),length-1]
    oi,bi,ei=torch.where(first[:,:,None]&last[:,None,:])
    delta=axis[ei]-axis[bi]
    span=angles[torch.arange(n,device=device),length-1]-angles[:,0]
    keep=(delta*field['yaw_direction'][oi]>=0)&((span[oi]>0)|(bi==ei))
    oi,bi,ei,delta=oi[keep],bi[keep],ei[keep],delta[keep]
    fraction=((angles[oi]-angles[oi,:1])/span[oi,None].clamp_min(1e-12)).clamp(0,1)
    yaw=axis[bi,None]+delta[:,None]*fraction
    lo,hi,weight=_yaw_brackets(yaw,axis[0],axis[1]-axis[0],y)
    lower=support[oi[:,None],time[None],lo];upper=support[oi[:,None],time[None],hi]
    fits=((lower&((weight<=1e-7)|upper))|~active[oi]).all(-1)
    score=delta.abs()+.01*(axis[bi]-(axis[0]+axis[-1])/2).abs()
    bank=score.new_full((n,y*y),torch.inf)
    bank[oi[fits],(bi*y+ei)[fits]]=score[fits]
    k=min(max_lines,y*y)
    order=bank.argsort(dim=-1,stable=True)[:,:k]
    eligible=bank.gather(1,order).isfinite()
    owner,rank=torch.where(eligible)
    begin=order[owner,rank]//y;end=order[owner,rank]%y
    change=axis[end]-axis[begin]
    fraction=((angles[owner]-angles[owner,:1])/span[owner,None].clamp_min(1e-12)).clamp(0,1)
    yaw=axis[begin,None]+change[:,None]*fraction
    return owner,rank,yaw,change,span,eligible,k
