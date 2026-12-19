"""Bounded FK connection proposals; original publication certificates decide."""
import torch
from .grasp_kinematics import endpoint_inverse
from .grasp_routes import retime_grasp_knots
from gr00t.rl.robot_control import pose_planning
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

# Local grasp-frame capture positions; not collision exemptions or commands.
CAPTURE_OFFSETS = ((0.,0.,0.),(-.05,0.,0.),(-.05,0.,-.025),
                   (-.05,0.,.025),(-.08,0.,-.02),(-.03,0.,-.025),
                   (-.06,-.04,-.02),(-.06,.04,-.02))
MAX_CONNECTION_CANDIDATES = 2*len(CAPTURE_OFFSETS)


def configuration_connection_bank(start,start_q,end,end_q,roots,joints,goal_joints,
                                   initial,opened,closed,limits,*,dt,capacity,
                                   model,lever,rows,corridor_scale=None,continuous_clock=True,local_departure=False,deduplicate=False):
    """Sample at most sixteen joint guides, with no per-curve optimizer.

    Start inverse alternatives and capture IK run in batches. FK provides the
    EE proposals and joint witnesses; every published sample remains subject
    to the ordinary geometry, inverse and adjacent-joint checks.
    """
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    from .ee_aperture import aperture_comfort,single_open_close
    n=len(start);c=len(CAPTURE_OFFSETS);device=start.device
    inverse=pose_planning.solve_pose_targets(start,start_q,
        base_position_world=roots[:,:3],base_orientation_world_xyzw=roots[:,[4,5,6,3]],
        initial_arm_joint_positions=joints,joint_limits=limits,
        position_tolerance_m=1e-7,orientation_tolerance=1e-7,iterations_per_waypoint=120)
    exact,alternate=endpoint_inverse(start,start_q,roots,joints,limits)
    starts=torch.stack((inverse.arm_joint_positions,alternate),1)
    offsets=start.new_tensor(CAPTURE_OFFSETS)
    # Use the same chord-relative corridor scale as the Cartesian route bank.
    # A near-goal correction must retain local proposals instead of imposing
    # the fixed centimetre-scale entry offsets intended for a long approach.
    scale=(((end-start).norm(dim=-1)*.2/.06).clamp_max(1.) if corridor_scale is None
           else start.new_full((n,),corridor_scale))
    if local_departure:scale=torch.ones_like(scale)
    anchor,anchor_q=(start,start_q) if local_departure else (end,end_q)
    capture=anchor[:,None]+_quat_rotate(end_q[:,None],offsets[None]*scale[:,None,None])
    cq=anchor_q[:,None].expand(-1,c,-1)
    captured,capture_joints=endpoint_inverse(capture.reshape(-1,3),cq.reshape(-1,4),
        roots[:,None].expand(-1,c,-1).reshape(-1,13),
        goal_joints[:,None].expand(-1,c,-1).reshape(-1,6),limits)
    capture_joints=capture_joints.reshape(n,c,6)
    # An exact fixed-orientation capture can lie outside a thin reachable
    # manifold. A limited differential joint proposal still has valid FK and
    # may turn the wrist; it is never admitted without the original gates.
    _,_,jac=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],goal_joints)
    desired=capture-end[:,None]
    jp=jac[:,:3]
    matrix=jp@jp.transpose(-1,-2)+torch.eye(3,device=device,dtype=start.dtype)[None]*.0025
    direction=torch.linalg.solve(matrix,desired.transpose(1,2))
    change=(jp.transpose(-1,-2)@direction).transpose(1,2).clamp(-.45,.45)
    proposal=(goal_joints[:,None]+change).clamp(limits[:,0],limits[:,1])
    captured=captured.reshape(n,c)
    capture_joints=torch.where(captured[...,None],capture_joints,proposal)
    capture_joints[:,0]=goal_joints
    clock=torch.linspace(0,1,65,device=device,dtype=start.dtype)
    prefix_fraction=.125
    u=((clock-prefix_fraction)/(1-prefix_fraction)).clamp(0,1)[None,None,None,:,None]
    branches=torch.ones((n,2),device=device,dtype=torch.bool)
    if deduplicate:
        # Equal joint boundaries produce exactly the same FK/aperture curves.
        # Skip only bit-identical alternatives; keep distinct inverse branches.
        branches[:,1]=exact & (starts[:,0]!=starts[:,1]).any(-1)
    branch_owner,branch_id=torch.where(branches)
    b=len(branch_owner)
    begin=starts[branch_owner,branch_id,None,None,:].expand(b,c,65,6)
    via=capture_joints[branch_owner,:,None,:].expand_as(begin)
    terminal=goal_joints[branch_owner,None,None,:].expand_as(begin)
    phase=u.reshape(1,1,65,1)
    guide=torch.where(phase<=.65,torch.lerp(begin,via,(phase/.65).clamp_max(1)),
                      torch.lerp(via,terminal,((phase-.65)/.35).clamp(0,1)))
    guide[:,0]=torch.lerp(begin[:,0],terminal[:,0],phase[:,0])
    guide=guide.flatten(0,1);owners=branch_owner.repeat_interleave(c)
    body=roots[owners,None].expand(-1,65,-1).reshape(-1,13)
    p,r,_=b2z1_gripper_pose_and_jacobian(body[:,:3],body[:,[4,5,6,3]],guide.reshape(-1,6))
    p=p.reshape(-1,65,3);q=_matrix_to_quaternion_wxyz(r).reshape(-1,65,4)
    # First remove inherited command residual while keeping its inverse branch
    # fixed. This is the command's FK realization, never a measured waypoint.
    from gr00t.rl.robot_control.planning_geometry import _slerp
    phase=(clock/max(prefix_fraction,1e-12)).clamp(0,1)[None]
    prefix=clock<=prefix_fraction
    p[:,prefix]=torch.lerp(start[owners,None],p[:,:1],phase[:,prefix,None])
    q[:,prefix]=_slerp(start_q[owners,None],q[:,:1],phase[:,prefix])
    p[:,0],q[:,0]=start[owners],start_q[owners]
    p[:,-1],q[:,-1]=end[owners],end_q[owners]
    baseline=initial[owners,None].expand(-1,65).clone();baseline[:,-1]=closed[owners]
    angles,_=aperture_comfort(p,q,baseline,rows[owners],model,lever,opened[owners],closed[owners],grasp=True,grid_size=9,
        initial_contact_fade_m=.03 if local_departure else None)
    angles=single_open_close(angles,initial[owners],closed[owners],opened[owners],preserve_future=True)
    values=retime_grasp_knots(p,q,initial[owners],opened[owners],closed[owners],
        dt=dt,capacity=capacity,aperture_knots=angles,joint_knots=guide,continuous_clock=continuous_clock)
    pp,qq,aa,ll,dense_guide=values
    dense_roots=roots[owners,None].expand(-1,pp.shape[1],-1).reshape(-1,13)
    fk,rotation,_=b2z1_gripper_pose_and_jacobian(dense_roots[:,:3],dense_roots[:,[4,5,6,3]],dense_guide.reshape(-1,6))
    fk=fk.reshape_as(pp);fq=_matrix_to_quaternion_wxyz(rotation).reshape_as(qq)
    moving=(dense_guide-dense_guide[:,:1]).abs().amax(-1)>1e-10
    from gr00t.rl.robot_control.precision import published_tensor
    pp=torch.where(moving[...,None],published_tensor(fk),pp)
    qq=torch.where(moving[...,None],published_tensor(fq),qq)
    last=torch.arange(pp.shape[1],device=device)[None]>=(ll-1)[:,None]
    pp=torch.where(last[...,None],published_tensor(end[owners,None]),pp)
    qq=torch.where(last[...,None],published_tensor(end_q[owners,None]),qq)
    values=pp,qq,aa,ll,dense_guide
    valid=(branch_id==0)|exact[branch_owner]
    return owners,valid.repeat_interleave(c),starts[branch_owner,branch_id].repeat_interleave(c,dim=0),values



def verified_seed_inverse(positions,orientations,*,base_position_world,
                          base_orientation_world_xyzw,initial_arm_joint_positions,joint_limits):
    """Keep an already valid joint witness instead of numerically changing branch.

    This is a forward check at the original ordinary planning precision, with
    the original joint limits. Seeds outside those standards still invoke the
    shared inverse. No inherited residual exception is used by this fast path.
    """
    from dataclasses import fields
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import (BatchedSteadyEeInverseResult,
        _matrix_to_quaternion_wxyz,_orientation_error)
    p,r,_=b2z1_gripper_pose_and_jacobian(base_position_world,base_orientation_world_xyzw,initial_arm_joint_positions)
    q=_matrix_to_quaternion_wxyz(r)
    desired=orientations/orientations.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    pe=p-positions;qe=_orientation_error(desired,r)
    limits=joint_limits if joint_limits.ndim==3 else joint_limits[None]
    within=((initial_arm_joint_positions>=limits[...,0])&(initial_arm_joint_positions<=limits[...,1])).all(-1)
    good=within & torch.isfinite(pe).all(-1)&torch.isfinite(qe).all(-1)
    good &= (pe.norm(dim=-1)<=pose_planning.PLANNING_POSITION_TOLERANCE_M)&(qe.norm(dim=-1)<=1e-4)
    result=BatchedSteadyEeInverseResult(command_position_world=p,command_orientation_world_wxyz=q,
        arm_joint_positions=initial_arm_joint_positions.clone(),arm_position_targets=initial_arm_joint_positions.clone(),
        position_error=pe,orientation_error=qe,exact=good)
    failed=torch.where(~good)[0]
    if len(failed):
        solved=pose_planning.solve_pose_targets(positions[failed],orientations[failed],
            base_position_world=base_position_world[failed],base_orientation_world_xyzw=base_orientation_world_xyzw[failed],
            initial_arm_joint_positions=initial_arm_joint_positions[failed],
            joint_limits=joint_limits if joint_limits.ndim==2 else joint_limits[failed])
        for field in fields(result):getattr(result,field.name)[failed]=getattr(solved,field.name)
    return result


def check_configuration_witness(p,q,length,roots,seeds,limits,*,sample_seeds,checked_mask,**options):
    # The same dense result is checked by the unmodified path validator,
    # including prefix/terminal residual rules and adjacent-joint continuity.
    mask=checked_mask.clone()
    mask[torch.arange(len(p),device=p.device),(length-1).clamp(0,p.shape[1]-1)]=True
    inverse=pose_planning.solve_pose_grid(p,q,roots,seeds,limits,query_mask=mask,
        sample_seeds=sample_seeds,solver=verified_seed_inverse)
    return pose_planning.validate_pose_path(p,q,length,roots,seeds,limits,
        sample_seeds=sample_seeds,checked_mask=checked_mask,inverse_result=inverse,**options)


def _search_configuration_bank(start,start_q,end,end_q,roots,joints,goal_joints,
                                      initial,opened,closed,limits,*,dt,capacity,
                                      model,lever,scene,rows,center,axis,half,radius,panel_index,
                                      corridor_scale=None,continuous_clock=True,local_departure=False):
    """Bounded batched proposals, followed by unchanged original certificates."""
    from .joint_grasp import grasp_route_geometry
    from .gripper_soft_region import GripperSoftRegion,trajectory_red_cost,select_red_routes
    n=len(rows);device=rows.device
    owner,eligible,seeds,values=configuration_connection_bank(start,start_q,end,end_q,
        roots,joints,goal_joints,initial,opened,closed,limits,dt=dt,capacity=capacity,
        model=model,lever=lever,rows=rows,corridor_scale=corridor_scale,continuous_clock=continuous_clock,local_departure=local_departure,deduplicate=True)
    p,q,a,length,guide=values
    eligible &= (length>0)&(length<=capacity)
    active=torch.arange(capacity,device=device)[None]<(length-1)[:,None]
    if continuous_clock:
        # FK reconstruction can slightly change the curve used for timing.
        # Check its final published samples before considering the proposal.
        eligible &= published_rates_valid(p,q,a,length,dt=dt)
    probe=torch.zeros_like(active)
    indices=((length-1)[:,None]*p.new_tensor([0.,.125,.25,.5,.75,.875,1.])[None]).long().clamp(0,capacity-1)
    probe.scatter_(1,indices,True);probe &= active
    inverse_queries=torch.zeros(n,device=device,dtype=torch.long)
    geometry_queries=torch.zeros_like(inverse_queries)
    inverse_pass=torch.zeros_like(eligible);geometry_pass=torch.zeros_like(eligible)
    options=dict(start_residual_fade_m=.05,terminal_residual_fade_m=.05,max_joint_step_rad=3*dt)
    ix=torch.where(eligible)[0]
    if len(ix):
        valid,_=check_configuration_witness(p[ix],q[ix],length[ix],roots[owner[ix]],seeds[ix],limits,
            sample_seeds=guide[ix],checked_mask=probe[ix],**options)
        inverse_queries.index_add_(0,owner[ix],probe[ix].sum(-1));ix=ix[valid]
    if len(ix):
        clear,_=grasp_route_geometry(model,scene,rows[owner[ix]],p[ix],q[ix],a[ix],
            center[owner[ix]],axis[owner[ix]],half[owner[ix]],radius[owner[ix]],length[ix],dt,
            lever=lever,query_mask=probe[ix],screen_only=True)
        geometry_queries.index_add_(0,owner[ix],probe[ix].sum(-1));ix=ix[clear.all(-1)]
    if len(ix):
        valid,_=check_configuration_witness(p[ix],q[ix],length[ix],roots[owner[ix]],seeds[ix],limits,
            sample_seeds=guide[ix],checked_mask=active[ix],**options)
        inverse_queries.index_add_(0,owner[ix],active[ix].sum(-1));inverse_pass[ix]=valid;ix=ix[valid]
    if len(ix):
        clear,_=grasp_route_geometry(model,scene,rows[owner[ix]],p[ix],q[ix],a[ix],
            center[owner[ix]],axis[owner[ix]],half[owner[ix]],radius[owner[ix]],length[ix],dt,
            lever=lever,query_mask=active[ix])
        geometry_queries.index_add_(0,owner[ix],active[ix].sum(-1));geometry_pass[ix]=clear.all(-1)
    scores=p.new_full((len(p),),torch.inf)
    ix=torch.where(geometry_pass)[0]
    if len(ix):
        # Retain the full red-region semantics, including hardware and room,
        # while excluding the panel in precisely the existing soft scene.
        soft=GripperSoftRegion(model,getattr(lever,'outer_scene',scene),rows[owner[ix]],panel_index,lever=lever)
        width=int(length[ix].max())
        red=trajectory_red_cost(soft.penalty(p[ix,:width],q[ix,:width],a[ix,:width]),length[ix])
        scores[ix]=red.to(scores)
    selected=select_red_routes(owner,scores,length,n)
    found=selected<len(p);take=selected.clamp_max(len(p)-1)
    counts=torch.bincount(owner,minlength=n);offsets=counts.cumsum(0)-counts
    attempts=torch.zeros(n,device=device,dtype=torch.long).index_add_(0,owner,eligible.long())
    ik_count=torch.zeros_like(attempts).index_add_(0,owner,inverse_pass.long())
    geometry_count=torch.zeros_like(attempts).index_add_(0,owner,geometry_pass.long())
    return p[take],q[take],a[take],length[take],found,dict(
        attempts=attempts,inverse_routes=ik_count,geometry_routes=geometry_count,
        inverse_queries=inverse_queries,geometry_queries=geometry_queries,
        selected=torch.where(found,take-offsets[owner[take]],-1),
        joint_witness=guide[take])


def search_configuration_connections(start,start_q,end,end_q,roots,joints,goal_joints,
                                      initial,opened,closed,limits,*,dt,capacity,
                                      model,lever,scene,rows,center,axis,half,radius,panel_index):
    """Preserve successes, then expand the start and task-pose neighborhoods.

    The extra control points vary both their position anchor and wrist frame;
    no contact classification or prescribed recovery sequence is involved.
    Every candidate retains the same hard certificates and red cost ranking.
    """
    result=list(_search_configuration_bank(start,start_q,end,end_q,roots,joints,goal_joints,
        initial,opened,closed,limits,dt=dt,capacity=capacity,model=model,lever=lever,
        scene=scene,rows=rows,center=center,axis=axis,half=half,radius=radius,panel_index=panel_index))
    # Prefer the continuous-clock families. The old segmented timing is a
    # compatibility fallback, not an obligatory repeat before a wider route.
    for scale,clock,departure,offset in ((None,True,True,2*MAX_CONNECTION_CANDIDATES),
                                       (2.,True,False,3*MAX_CONNECTION_CANDIDATES),
                                       (1.,False,False,MAX_CONNECTION_CANDIDATES)):
        pending=torch.where(~result[4])[0]
        if not len(pending):break
        extra=_search_configuration_bank(start[pending],start_q[pending],end[pending],end_q[pending],
            roots[pending],joints[pending],goal_joints[pending],initial[pending],opened[pending],closed[pending],limits,
            dt=dt,capacity=capacity,model=model,lever=lever,scene=scene,rows=rows[pending],
            center=center[pending],axis=axis[pending],half=half[pending],radius=radius[pending],panel_index=panel_index,
            corridor_scale=scale,continuous_clock=clock,local_departure=departure)
        accepted=pending[extra[4]]
        for i in range(5):result[i][accepted]=extra[i][extra[4]]
        for key in ('attempts','inverse_routes','geometry_routes','inverse_queries','geometry_queries'):
            result[5][key][pending]+=extra[5][key]
        result[5]['selected'][accepted]=offset+extra[5]['selected'][extra[4]]
        if 'joint_witness' in extra[5]:
            result[5]['joint_witness'][accepted]=extra[5]['joint_witness'][extra[4]]
    return tuple(result)


def published_rates_valid(p,q,a,length,*,dt):
    """Check the dispatched curve, allowing only its source FP32 roundoff."""
    from gr00t.rl.robot_control.precision import position_quantization_radius
    from .grasp_routes import EE_TRANSLATION_SPEED_M_S,EE_ROTATION_STEP_RAD
    active=torch.arange(p.shape[1]-1,device=p.device)[None]<(length-1)[:,None]
    radius=position_quantization_radius(p.float())
    bound=EE_TRANSLATION_SPEED_M_S*dt+radius[:,1:]+radius[:,:-1]+2e-8
    unit=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    chord=torch.minimum((unit[:,1:]-unit[:,:-1]).norm(dim=-1),
                        (unit[:,1:]+unit[:,:-1]).norm(dim=-1))
    angle=4*torch.asin((chord/2).clamp_max(1))
    valid=((p[:,1:]-p[:,:-1]).norm(dim=-1)<=bound)
    valid &= angle<=EE_ROTATION_STEP_RAD+2e-5
    valid &= (a[:,1:]-a[:,:-1]).abs()<=.5*dt+1e-6
    return (valid|~active).all(-1)
