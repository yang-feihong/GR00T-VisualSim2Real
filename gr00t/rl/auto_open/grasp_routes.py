"""Small, grasp-conditioned route bank with motion-synchronized opening.

These are proposals only. The shared grasp planner certifies the published
control-rate geometry and IK; sparse screens can only reject proposals.
"""
import torch
from gr00t.rl.robot_control.planning_geometry import _slerp, _quat_rotate
from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
from gr00t.rl.robot_control.precision import published_tensor

# Direct, tangent capture, then two lateral, two vertical and four diagonal corridors.
# Offsets are in the final TCP frame; there is no required pregrasp waypoint.
ROUTE_OFFSETS = ((0., 0.), (0., 0.), (.06, 0.), (-.06, 0.), (0., .06),
                 (0., -.06), (.045, .045), (-.045, .045),
                 (.045, -.045), (-.045, -.045))


def sample_grasp_route(start, start_q, end, end_q, initial, opened, closed,
                       route, *, dt, capacity):
    """Return one bounded curve per row, retimed jointly for EE and aperture.

    Opening starts in the last 24cm of travel, finishes by 18cm, and
    closure occupies the last 3cm. Retiming slows the moving EE rather than
    adding a stationary opening waypoint. Already-open starts remain open.
    """
    if dt <= 0 or capacity < 2:
        raise ValueError('Positive timestep and at least two samples required')
    n = len(start)
    base_u = torch.linspace(0, 1, 65, device=start.device, dtype=start.dtype)[None].expand(n, -1)
    offset = start.new_tensor([0., *ROUTE_OFFSETS[route]]).expand(n, -1)
    offset = _quat_rotate(end_q, offset)
    if route==0:
        p=start[:,None]+base_u[...,None]*(end-start)[:,None]
        q=_slerp(start_q[:,None],end_q[:,None],base_u)
    else:
        # The final capture tangent lies in the jaw contact plane. A diagonal
        # descent all the way to contact drives the fixed jaw through the lever.
        # This is a continuous capture corridor, not a stop/open pregrasp pose.
        direction=start.new_tensor([1.,0.,0.]).expand(n,-1).clone()
        direction[:,1]=-ROUTE_OFFSETS[route][0]*8
        direction=_quat_rotate(end_q,direction/direction.norm(dim=-1,keepdim=True))
        tail=torch.minimum((end-start).norm(dim=-1)*.5,start.new_full((n,),.06))
        entry=end-tail[:,None]*direction
        f=(base_u/.65).clamp_max(1)
        # Cubic Hermite transit, ending tangent to the short capture corridor.
        delta=entry-start
        tangent=direction*torch.maximum(tail,delta.norm(dim=-1)*.5)[:,None]
        h00=2*f**3-3*f**2+1;h10=f**3-2*f**2+f
        h01=-2*f**3+3*f**2;h11=f**3-f**2
        transit=(h00[...,None]*start[:,None]+h10[...,None]*delta[:,None]
                 +h01[...,None]*entry[:,None]+h11[...,None]*tangent[:,None])
        transit+=torch.sin(torch.pi*f).square()[...,None]*offset[:,None]
        capture=((base_u-.65)/.35).clamp_min(0)
        capture_p=entry[:,None]+capture[...,None]*(end-entry)[:,None]
        jaw_normal=_quat_rotate(end_q,start.new_tensor([0.,0.,1.]).expand(n,-1))
        capture_p-=torch.sin(torch.pi*capture)[...,None]*.012*jaw_normal[:,None]
        p=torch.where((base_u<=.65)[...,None],transit,capture_p)
        q=_slerp(start_q[:,None],end_q[:,None],f)
    p[:,0],p[:,-1]=start,end
    q[:,0],q[:,-1]=start_q,end_q
    return retime_grasp_knots(p,q,initial,opened,closed,dt=dt,capacity=capacity)


def retime_grasp_knots(points,orientations,initial,opened,closed,*,dt,capacity,close_distance=.03,aperture_knots=None):
    """Retime an existing EE route and couple opening to its remaining arc."""
    start=points[:,0];n,width=points.shape[:2]
    ds=(points[:,1:]-points[:,:-1]).norm(dim=-1)
    arc=torch.cat((ds[:,:1]*0,ds.cumsum(-1)),-1)
    # Finish opening before capture, so the moving jaw need not sweep through
    # the handle. This changes one existing schedule, not the route/search bank.
    # Short routes scale the same window to their available remaining arc.
    onset=arc[:,-1:].clamp_max(.24)
    full=torch.minimum(onset*.75,onset.new_full(onset.shape,.18))
    if not 0 < close_distance <= .03:
        raise ValueError('Closing distance must be positive and at most 3cm')
    close=torch.minimum(full*.55,full.new_full(full.shape,close_distance))
    targets=arc[:,-1:]-torch.cat((onset,full,close),-1)
    seg=torch.searchsorted(arc.contiguous(),targets.contiguous(),right=True).sub(1).clamp(0,width-2)
    cut=seg+(targets-arc.gather(1,seg))/ds.gather(1,seg).clamp_min(1e-12)
    base=torch.arange(width,device=points.device,dtype=points.dtype)[None].expand(n,-1)
    u=torch.cat((base,cut),-1).sort(-1).values
    coarse_seg=u.long().clamp_max(width-2)
    fraction=u-coarse_seg
    def gather(value,index):
        return value.gather(1,index[...,None].expand(-1,-1,value.shape[-1]))
    p=gather(points,coarse_seg)*(1-fraction[...,None])+gather(points,coarse_seg+1)*fraction[...,None]
    q=_slerp(gather(orientations,coarse_seg),gather(orientations,coarse_seg+1),fraction)
    travelled=arc.gather(1,coarse_seg)+fraction*ds.gather(1,coarse_seg)
    remaining=(arc[:,-1:]-travelled).clamp_min(0)
    opening = ((onset-remaining)/(onset-full).clamp_min(1e-9)).clamp(0, 1)
    opening = opening.square()*(3-2*opening)
    closing = ((close-remaining)/close.clamp_min(1e-9)).clamp(0, 1)
    closing = closing.square()*(3-2*closing)
    a = initial[:, None] + opening*(opened-initial)[:, None]
    a += closing*(closed-opened)[:, None]
    # Zero-distance motion is a gripper-only transition, with no artificial
    # open-close cycle if already at the selected grasp pose.
    stationary = remaining[:, 0] < 1e-8
    a = torch.where(stationary[:, None], initial[:, None]+(u/(width-1))*(closed-initial)[:, None], a)
    if aperture_knots is not None:
        if aperture_knots.shape != points.shape[:2]:
            raise ValueError('Aperture knots must match spatial knots')
        a=aperture_knots.gather(1,coarse_seg)*(1-fraction)+aperture_knots.gather(1,coarse_seg+1)*fraction
    p[:, 0], p[:, -1] = points[:,0], points[:,-1]
    q[:, 0], q[:, -1] = orientations[:,0], orientations[:,-1]
    a[:, 0], a[:, -1] = initial, closed
    distance = (p[:,1:]-p[:,:-1]).norm(dim=-1)
    rotation = 2*(q[:, 1:]*q[:, :-1]).sum(-1).abs().clamp_max(1).acos()
    ticks = torch.maximum(distance/.0015, rotation/.025)
    ticks = torch.maximum(ticks, (a[:, 1:]-a[:, :-1]).abs()/(min(.5, GRIPPER_COMMAND_MAX_SPEED_RAD_S)*dt))
    ticks = ticks.ceil().long()
    clock = torch.cat((ticks[:, :1]*0, ticks.cumsum(-1)), -1)
    lengths = clock[:, -1]+1
    t = torch.arange(capacity, device=start.device)[None].expand(n, -1)
    t = torch.minimum(t, clock[:, -1:]).contiguous()
    segment = torch.searchsorted(clock.contiguous(), t, right=True).sub(1).clamp(0,p.shape[1]-2)
    left = clock.gather(1, segment)
    f = (t-left).to(start.dtype)/ticks.gather(1, segment).clamp_min(1)
    def gather(value, indices):
        return value.gather(1, indices[..., None].expand(-1, -1, value.shape[-1]))
    pp = gather(p, segment)*(1-f[..., None])+gather(p, segment+1)*f[..., None]
    qq = _slerp(gather(q, segment), gather(q, segment+1), f)
    aa = a.gather(1, segment)*(1-f)+a.gather(1, segment+1)*f
    # Do not smooth or resample after admission: these are exact float32 commands.
    return published_tensor(pp), published_tensor(qq), published_tensor(aa), lengths


def plan_grasp_detour(state,rows,state_rows,model,scene,start,start_q,end,end_q,
                      initial,opened,closed,joint_ids,limits,*,dt,capacity):
    """Bounded shared EE roadmap fallback, then retime the entire grasp once.

    The distant approach uses the actual initial aperture. A capture entry is
    only a fallback route node, never an execution stage or stationary opening.
    """
    from gr00t.rl.auto_open.gripper_route_geometry import GripperRouteGeometry
    from gr00t.rl.robot_control.ee_planning import plan_ee_path
    local_boxes=model.boxes(initial)
    vectors=local_boxes[:,:,[4,2,1]]-local_boxes[:,:,[0]]
    extent=vectors.norm(dim=-1).clamp_min(1e-8)
    from gr00t.rl.auto_open.joint_grasp import original_hand_scene
    geometry=GripperRouteGeometry(original_hand_scene(model,scene),rows,local_boxes.mean(-2),
                                   vectors/extent[...,None],extent/2)
    direction=_quat_rotate(end_q,end.new_tensor([1.,0.,0.]).expand(len(rows),-1))
    entry=end-.16*direction
    local=dict(ee_pos=start,ee_orn=start_q,root_states=state['root_states'][state_rows],
               arm_joint_positions=state['dof_pos'][state_rows][:,joint_ids])
    def nodes(local,target,target_q,limits):
        n=len(target)
        offsets=target.new_tensor([(y,z) for scale in (.08,.16)
                     for y,z in ((scale,0),(-scale,0),(0,scale),(0,-scale),
                                 (scale,scale),(-scale,scale),(scale,-scale),(-scale,-scale))])
        v=torch.cat((offsets[:,:1]*0,offsets),-1)[None].expand(n,-1,-1)
        center=(local['ee_pos']+target)/2
        points=center[:,None]+_quat_rotate(target_q[:,None],v)
        qs=target_q[:,None].expand(-1,len(offsets),-1)
        return points,qs
    p,q,length,found=plan_ee_path(local,entry,end_q,limits,geometry,geometry,
        clearance_m=.003,node_sampler=nodes,node_refiner=None,dt=dt)
    # Padded roadmap references already repeat the entry. Put the goal directly
    # after the last real route node; later slots repeat the exact grasp goal.
    p=torch.cat((p,end[:,None]),1);q=torch.cat((q,end_q[:,None]),1)
    after=torch.arange(p.shape[1],device=p.device)[None]>=length[:,None]
    p=torch.where(after[...,None],end[:,None],p)
    q=torch.where(after[...,None],end_q[:,None],q)
    pp,qq,aa,ll=retime_grasp_knots(p,q,initial,opened,closed,dt=dt,capacity=capacity)
    return pp,qq,aa,ll,found


def fit_capture_surface(p,q,a,length,rows,model,lever,opened,closed,*,dt,capacity):
    """Fit a small knot bank below the real fixed-jaw/handle contact surface.

    This proposes a path around finger ridges and curved handles; it does not
    admit any contact. Full command-rate geometry and IK remain mandatory.
    """
    indices=((length-1)[:,None].clamp_max(p.shape[1]-1)*torch.linspace(
        0,1,65,device=p.device,dtype=p.dtype)[None]).round().long()
    points=p.gather(1,indices[...,None].expand(-1,-1,3)).clone()
    quats=q.gather(1,indices[...,None].expand(-1,-1,4)).clone()
    angles=a.gather(1,indices).clone()
    owners=rows[:,None].expand(-1,65).reshape(-1)
    z=points.new_tensor([0.,0.,1.]).expand(*points.shape)
    normal=_quat_rotate(quats,z)
    for _ in range(2):
        fg,_,fn,_,wall_gap,wall_gradient,aperture_gradient=lever.gaps(owners,model,points.reshape(-1,3),quats.reshape(-1,4),
            angles.reshape(-1),maximum_distance=.03,return_non_inner=True,return_outer_gradient=True)
        shift=((.001-fg)/fn[:,2].clamp_min(.25)).clamp(0,.03).reshape(len(rows),65)
        shift[:,0]=0;shift[:,-1]=0
        displacement=-shift[...,None]*normal
        points+=displacement
        from gr00t.rl.auto_open.grasp_clearance_planning import wall_knot_step,linearized_wall_after_fixed_step
        wall_gap,wall_gradient=linearized_wall_after_fixed_step(quats.reshape(-1,4),fn,fg,
            wall_gap,wall_gradient,displacement.reshape(-1,3))
        points,angles=wall_knot_step(points,angles,wall_gap.reshape(len(rows),65),
            wall_gradient.reshape(len(rows),65,3),aperture_gradient.reshape(len(rows),65),opened,closed)
    return retime_grasp_knots(points,quats,a[:,0],opened,closed,dt=dt,capacity=capacity,
                              aperture_knots=angles)
