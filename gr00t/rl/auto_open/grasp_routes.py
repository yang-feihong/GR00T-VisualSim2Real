"""Small, grasp-conditioned route bank with motion-synchronized opening.

These are proposals only. The shared grasp planner certifies the published
control-rate geometry and IK; sparse screens can only reject proposals.
"""
import torch
from gr00t.rl.robot_control.planning_geometry import _slerp, _quat_rotate
from gr00t.rl.robot_control import motion_limits
from gr00t.rl.robot_control.motion_limits import (
    GRIPPER_COMMAND_MAX_SPEED_RAD_S, EE_TRANSLATION_SPEED_M_S, EE_ROTATION_STEP_RAD)  # public re-exports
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


def retime_grasp_knots(points,orientations,initial,opened,closed,*,dt,capacity,aperture_knots=None,joint_knots=None,continuous_clock=False,differentiable_clock=False,command_boundary=None):
    """Retime an existing EE route and couple opening to its remaining arc."""
    start=points[:,0];n,width=points.shape[:2]
    def interpolate_quaternion(first,second,fraction):
        exact=_slerp(first.detach(),second.detach(),fraction.detach()) if differentiable_clock else _slerp(first,second,fraction)
        exact=torch.where((first==second).all(-1,keepdim=True),first,exact)
        exact=torch.where((fraction==0)[...,None],first,exact)
        exact=torch.where((fraction==1)[...,None],second,exact)
        if not differentiable_clock:return exact
        # Keep publication values unchanged. The equivalent small-angle branch
        # avoids acos'(1) at identical neighboring orientation commands.
        first=first/first.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        second=second/second.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        second=torch.where((first*second).sum(-1,keepdim=True)<0,-second,second)
        cosine=(first*second).sum(-1).clamp(-1+1e-7,1-1e-7)
        angle=cosine.acos();sine=angle.sin()
        curved=(torch.sin((1-fraction)*angle)[...,None]*first+torch.sin(fraction*angle)[...,None]*second)/sine[...,None]
        linear=torch.lerp(first,second,fraction[...,None])
        linear=linear/linear.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        stable=torch.where(((first*second).sum(-1)>1-1e-6)[...,None],linear,curved)
        return exact+(stable-stable.detach())
    ds=(points[:,1:]-points[:,:-1]).norm(dim=-1)
    arc=torch.cat((ds[:,:1]*0,ds.cumsum(-1)),-1)
    # Finish opening before capture, so the moving jaw need not sweep through
    # the handle. This changes one existing schedule, not the route/search bank.
    # Short routes scale the same window to their available remaining arc.
    onset=arc[:,-1:].clamp_max(.24)
    full=torch.minimum(onset*.75,onset.new_full(onset.shape,.18))
    close=torch.minimum(full*.55,full.new_full(full.shape,.03))
    targets=arc[:,-1:]-torch.cat((onset,full,close),-1)
    seg=torch.searchsorted(arc.contiguous(),targets.contiguous(),right=True).sub(1).clamp(0,width-2)
    cut=seg+(targets-arc.gather(1,seg))/ds.gather(1,seg).clamp_min(1e-12)
    base=torch.arange(width,device=points.device,dtype=points.dtype)[None].expand(n,-1)
    u=torch.cat((base,cut),-1).sort(-1).values
    coarse_seg=u.long().clamp_max(width-2)
    fraction=u-coarse_seg
    def gather(value,index):
        return value.gather(1,index[...,None].expand(-1,-1,value.shape[-1]))
    p=torch.lerp(gather(points,coarse_seg),gather(points,coarse_seg+1),fraction[...,None])
    q=interpolate_quaternion(gather(orientations,coarse_seg),gather(orientations,coarse_seg+1),fraction)
    joint = None if joint_knots is None else torch.lerp(
        gather(joint_knots,coarse_seg),gather(joint_knots,coarse_seg+1),fraction[...,None])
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
    if continuous_clock:
        # Chord angles avoid creating fictitious motion between identical
        # float32 command quaternions whose squared norm differs from one.
        unit=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        chord=torch.minimum((unit[:,1:]-unit[:,:-1]).norm(dim=-1),
                            (unit[:,1:]+unit[:,:-1]).norm(dim=-1))
        rotation=4*torch.asin((chord/2).clamp_max(1))
    else:
        rotation = 2*(q[:, 1:]*q[:, :-1]).sum(-1).abs().clamp_max(1).acos()
    ticks = torch.maximum(distance/(motion_limits.EE_TRANSLATION_SPEED_M_S*dt), rotation/motion_limits.EE_ROTATION_STEP_RAD)
    ticks = torch.maximum(ticks, (a[:, 1:]-a[:, :-1]).abs()/(motion_limits.GRIPPER_COMMAND_MAX_SPEED_RAD_S*dt))
    if joint is not None:
        # A near-singular wrist can move substantially while the TCP barely
        # moves. Bound the FK proposal's joint guide too, before sampling it.
        ticks = torch.maximum(ticks,(joint[:,1:]-joint[:,:-1]).abs().amax(-1)/dt)
    if not continuous_clock:
        ticks = ticks.ceil().long()
    # A continuous curve is sampled at the unchanged control period. Rounding
    # each geometric subdivision up to a full tick invents extra elapsed time;
    # integrate its rate-bounded durations first and round only the total.
    clock = torch.cat((ticks[:, :1]*0, ticks.cumsum(-1)), -1)
    if command_boundary is not None:
        # A channel handoff is an actual command, not a point interpolated
        # away between control ticks. Align this geometric knot to a tick;
        # no physical duration or release height is prescribed.
        boundary=(u<=command_boundary[:,None]).sum(-1).sub(1).clamp_min(0)
        at=clock.gather(1,boundary[:,None])
        clock=clock+torch.where(u>=command_boundary[:,None],at.ceil()-at,0.)
        ticks=clock[:,1:]-clock[:,:-1]
    lengths = clock[:, -1].ceil().long()+1
    if capacity is None:
        # Continuations may need more storage than a nominal expert route.
        # Preserve every timed sample; never speed up or truncate the path.
        capacity = max(1,int(lengths.max()))
    t = torch.arange(capacity, device=start.device)[None].expand(n, -1)
    t = torch.minimum(t, clock[:, -1:]).contiguous()
    segment = torch.searchsorted(clock.contiguous(), t, right=True).sub(1).clamp(0,p.shape[1]-2)
    left = clock.gather(1, segment)
    denominator=ticks.gather(1,segment).clamp_min(1e-12 if continuous_clock else 1)
    f = (t-left).to(start.dtype)/denominator
    def gather(value, indices):
        return value.gather(1, indices[..., None].expand(-1, -1, value.shape[-1]))
    pp = torch.lerp(gather(p, segment),gather(p, segment+1),f[...,None])
    qq = interpolate_quaternion(gather(q, segment), gather(q, segment+1), f)
    aa = a.gather(1, segment)*(1-f)+a.gather(1, segment+1)*f
    # Interpolation normalizes quaternions. Keep the already admitted command
    # at the first/last sample and throughout terminal padding byte-for-byte;
    # even one float32 ULP can select another nearest CAD contact feature.
    pp[:, 0], qq[:, 0], aa[:, 0] = points[:, 0], orientations[:, 0], initial
    terminal = t == clock[:, -1:]
    pp = torch.where(terminal[..., None], points[:, -1:], pp)
    qq = torch.where(terminal[..., None], orientations[:, -1:], qq)
    aa = torch.where(terminal, closed[:, None], aa)
    # Do not smooth or resample after admission: these are exact float32 commands.
    result = (published_tensor(pp), published_tensor(qq), published_tensor(aa), lengths)
    if joint is not None:
        seeds = torch.lerp(gather(joint,segment),gather(joint,segment+1),f[...,None])
        return (*result,seeds)
    return result
