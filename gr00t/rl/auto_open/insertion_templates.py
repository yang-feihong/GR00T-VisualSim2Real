"""Task-shaped insertion references, with shared collision and IK admission."""
import torch
from gr00t.rl.robot_control.insertion_math import _nlerp, quat_rotate
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.pose_planning import validate_pose_path
from gr00t.rl.robot_control.path_acceptance import contact_departure


def insertion_templates(local, end, eq, limits, g, *, dt=.02):
    """Sample 36 preparation/entry routes around the door's free edge.

    The same 3 x 2 x 3 x 2 grid varies normal retreat, edge clearance,
    route-aligned yaw and early/late turning. Distances scale with the hand's
    swept envelope; no robot joint or recorded case defines the family.
    """
    start, sq = local['ee_pos'].double(), local['ee_orn'].double()
    end, eq = end.double(), eq.double()
    root, joints = local['root_states'].double(), local['arm_joint_positions'].double()
    normal, tangent = local['panel_normal'].double(), local['panel_tangent'].double()
    n, device = len(end), end.device

    # Both closed and current hinge-to-free-edge directions point out of the
    # opening. Their bisector leads around the free edge toward the target.
    closed = quat_rotate(g.scene.body[g.rows, 0, 3:7].double(),
        end.new_tensor([0., 1., 0.]).expand(n, -1))
    closed = closed * torch.where((closed * tangent).sum(-1, keepdim=True) >= 0, 1., -1.)
    outside = closed + tangent
    outside[:, 2] = 0
    outside = outside / outside.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    world = quat_rotate(eq[:, None, None], g.vertices)
    normal_extent = (world * normal[:, None, None]).sum(-1).abs().amax((1, 2))
    # A yawing hand needs its horizontal swept radius, not just its width at
    # the final orientation. Longer approaches also leave more turning room.
    swept_radius = world[..., :2].norm(dim=-1).amax((1, 2))
    departure = ((start - end) * normal).sum(-1).clamp_min(0)
    normal_extent = torch.maximum(normal_extent, .5 * departure)
    params = torch.cartesian_prod(end.new_tensor([0., .5, 1.]),
        end.new_tensor([.5, 1.]), end.new_tensor([0., .5, 1.]), end.new_tensor([0., 1.]))
    count = len(params)
    depth = params[:, 0, None] * normal_extent[None] + .003
    edge = params[:, 1, None] * swept_radius[None] + .003
    prepare = end[None] + edge[..., None] * outside[None] + depth[..., None] * normal[None]
    # Entry stays on the final approach line: no forced corner inside the gap.
    entry = (prepare + end[None]) / 2

    forward = quat_rotate(eq, end.new_tensor([1., 0., 0.]).expand(n, -1))
    heading = torch.atan2(outside[:, 1], outside[:, 0]) - torch.atan2(forward[:, 1], forward[:, 0])
    heading = torch.atan2(torch.sin(heading), torch.cos(heading))
    angle = params[:, 2, None] * heading[None]
    axis = end.new_tensor([0., 0., 1.]).expand(n, -1)
    delta = torch.cat((torch.cos(angle / 2)[..., None],
        torch.sin(angle / 2)[..., None] * axis[None]), -1)
    aligned_q = _quat_multiply(delta, eq[None])
    halfway = torch.cat((torch.cos(angle / 4)[..., None],
        torch.sin(angle / 4)[..., None] * axis[None]), -1)
    entry_q = _quat_multiply(halfway, eq[None])
    prepare_q = torch.where(params[:, 3, None, None] > 0, sq[None], aligned_q)
    knots = torch.stack((start[None].expand(count, -1, -1), prepare, entry,
        end[None].expand(count, -1, -1)), 2)
    orientations = torch.stack((sq[None].expand(count, -1, -1), prepare_q, entry_q,
        eq[None].expand(count, -1, -1)), 2)

    # Include all four knots exactly at samples 0/10/21/32 in one tensor pass.
    ticks = torch.arange(33, device=device)
    segment = (ticks >= 10).long() + (ticks >= 21).long()
    fraction = torch.where(ticks < 10, ticks / 10,
        torch.where(ticks < 21, (ticks - 10) / 11, (ticks - 21) / 11)).double()[None, None]
    p = torch.lerp(knots[:, :, segment], knots[:, :, segment + 1], fraction[..., None]).flatten(0, 1)
    q = _nlerp(orientations[:, :, segment], orientations[:, :, segment + 1], fraction).flatten(0, 1)
    owner = torch.arange(n, device=device).repeat(count)
    geometry = g.select(owner)
    if hasattr(geometry,'contact_clear'):
        feasible = geometry.contact_clear(p,q,torch.full_like(owner,p.shape[1]),dt)
    else:
        gap = geometry.clearance(p, q, .0031)
        feasible = contact_departure(gap, torch.ones_like(gap, dtype=torch.bool), dt, endpoint_clearance_m=.003)
    checked = torch.where(feasible)[0]
    if len(checked):
        ik, _ = validate_pose_path(p[checked], q[checked], torch.full_like(checked, 33),
            root[owner[checked]], joints[owner[checked]], limits,
            start_residual_fade_m=.05, deduplicate_requests=True)
        feasible[checked] &= ik
    lengths = (p[:, 1:] - p[:, :-1]).norm(dim=-1).sum(-1).masked_fill(~feasible, torch.inf)
    order = lengths.reshape(count, n).T.argsort(dim=-1, stable=True)
    return (p.reshape(count, n, 33, 3).transpose(0, 1),
        q.reshape(count, n, 33, 4).transpose(0, 1), order, feasible.reshape(count, n).T)


def best_scored_insertion_path(cache,local,end,endq,limits,geometry,cad_scene,dt,panel_index):
    """Select the shortest template whose final EE references pass both gates.

    All surviving templates are sampled and checked together. A dense failure
    removes only that template; selection keeps the existing stable ranking.
    IK is read-only and the exact checked references are published unchanged.
    """
    from gr00t.rl.auto_open.task_route_geometry import insertion_search_geometry
    from gr00t.rl.robot_control.precision import published_tensor
    proxy=insertion_search_geometry(geometry,cad_scene,endq,panel_index)
    p,q,order,feasible=insertion_templates(local,end,endq,limits,proxy,dt=dt)
    n=len(end);capacity=cache.max_samples
    output=dict(positions=local['ee_pos'][:,None].double().expand(-1,capacity,-1).clone(),
        orientations=local['ee_orn'][:,None].double().expand(-1,capacity,-1).clone(),
        lengths=torch.ones(n,device=end.device,dtype=torch.long),
        valid=torch.zeros(n,device=end.device,dtype=torch.bool))
    owners,candidates=torch.where(feasible)
    selected=torch.full((n,),-1,device=end.device,dtype=torch.long)
    if len(owners):
        pp,qq,ll,overflow=cache._sample(p[owners,candidates],q[owners,candidates],
            torch.full_like(owners,p.shape[2]))
        # Keep the authored goal exactly after interpolation, as every other
        # published route does; an over-capacity path stays rejected.
        tail=(torch.arange(capacity,device=end.device)[None]>=ll[:,None]-1)&~overflow[:,None]
        pp=torch.where(tail[...,None],published_tensor(end[owners])[:,None],pp)
        qq=torch.where(tail[...,None],published_tensor(endq[owners])[:,None],qq)
        # Quantize before admission, including all newly interpolated samples.
        pp,qq=published_tensor(pp),published_tensor(qq)
        active=(torch.arange(capacity,device=end.device)[None]<ll[:,None]) & ~overflow[:,None]
        geometry=proxy.select(owners)
        if hasattr(geometry,'contact_clear'):
            clear=geometry.contact_clear(pp,qq,ll.clamp(1,capacity),dt) & ~overflow
        else:
            gaps=geometry.clearance(pp,qq,.0031,active)
            clear=contact_departure(gaps,active,dt,endpoint_clearance_m=.003) & ~overflow
        checked=torch.where(clear)[0]
        if len(checked):
            ik,_=validate_pose_path(pp[checked],qq[checked],ll[checked],
                local['root_states'][owners[checked]],local['arm_joint_positions'][owners[checked]],
                limits,start_residual_fade_m=.05,deduplicate_requests=True)
            clear[checked] &= ik
        admitted=torch.zeros_like(feasible)
        admitted[owners,candidates]=clear
        ranked=admitted.gather(1,order)
        valid=ranked.any(-1)
        best=order.gather(1,ranked.long().argmax(-1)[:,None])[:,0]
        # Recover each winner's packed path without a per-owner/template loop.
        packed=torch.full_like(order,-1)
        packed[owners,candidates]=torch.arange(len(owners),device=end.device)
        keep=torch.where(valid)[0]
        chosen=packed[keep,best[keep]]
        output['positions'][keep]=pp[chosen]
        output['orientations'][keep]=qq[chosen]
        output['lengths'][keep]=ll[chosen]
        output['valid'][keep]=True
        selected[keep]=best[keep]
    return output,selected,output['valid']
