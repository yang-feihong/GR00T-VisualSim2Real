"""Batched support-map certificates for convex clearance, with bounded work."""
import itertools
import torch


def closest_simplex(points, count):
    """Closest feature of a <=4 point simplex; retain at most three vertices.

    A tetrahedron containing the origin returns zero and terminates GJK. All
    other answers are convex combinations, so their norms are upper bounds.
    """
    n = len(points)
    best = points[:, 0].clone()
    best2 = best.square().sum(-1)
    indices = torch.zeros((n, 3), device=points.device, dtype=torch.long)
    sizes = torch.ones_like(count)

    def update(value, ids, eligible):
        nonlocal best, best2, indices, sizes
        norm2 = value.square().sum(-1)
        take = eligible & (norm2 < best2)
        best = torch.where(take[:, None], value, best)
        best2 = torch.minimum(best2, torch.where(eligible, norm2, torch.inf))
        selected = indices.new_tensor(list(ids) + [ids[0]] * (3-len(ids)))
        indices = torch.where(take[:, None], selected, indices)
        sizes = torch.where(take, len(ids), sizes)

    for i in range(1, 4):
        update(points[:, i], (i,), count > i)
    for i, j in itertools.combinations(range(4), 2):
        a, edge = points[:, i], points[:, j]-points[:, i]
        t = -(a*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-30)
        update(a+t[:, None]*edge, (i,j), (count > j) & (t > 0) & (t < 1))
    for i,j,k in itertools.combinations(range(4), 3):
        a = points[:,i]; u = points[:,j]-a; v = points[:,k]-a
        uu,vv,uv = u.square().sum(-1),v.square().sum(-1),(u*v).sum(-1)
        au,av = (a*u).sum(-1),(a*v).sum(-1)
        det = uu*vv-uv.square()
        s = (uv*av-vv*au)/det.clamp_min(1e-30)
        t = (uv*au-uu*av)/det.clamp_min(1e-30)
        update(a+s[:,None]*u+t[:,None]*v, (i,j,k),
               (count > k)&(det > 1e-24)&(s > 0)&(t > 0)&(s+t < 1))
    a = points[:,0]; u,v,w = (points[:,i]-a for i in (1,2,3))
    cross = torch.cross(v,w,dim=-1); det = (u*cross).sum(-1)
    divisor = torch.where(det.abs()>1e-24, det, torch.ones_like(det))
    s = (-a*cross).sum(-1)/divisor
    t = (u*torch.cross(-a,w,dim=-1)).sum(-1)/divisor
    z = (u*torch.cross(v,-a,dim=-1)).sum(-1)/divisor
    inside = (count == 4)&(det.abs()>1e-24)&(s>=0)&(t>=0)&(z>=0)&(s+t+z<=1)
    best = torch.where(inside[:,None], 0., best)
    reduced = points.gather(1,indices[...,None].expand(-1,-1,3))
    return best, reduced, sizes


def convex_margin_certificate(support, delta, margin, *, max_iterations=48):
    """Prove distance >= margin, never accept an unconverged upper estimate.

    `support(rows, direction)` returns support of A-B. Each separating plane
    supplies a distance lower bound; the simplex supplies an upper bound.
    Unknown queries remain rejected, independently of the iteration budget.
    """
    n = len(delta)
    ids = torch.arange(n, device=delta.device)
    direction = torch.where(delta.norm(dim=-1,keepdim=True)>1e-12,
                            delta, delta.new_tensor([1.,0.,0.]))
    simplex = delta.new_zeros(n,4,3)
    simplex[:,0] = support(ids,direction)
    closest = simplex[:,0].clone()
    count = torch.ones(n,device=delta.device,dtype=torch.long)
    safe = torch.zeros(n,device=delta.device,dtype=torch.bool)
    resolved = safe.clone()
    for _ in range(max_iterations):
        active = torch.where(~resolved)[0]
        if not len(active): break
        v = closest[active]
        upper = v.norm(dim=-1)
        w = support(active,-v)
        lower = (v*w).sum(-1)/upper.clamp_min(1e-30)
        # Roundoff cannot convert an uncertain boundary into a safe query.
        proved = lower >= margin+1e-9
        finished = proved | (upper < margin) | ((upper-lower).abs()<1e-10)
        safe[active] = proved
        resolved[active[finished]] = True
        pending = active[~finished]
        if not len(pending):continue
        simplex[pending,count[pending]] = w[~finished]
        nearest,reduced,sizes = closest_simplex(simplex[pending],count[pending]+1)
        closest[pending] = nearest
        simplex[pending,:3] = reduced
        count[pending] = sizes
    return safe, resolved
