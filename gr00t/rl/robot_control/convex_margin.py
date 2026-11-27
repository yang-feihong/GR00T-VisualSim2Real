"""Batched support-map certificates for convex clearance, with bounded work."""
import itertools
import torch


_FEATURE_INDICES = {}


def closest_simplex(points, count):
    """Batch all simplex features; keep the original strict tie ordering."""
    device=points.device
    if device not in _FEATURE_INDICES:
        edges=torch.tensor(list(itertools.combinations(range(4),2)),device=device)
        faces=torch.tensor(list(itertools.combinations(range(4),3)),device=device)
        feature_ids=torch.tensor([[i,i,i]for i in range(4)]+[[i,j,i]for i,j in itertools.combinations(range(4),2)]+list(itertools.combinations(range(4),3)),device=device)
        sizes=torch.tensor([1]*4+[2]*6+[3]*4,device=device)
        _FEATURE_INDICES[device]=(edges,faces,feature_ids,sizes)
    edges,faces,feature_ids,sizes=_FEATURE_INDICES[device]
    # Four vertices, six edges and four faces share one feature dimension.
    edge_a=points[:,edges[:,0]];edge=points[:,edges[:,1]]-edge_a
    t=-(edge_a*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-30)
    edge_point=edge_a+t[...,None]*edge
    edge_ok=(count[:,None]>edges[None,:,1])&(t>0)&(t<1)
    a=points[:,faces[:,0]];u=points[:,faces[:,1]]-a;v=points[:,faces[:,2]]-a
    uu,vv,uv=u.square().sum(-1),v.square().sum(-1),(u*v).sum(-1)
    au,av=(a*u).sum(-1),(a*v).sum(-1);det=uu*vv-uv.square()
    ss=(uv*av-vv*au)/det.clamp_min(1e-30)
    tt=(uv*au-uu*av)/det.clamp_min(1e-30)
    face_point=a+ss[...,None]*u+tt[...,None]*v
    face_ok=(count[:,None]>faces[None,:,2])&(det>1e-24)&(ss>0)&(tt>0)&(ss+tt<1)
    candidates=torch.cat((points,edge_point,face_point),1)
    eligible=torch.cat((torch.arange(4,device=device)[None]<count[:,None],edge_ok,face_ok),1)
    norm2=candidates.square().sum(-1).masked_fill(~eligible,torch.inf)
    selected=norm2.argmin(-1)
    best=candidates.gather(1,selected[:,None,None].expand(-1,1,3))[:,0]
    indices=feature_ids[selected];reduced=points.gather(1,indices[...,None].expand(-1,-1,3))
    # The containing tetrahedron is the only feature requiring four vertices.
    a=points[:,0];u,v,w=(points[:,i]-a for i in (1,2,3))
    cross=torch.cross(v,w,dim=-1);det=(u*cross).sum(-1)
    divisor=torch.where(det.abs()>1e-24,det,torch.ones_like(det))
    ss=(-a*cross).sum(-1)/divisor
    tt=(u*torch.cross(-a,w,dim=-1)).sum(-1)/divisor
    zz=(u*torch.cross(v,-a,dim=-1)).sum(-1)/divisor
    inside=(count==4)&(det.abs()>1e-24)&(ss>=0)&(tt>=0)&(zz>=0)&(ss+tt+zz<=1)
    best=torch.where(inside[:,None],0.,best)
    return best,reduced,sizes[selected]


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
