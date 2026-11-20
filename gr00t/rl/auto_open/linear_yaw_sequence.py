"""Batched randomized straight lines through bounded or circular yaw support sets.

The field certifies sampled poses only. Lines may interpolate between adjacent
supported yaw samples, never across a hole. Their exact EE poses and intervening
trajectory still need the existing geometric/IK execution checks.
"""
import torch


def sample_linear_yaw_sequence(angles_deg,yaw_deg,feasible,lengths,*,direction,
                               generator=None,max_batch=2048):
    """Select psi(theta)=start+slope*(theta-theta0), with directed slope.

    direction=+1 is nondecreasing, -1 nonincreasing; constants are allowed.
    Enumerate only supported first/last yaw pairs, in randomized order, and
    retire an owner after its first passing line. At most one circular turn is
    used; the endpoint sign selects the appropriate +/-360deg lift. No IK,
    graph search, optimization solver, or per-owner Python loop is involved.
    Different RNG draws provide different feasible lines; a supplied generator
    makes the result reproducible. Failure means no line with these sampled
    endpoints, not that no monotone or continuous trajectory exists.
    """
    if feasible.ndim!=3 or feasible.dtype!=torch.bool:
        raise ValueError('Expected boolean [owner,door angle,yaw] support')
    n,a,y=feasible.shape;device=feasible.device
    if a<1 or y<3 or max_batch<1 or yaw_deg.shape!=(y,):
        raise ValueError('Nonempty angle axis and uniform yaw grid required')
    if angles_deg.ndim==1:angles_deg=angles_deg[None].expand(n,-1)
    if angles_deg.shape!=(n,a) or lengths.shape!=(n,) or ((lengths<1)|(lengths>a)).any():
        raise ValueError('Bad angle axes or unpadded lengths')
    if not torch.isfinite(angles_deg).all() or not torch.isfinite(yaw_deg).all():
        raise ValueError('Finite axes required')
    step=yaw_deg[1]-yaw_deg[0]
    if step<=0 or not torch.allclose(yaw_deg[1:]-yaw_deg[:-1],step.expand(y-1)):
        raise ValueError('Yaw grid must be uniformly increasing')
    width=yaw_deg[-1]-yaw_deg[0]
    if width>360.:raise ValueError('Yaw grid cannot exceed one turn')
    circular=bool(torch.isclose(width,step.new_tensor(360.)))
    direction=torch.as_tensor(direction,device=device,dtype=angles_deg.dtype).expand(n)
    if not ((direction==1)|(direction==-1)).all():
        raise ValueError('Direction must be +1 or -1')
    if (angles_deg[:,1:]<angles_deg[:,:-1]).any():
        raise ValueError('Door-angle magnitudes must be ordered, with optional endpoint padding')
    # Merge -180/+180, retaining support from either representation.
    support=feasible[:,:,:-1].clone() if circular else feasible.clone()
    if circular:support[:,:,0]|=feasible[:,:,-1]
    m=support.shape[-1];batch=torch.arange(n,device=device);time=torch.arange(a,device=device)
    active=time[None]<lengths[:,None]
    eligible=(support.any(-1)|~active).all(-1)
    first=support[:,0]&eligible[:,None]
    last=support[batch,lengths-1]
    span=angles_deg[batch,lengths-1]-angles_deg[:,0]
    endpoints=first[:,:,None]&last[:,None,:]
    same=torch.eye(m,device=device,dtype=torch.bool)
    endpoints &= (span>0)[:,None,None]|same[None]
    if not circular:
        endpoints &= direction[:,None,None]*(yaw_deg[None,None,:]-yaw_deg[None,:,None])>=0
    owners,begin,end=torch.where(endpoints)
    order=torch.rand(len(owners),device=device,generator=generator).argsort()
    owners,begin,end=owners[order],begin[order],end[order]
    valid=torch.zeros(n,device=device,dtype=torch.bool)
    start=angles_deg.new_zeros(n);change=angles_deg.new_zeros(n)
    tested=torch.zeros(n,device=device,dtype=torch.long)
    query_batch=min(max_batch,max(32,16*n))
    for offset in range(0,len(owners),query_batch):
        if (valid|~eligible).all():break
        oi,bi,ei=owners[offset:offset+query_batch],begin[offset:offset+query_batch],end[offset:offset+query_batch]
        pending=~valid[oi];oi,bi,ei=oi[pending],bi[pending],ei[pending]
        if not len(oi):continue
        tested.index_add_(0,oi,torch.ones_like(oi))
        s=yaw_deg[bi]
        delta=(torch.remainder(direction[oi]*(yaw_deg[ei]-s),360.)*direction[oi] if circular else yaw_deg[ei]-s)
        fraction=(angles_deg[oi]-angles_deg[oi,:1])/span[oi,None].clamp_min(1e-12)
        psi=s[:,None]+delta[:,None]*fraction.clamp(0.,1.)
        lo,hi,weight=_yaw_brackets(psi,yaw_deg[0],step,m,circular=circular)
        lower=support[oi[:,None],time[None],lo]
        upper=support[oi[:,None],time[None],hi]
        fits=((lower&((weight<=1e-7)|upper))|~active[oi]).all(-1)
        # Preserve the first passing line of each owner in the random ordering.
        index=torch.arange(len(oi),device=device)
        earliest=torch.full((n,),len(oi),device=device,dtype=torch.long)
        earliest.scatter_reduce_(0,oi[fits],index[fits],reduce='amin')
        keep=fits&(index==earliest[oi]);dest=oi[keep]
        valid[dest]=True;start[dest]=s[keep];change[dest]=delta[keep]
    fraction=((angles_deg-angles_deg[:,:1])/span[:,None].clamp_min(1e-12)).clamp(0.,1.)
    psi=start[:,None]+change[:,None]*fraction
    lo,hi,weight=_yaw_brackets(psi,yaw_deg[0],step,m,circular=circular)
    # Map the merged periodic bin to an actually supported original column.
    if circular:
        lo=torch.where((lo==0)&~feasible[:,:,0]&feasible[:,:,-1],y-1,lo)
        hi=torch.where((hi==0)&~feasible[:,:,0]&feasible[:,:,-1],y-1,hi)
    nearest=torch.where(weight<=.5,lo,hi)
    return dict(valid=valid,yaw_deg=psi,start_yaw_deg=start,
        slope_deg_per_door_deg=torch.where(span>0,change/span.clamp_min(1e-12),0.),
        lower_indices=lo,upper_indices=hi,fractions=weight,indices=nearest,
        tested_lines=tested,requires_pose_recheck=True)


def _yaw_brackets(psi,origin,step,count,*,circular=True):
    coordinate=(torch.remainder(psi-origin,360.)/step if circular else ((psi-origin)/step).clamp(0,count-1))
    nearest=coordinate.round()
    coordinate=torch.where((coordinate-nearest).abs()<1e-7,nearest,coordinate)
    lower=coordinate.floor().long();weight=coordinate-lower
    return (lower%count,(lower+1)%count,weight) if circular else (lower.clamp_max(count-1),(lower+1).clamp_max(count-1),weight)
