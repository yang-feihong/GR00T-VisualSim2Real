"""Analytic projection of affine placement domains, batched on the input device.

These boundary intersections construct a coordinate interval. They are not
sampled grasp poses, IK seeds, or samples of the axial coordinate.
"""
import torch


def project_affine_y_interval(zero, y_vector, retreat, roots, normals, bounds,
                              radius, input_valid):
    """Project a 2D linear/elliptic necessary domain onto the base-y axis.

    p(y,r)=zero+y*y_vector-r*retreat; normals@[y,r]>=bounds.
    The reach ball induces an ellipse. Its y support points, intersections with
    constraint lines, and pairs of lines exhaust the extrema of this convex set.
    Actual IK and obstacle/path feasibility are checked by the normal planner.
    """
    basis=torch.stack((y_vector,-retreat),-1)
    gram=basis.transpose(-1,-2)@basis
    determinant=gram[...,0,0]*gram[...,1,1]-gram[...,0,1].square()
    safe=torch.where(determinant>1e-12,determinant,torch.ones_like(determinant))
    inverse=torch.stack((torch.stack((gram[...,1,1],-gram[...,0,1]),-1),
                         torch.stack((-gram[...,1,0],gram[...,0,0]),-1)),-2)/safe[...,None,None]
    offset=zero-roots[:,None,:3]
    center=-(inverse@(basis.transpose(-1,-2)@offset[...,None]))[...,0]
    residual=offset+(basis@center[...,None])[...,0]
    radius_squared=radius*radius-residual.square().sum(-1)
    core=input_valid&(determinant>1e-12)&torch.isfinite(center).all(-1)&(radius_squared>=-1e-10)
    radius_squared=radius_squared.clamp_min(0)
    support=inverse[...,0]/inverse[...,0,0].clamp_min(1e-20).sqrt()[...,None]
    support=support*radius_squared.sqrt()[...,None]
    points=[center[...,None,:],(center+support)[...,None,:],(center-support)[...,None,:]]
    masks=[core[...,None]]*3
    inv_normal=torch.einsum('...ij,...kj->...ki',inverse,normals)
    metric=(normals*inv_normal).sum(-1)
    normal_norm=normals.norm(dim=-1)
    line_safe=metric.clamp_min(1e-20)
    displacement=bounds-(normals*center[...,None,:]).sum(-1)
    foot=center[...,None,:]+inv_normal*(displacement/line_safe)[...,None]
    remainder=radius_squared[...,None]-displacement.square()/line_safe
    tangent=torch.stack((-normals[...,1],normals[...,0]),-1)/normal_norm.clamp_min(1e-20)[...,None]
    tangent_metric=torch.einsum('...ki,...ij,...kj->...k',tangent,gram,tangent)
    step=(remainder.clamp_min(0)/tangent_metric.clamp_min(1e-20)).sqrt()
    line_valid=core[...,None]&(normal_norm>1e-12)&(metric>1e-14)&(remainder>=-1e-10)
    points.extend((foot+tangent*step[...,None],foot-tangent*step[...,None]))
    masks.extend((line_valid,line_valid))
    first,second=torch.triu_indices(len(bounds[0,0]),len(bounds[0,0]),offset=1,device=zero.device)
    a,b=normals[...,first,:],normals[...,second,:]
    aa,bb=bounds[...,first],bounds[...,second]
    det=a[...,0]*b[...,1]-a[...,1]*b[...,0]
    divisor=torch.where(det.abs()>1e-12,det,torch.ones_like(det))
    crossing=torch.stack(((aa*b[...,1]-a[...,1]*bb)/divisor,
                          (a[...,0]*bb-aa*b[...,0])/divisor),-1)
    points.append(crossing);masks.append(core[...,None]&(det.abs()>1e-12))
    vertices=torch.cat(points,-2);valid=torch.cat(masks,-1)&torch.isfinite(vertices).all(-1)
    linear=torch.einsum('...pi,...ki->...pk',vertices,normals)
    valid&=(linear>=bounds[...,None,:]-5e-9).all(-1)
    physical=offset[...,None,:]+torch.einsum('...di,...pi->...pd',basis,vertices)
    valid&=physical.norm(dim=-1)<=radius+5e-9
    lower=vertices[...,0].masked_fill(~valid,torch.inf).amin(-1)
    upper=vertices[...,0].masked_fill(~valid,-torch.inf).amax(-1)
    return lower,upper,valid.any(-1)


def sample_y_interval(lower,upper,index):
    """Five deterministic interval nodes, keeping zero whenever admissible.

    Across zero, each half interval is uniform. In a one-sided interval the
    five nodes are uniformly spaced and ordered from the closest-to-zero end;
    smaller index rank explores the nearer part first. No existing point is
    moved or clipped into the interval.
    """
    t=index[None].expand_as(lower)
    crosses=(lower<0)&(upper>0)
    two_sided=torch.where(t<0,-t*lower,t*upper)
    integer=torch.round(t*2).long()
    order=torch.where(integer<0,-2*integer-1,2*integer).to(lower.dtype)/4
    anchor=torch.where(lower>=0,lower,upper)
    far=torch.where(lower>=0,upper,lower)
    one_sided=anchor+(far-anchor)*order
    values=torch.where(crosses,two_sided,one_sided)
    unique=(upper-lower>1e-9)|(integer==0)
    return values,unique
