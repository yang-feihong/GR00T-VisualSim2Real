"""Batched geometric initialization of the shared fixed-endpoint search.

Candidates are geometry/IK probes, not independently optimized trajectories.
No candidate prescribes the optimizer's release height, aperture, or duration.
"""
import torch
from .gripper_soft_region import GripperObjectSoftRegions,MAX_RED_QUERY_CELLS
from .gripper_soft_objective import distance_penalty
from .grasp_kinematics import endpoint_inverse


def field_values(field,p,q,a,owner):
    # Only identical complete requests are merged, without rounding. Geometry,
    # aperture atlas, object identities and all lattice samples are unchanged.
    shape=a.shape;p=p.reshape(-1,3);q=q.reshape(-1,4);a=a.reshape(-1)
    owner=owner.reshape(-1)
    packed=torch.cat((p,q,a[:,None],owner[:,None].to(p)),-1)
    unique,inverse=torch.unique(packed,dim=0,return_inverse=True)
    values=[]
    block=max(1,min(2048,MAX_RED_QUERY_CELLS//field.cover.points.shape[-2]))
    for begin in range(0,len(unique),block):
        request=unique[begin:begin+block]
        values.append(field.select(request[:,8].long()).distance(
            request[:,:3,None].transpose(1,2),request[:,3:7,None].transpose(1,2),
            request[:,7:8])[:,0].to(p))
    values=torch.cat(values)[inverse]
    return values.reshape(*shape,*values.shape[1:])


def object_penalty(gap,aperture):
    value=distance_penalty(gap)
    return value.sum(-1) if gap.ndim>aperture.ndim else value


@torch.no_grad()
def initialize_route(model,scene,lever,rows,start,start_q,end,end_q,initial,opened,closed,
                     roots,joints,limits):
    first_ok,first=endpoint_inverse(start,start_q,roots,joints,limits)
    end_ok,last=endpoint_inverse(end,end_q,roots,first,limits)
    field=GripperObjectSoftRegions(model,scene,rows,None,lever=lever)
    from .ee_route_beam import lattice_seed
    p,q,a,witness,fraction,metrics=lattice_seed(field,model,lever,rows,start,start_q,end,end_q,
        initial,opened,closed,roots,first,last,limits)
    metrics.update(start_ik=first_ok,end_ik=end_ok)
    return p,q,a,witness,first,fraction,metrics
