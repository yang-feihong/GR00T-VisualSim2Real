"""Shared grasp/retract soft costs; no collision admission predicates."""
from copy import copy
import torch
def trajectory_soft_cost(values,lengths,dt=.02):
    """Time exposure without duration dilution or endpoint subtraction.

    Every fixed endpoint contributes the same dt-weighted value regardless
    of path length. Longer paths cannot dilute an existing incursion.
    """
    active=torch.arange(values.shape[-1],device=values.device)[None]<lengths[:,None]
    return torch.where(active,values,0.).sum(-1)*dt


CLEARANCE_M=.020
INTRUSION_WEIGHT=100.
SOFT_OBJECTIVE_SCALE=1500.
EXECUTION_TIME_WEIGHT=.03
IK_WEIGHT=20.


def clearance_penalty(gaps):
    """The same two-centimetre clearance band for bodies and exterior cells."""
    return (CLEARANCE_M-gaps).clamp_min(0).square()


def distance_penalty(gaps):
    """Contact exposure first; depth never scores or admits a candidate.

    The zero-valued straight-through term supplies a separation direction in
    occupied cells. Its forward value is exactly zero for every depth, so it
    cannot reward shallow penetration, penalize deep penetration differently,
    or change the contact-time comparison.
    """
    contact=gaps<=0
    outside=clearance_penalty(gaps.clamp_min(0))
    escape=torch.where(contact,-INTRUSION_WEIGHT*CLEARANCE_M*(gaps-gaps.detach()),0.)
    return INTRUSION_WEIGHT*contact.to(gaps)+outside+escape


def union_distance(body_gaps, red_gap):
    """Lower envelope BEFORE applying a penalty, never a sum of costs.

    Outside the components this is the distance-to-union reduction. Negative
    values retain the existing component signed-field approximation; they are
    not an exact Euclidean signed distance to a Boolean-union boundary.
    """
    return torch.minimum(body_gaps.amin(-1),red_gap)


def published_body_gaps(model,lever,rows,p,q,a,length):
    solid=copy(model);solid.fixed=getattr(model,'withdrawal_fixed',model.fixed)
    active=torch.arange(p.shape[1],device=p.device)[None]<length[:,None]
    owner,sample=torch.where(active)
    fg,mg,*_=lever.gaps(rows[owner],solid,p[owner,sample],q[owner,sample],a[owner,sample],maximum_distance=.08)
    gaps=p.new_full((*p.shape[:2],2),torch.inf)
    gaps[owner,sample]=torch.stack((fg,mg),-1).to(gaps)
    return gaps


def published_soft_cost(soft,model,lever,p,q,a,length,dt=.02):
    """One distance field and one penalty on actual published samples."""
    gap=union_distance(published_body_gaps(model,lever,soft.rows,p,q,a,length),
                       soft.distance(p,q,a))
    return trajectory_soft_cost(distance_penalty(gap),length,dt)
