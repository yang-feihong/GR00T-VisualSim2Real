"""Soft clearance penalties inside the original route iteration budget.

These updates propose configurations. Original environment, penetration and IK
checks still certify the final command-rate plan. No extra stencil or probes.
"""
import torch
from gr00t.rl.auto_open.gripper_wall_clearance import NON_INNER_CLEARANCE_M
from gr00t.rl.auto_open.joint_grasp import rotate


def wall_penalty(gap):
    """Quadratic approach cost; never an endpoint/path acceptance predicate."""
    return .5*(NON_INNER_CLEARANCE_M-gap).clamp_min(0.).square()


def linearized_wall_after_fixed_step(q, fixed_normal, fixed_gap, gap, gradient, displacement):
    """Update the existing field model after the fixed-jaw correction.

    A subsequent 15mm wall step must not undo fixed-jaw clearance. Project
    inward ascent onto the contact tangent whenever that step could consume
    the remaining 1mm clearance. No new collision samples are required.
    """
    fixed_ascent=-rotate(q,fixed_normal)
    gap=gap+(gradient*displacement).sum(-1)
    remaining=fixed_gap+(fixed_ascent*displacement).sum(-1)
    inward=(gradient*fixed_ascent).sum(-1)
    remove=torch.where((remaining<.016)&(inward<0.),
        inward/fixed_ascent.square().sum(-1).clamp_min(1.e-8),torch.zeros_like(inward))
    return gap,gradient-remove[...,None]*fixed_ascent


def _single_open_close(a, initial, opened, closed):
    a=torch.maximum(opened[:,None],torch.minimum(a,closed[:,None]))
    peak=a.argmin(-1)
    forward=a.cummin(-1).values
    backward=a.flip(-1).cummin(-1).values.flip(-1)
    times=torch.arange(a.shape[1],device=a.device)[None]
    a=torch.where(times<=peak[:,None],forward,backward)
    a[:,0]=initial;a[:,-1]=closed
    return a


def wall_knot_step(points, angles, gap, gradient, aperture_gradient, opened, closed):
    """One simultaneous position/aperture update from existing distance queries.

    The rotational coordinate uses the physical jaw's 6cm lever scale. Smooth
    local translations, retain endpoints, and preserve one open/close cycle.
    """
    deficit=(NON_INNER_CLEARANCE_M-gap).clamp_min(0.)
    deficit[:,0]=0.;deficit[:,-1]=0.
    scale=.06
    denominator=gradient.square().sum(-1)+(aperture_gradient/scale).square()
    # Minimize a local quadratic penalty plus finite motion regularization;
    # residual overlap is allowed, rather than projected to a hard boundary.
    gain=deficit/(1.+denominator)
    update=gradient*gain[...,None]
    update*= (.015/update.norm(dim=-1).clamp_min(.015))[...,None]
    update[:,1:-1]=(update[:,:-2]+2*update[:,1:-1]+update[:,2:])/4
    update[:,0]=0.;update[:,-1]=0.
    aperture=(gain*aperture_gradient/(scale*scale)).clamp(-.12,.12)
    aperture[:,0]=0.;aperture[:,-1]=0.
    result=_single_open_close(angles+aperture,angles[:,0],opened,closed)
    return points+update,result
