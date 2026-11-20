"""Robot-only horizontal grasp candidates; no handle collision shape input."""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

LATERAL_HALF_WINDOW_M = .010
ROOT_RESERVE_M = .020
FREE_END_RESERVE_M = .010
PITCH_CANDIDATES_DEG = (0., 5., 10., 15., 20.)
LATERAL_ENDPOINT_LEVELS = (.5, .25, .75, .01, .99, .375, .625)
GRASP_CANDIDATE_COUNT = len(LATERAL_ENDPOINT_LEVELS)


def robot_capture_candidates(model, uniform, free_sign=1.):
    """Propose TCP-to-grasp offsets using two horizontal degrees of freedom.

    The first proposal is the nominal clamp midpoint. Other proposals vary
    depth inside the fixed inner pad and lateral position inside the existing
    endpoint window. Height is unchanged; closure is never an IK dimension.
    """
    fixed=model.fixed_triangles.reshape(-1,3).double()
    zero=fixed.new_zeros(1)
    moving=_quat_rotate(model.moving_pose(zero)[:,None],
        model.moving_triangles.reshape(-1,3).double()[None])[0]+model.pivot
    separation=moving.mean(0)-fixed.mean(0)
    separation=separation/separation.norm().clamp_min(1e-12)
    fp=fixed@separation;mp=moving@separation
    inner=fixed[fp>=torch.quantile(fp,.85)]
    other=moving[mp<=torch.quantile(mp,.15)]
    nominal=(inner.mean(0)+other.mean(0))/2
    jaw_y=torch.cat((fixed[:,1],model.moving_triangles[...,1].reshape(-1)+model.pivot[1]))
    # Same root/free-end asymmetry as lateral_endpoint_offsets; handle length
    # cancels from the centre, so this needs no section or shape information.
    nominal[1]=(jaw_y.amin()+jaw_y.amax())/2-free_sign*(ROOT_RESERVE_M-FREE_END_RESERVE_M)/2
    offsets=nominal[None].expand(len(uniform),-1).clone()
    offsets[:,0]=torch.lerp(inner[:,0].amin(),inner[:,0].amax(),uniform[:,0])
    offsets[:,1]+=((uniform[:,1]*2)-1)*LATERAL_HALF_WINDOW_M
    offsets[0]=nominal
    return offsets
