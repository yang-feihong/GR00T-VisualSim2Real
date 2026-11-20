"""Continuous bounded axial coordinate selection, with GPU-parallel joint IK."""
from functools import lru_cache
import torch

@lru_cache(maxsize=1)
def robot_reach_bound():
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors
    return sum(float(v.norm()) for v in _arm_offset_tensors(torch.float64,'cpu'))

def intersect_reach_domain(zero,retreat,lower,upper,roots):
    """Triangle inequality sphere is a necessary bound, never an IK certificate."""
    offset=zero-roots[:,None,:3]
    a=retreat.square().sum(-1)
    b=-(offset*retreat).sum(-1)
    c=offset.square().sum(-1)-robot_reach_bound()**2
    discr=b.square()-a*c
    radius=discr.clamp_min(0).sqrt()
    lo=torch.maximum(lower,(-b-radius)/a.clamp_min(1e-12))
    hi=torch.minimum(upper,(-b+radius)/a.clamp_min(1e-12))
    valid=(discr>=0)&(a>1e-12)&torch.isfinite(lo)&torch.isfinite(hi)&(lo<=hi)
    return lo,hi,valid

def solve_axial_coordinates(zero,retreat,orientations,lower,upper,valid,state,limits):
    """One solve per tuple. r and the six joints are optimized together.

    No global-optimum claim: nonlinear IK follows the current joint-seed branch.
    Return the bounded stationary coordinate and explicit pose residuals.
    """
    if not zero.is_cuda:raise ValueError('Continuous axial IK requires CUDA')
    import warp as wp
    from gr00t.rl.robot_control.axial_pose_kernel import axial_inverse_kernel
    n,c=valid.shape
    ids=torch.where(valid.flatten())[0];owner=ids//c
    axial=lower.clone();joints=zero.new_full((n*c,6),torch.nan)
    errors=zero.new_full((n*c,2),torch.inf);iterations=torch.zeros(n*c,device=zero.device,dtype=torch.int32)
    if len(ids):
        data=[v.double().contiguous() for v in (zero.flatten(0,1)[ids],retreat.flatten(0,1)[ids],orientations.flatten(0,1)[ids],state['root_states'][owner],state['arm_joint_positions'][owner],limits[None].expand(len(ids),-1,-1),torch.stack((lower.flatten()[ids],upper.flatten()[ids]),-1))]
        r=zero.new_empty(len(ids));q=zero.new_empty(len(ids),6);e=zero.new_empty(len(ids),2);it=torch.empty(len(ids),device=zero.device,dtype=torch.int32)
        wp.launch(axial_inverse_kernel,dim=len(ids),inputs=[*[wp.from_torch(v) for v in data],wp.from_torch(r),wp.from_torch(q),wp.from_torch(e),wp.from_torch(it)],stream=wp.stream_from_torch(torch.cuda.current_stream(zero.device)))
        axial.flatten()[ids]=r;joints[ids]=q;errors[ids]=e;iterations[ids]=it
    return axial,dict(pregrasp_axial_joint_solution=joints.reshape(n,c,6),pregrasp_axial_pose_residuals=errors.reshape(n,c,2),pregrasp_axial_solver_iterations=iterations.reshape(n,c))
