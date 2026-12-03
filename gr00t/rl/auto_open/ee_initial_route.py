"""Task-directed grasp approach references with shared admitted boundaries."""
import torch
from gr00t.rl.robot_control.planning_geometry import _slerp,_quat_rotate
from .grasp_routes import retime_grasp_knots


def initial_grasp_route(start,start_q,end,end_q,initial,opened,closed,*,dt,capacity):
    """Hermite transit followed by a smooth, contact-plane capture segment.

    The wrist reaches the grasp orientation before capture. The final spatial
    tangent follows the grasp approach axis; the downward arch has zero slope
    at both ends. No alternative curves or collision decisions are made here.
    """
    if dt<=0 or capacity<2:
        raise ValueError('Positive timestep and at least two samples required')
    n=len(start)
    u=torch.linspace(0,1,65,device=start.device,dtype=start.dtype)[None].expand(n,-1)
    direction=_quat_rotate(end_q,start.new_tensor([1.,0.,0.]).expand(n,-1))
    normal=_quat_rotate(end_q,start.new_tensor([0.,0.,1.]).expand(n,-1))
    distance=(end-start).norm(dim=-1)
    tail=torch.minimum(distance*.5,torch.full_like(distance,.06))
    entry=end-tail[:,None]*direction
    f=(u/.65).clamp_max(1)
    delta=entry-start
    tangent=direction*torch.maximum(tail,delta.norm(dim=-1)*.5)[:,None]
    transit=((2*f**3-3*f**2+1)[...,None]*start[:,None]
        +(f**3-2*f**2+f)[...,None]*delta[:,None]
        +(-2*f**3+3*f**2)[...,None]*entry[:,None]
        +(f**3-f**2)[...,None]*tangent[:,None])
    c=((u-.65)/.35).clamp(0,1)
    capture=entry[:,None]+c[...,None]*(end-entry)[:,None]
    arch=torch.minimum(distance*.15,torch.full_like(distance,.012))
    capture-=arch[:,None,None]*torch.sin(torch.pi*c).square()[...,None]*normal[:,None]
    p=torch.where((u<=.65)[...,None],transit,capture)
    q=_slerp(start_q[:,None],end_q[:,None],f)
    p[:,0],p[:,-1]=start,end
    q[:,0],q[:,-1]=start_q,end_q
    return retime_grasp_knots(p,q,initial,opened,closed,dt=dt,capacity=capacity)


# Two task references, each with a central and symmetric handle-plane corridor.
# Prefixes retain complementary references before adding lateral alternatives.
# Four corridors x ten evaluations is the development-set Pareto choice;
# the two coordinated lateral variants remain available for offline comparison.
GRASP_ROUTE_CANDIDATE_COUNT = 4
GRASP_ROUTE_EVALUATIONS = 10
GRASP_ROUTE_FAMILIES = ((0, 0), (1, 0), (0, -1), (0, 1), (1, -1), (1, 1))


def initial_grasp_route_bank(start,start_q,end,end_q,initial,opened,closed,*,dt,capacity,candidate_count):
    """Batch task-aligned capture and coordinated transit corridors.

    Every candidate connects the same admitted boundary commands. Lateral
    offsets use the final TCP's handle-plane direction and shrink for short
    motions. Candidate construction and retiming are batched across owners.
    """
    if dt <= 0 or capacity < 2:
        raise ValueError('Positive timestep and at least two samples required')
    if not 1 <= candidate_count <= len(GRASP_ROUTE_FAMILIES):
        raise ValueError('Grasp route bank supports one to six task corridors')
    if candidate_count == 1:
        return tuple(value[:,None] for value in initial_grasp_route(
            start,start_q,end,end_q,initial,opened,closed,dt=dt,capacity=capacity))
    n=len(start);c=candidate_count
    family=start.new_tensor(GRASP_ROUTE_FAMILIES[:c])
    side=family[:,1]
    distance=(end-start).norm(dim=-1)
    offset=side[None]*torch.minimum(distance*.2,torch.full_like(distance,.06))[:,None]
    local_direction=torch.stack((torch.ones_like(offset),-offset*8,torch.zeros_like(offset)),-1)
    local_direction=local_direction/local_direction.norm(dim=-1,keepdim=True)
    direction=_quat_rotate(end_q[:,None],local_direction)
    lateral=_quat_rotate(end_q,start.new_tensor([0.,1.,0.]).expand(n,-1))
    normal=_quat_rotate(end_q,start.new_tensor([0.,0.,1.]).expand(n,-1))
    u=torch.linspace(0,1,65,device=start.device,dtype=start.dtype)[None,None]
    tail=torch.minimum(distance*.5,torch.full_like(distance,.06))
    entry=end[:,None]-tail[:,None,None]*direction
    f=(u/.65).clamp_max(1);delta=entry-start[:,None]
    tangent=direction*torch.maximum(tail[:,None],delta.norm(dim=-1)*.5)[...,None]
    transit=((2*f**3-3*f**2+1)[...,None]*start[:,None,None]
        +(f**3-2*f**2+f)[...,None]*delta[:,:,None]
        +(-2*f**3+3*f**2)[...,None]*entry[:,:,None]
        +(f**3-f**2)[...,None]*tangent[:,:,None])
    transit+=torch.sin(torch.pi*f).square()[...,None]*offset[:,:,None,None]*lateral[:,None,None]
    capture=((u-.65)/.35).clamp(0,1)
    arch=torch.minimum(distance*.15,torch.full_like(distance,.012))
    capturep=entry[:,:,None]+capture[...,None]*(end[:,None,None]-entry[:,:,None])
    capturep-=arch[:,None,None,None]*torch.sin(torch.pi*capture).square()[...,None]*normal[:,None,None]
    aligned=torch.where((u<=.65)[...,None],transit,capturep)
    chord=start[:,None,None]+u[...,None]*(end-start)[:,None,None]
    chord=chord+torch.sin(torch.pi*u).square()[...,None]*offset[:,:,None,None]*lateral[:,None,None]
    p=torch.where((family[:,0]==0)[None,:,None,None],aligned,chord)
    turn=torch.where((family[:,0]==0)[None,:,None],f,u).expand(n,c,-1)
    q=_slerp(start_q[:,None,None],end_q[:,None,None],turn)
    p[:,:,0],p[:,:,-1]=start[:,None],end[:,None]
    q[:,:,0],q[:,:,-1]=start_q[:,None],end_q[:,None]
    def repeat(value):return value[:,None].expand(n,c).reshape(-1)
    values=retime_grasp_knots(p.flatten(0,1),q.flatten(0,1),repeat(initial),repeat(opened),repeat(closed),dt=dt,capacity=capacity)
    return tuple(value.reshape(n,c,*value.shape[1:]) for value in values)
