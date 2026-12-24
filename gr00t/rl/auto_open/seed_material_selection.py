"""Early material witnesses for shared Cartesian lattice initialization.

A subset may only prove an existing traversal, never prove a candidate safe.
Every selected candidate still passes the original whole-point material test.
The original score, geometry and acceptance predicates are unchanged.
"""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate


@torch.no_grad()
def material_probe_rejections(model,lever,rows,prefix_p,prefix_a,start_q):
    n,count,modes,width=prefix_a.shape
    device=prefix_p.device
    owner=torch.arange(n,device=device)[:,None,None].expand(n,count,modes).reshape(-1)
    flat_p=prefix_p.reshape(-1,width,3)
    flat_a=prefix_a.reshape(-1,width)
    flat_q=start_q[owner,None].expand(-1,width,-1)
    lengths=torch.full_like(owner,width)
    world=lever.pose[rows,None,:3]+rotate(lever.pose[rows,None,3:7],lever.points[rows])
    # These are existing material points, not a different collision model.
    # Positive subset evidence is a sufficient rejection by the original
    # guard. Survivors remain unknown until the full original check below.
    probe_count=32
    ids=(torch.arange(probe_count,device=device)[None]
         *(lever.length[rows,None].long()-1).clamp_min(0))//(probe_count-1)
    probe_world=world[owner[:,None],ids[owner]]
    probe_mask=lever.mask[rows][owner[:,None],ids[owner]]
    cheap=model.jaw_transit_geometry.counts(probe_world,probe_mask,flat_p,
        flat_q,model.moving_pose(flat_a),lengths,model.jaw_transit_pivot)
    return cheap.sum(-1).reshape(n,count,modes)>0
