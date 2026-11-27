"""Conservative rigid-link OBB proposal model; final checks use original CAD."""
import copy
import torch


def rigid_link_proxy(model):
    cached=getattr(model,'_rigid_link_proposal',None)
    if cached is not None:return cached
    signs=model.half.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    corners=model.local_center[:,None]+torch.einsum('bij,bkj->bki',model.local_axes,signs[None]*model.half[:,None])
    centers=[];halves=[];owners=[];nonfoot=[]
    for owner in torch.unique(model.body_indices,sorted=True):
        selected=model.body_indices==owner;cloud=corners[selected].reshape(-1,3)
        low,high=cloud.amin(0),cloud.amax(0)
        centers.append((low+high)/2);halves.append((high-low)/2);owners.append(owner);nonfoot.append(model.nonfoot[selected].all())
    result=copy.copy(model)
    result.local_center=torch.stack(centers);result.half=torch.stack(halves)
    result.local_axes=torch.eye(3,device=model.half.device,dtype=model.half.dtype).expand(len(owners),-1,-1).clone()
    result.body_indices=torch.stack(owners);result.nonfoot=torch.stack(nonfoot)
    # Prove enclosure of every source collider in its own rigid body.
    idx=torch.searchsorted(result.body_indices,model.body_indices)
    assert bool(((corners-result.local_center[idx,None]).abs()<=result.half[idx,None]+1e-9).all())
    model._rigid_link_proposal=result
    return result
