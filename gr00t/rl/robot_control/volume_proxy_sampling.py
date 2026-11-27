"""Packed OBB volume samples with an explicit Euclidean covering radius."""
import math
import torch


def box_volume_samples(half,spacing):
    if spacing<=0:raise ValueError('spacing must be positive')
    points=[];owners=[];radii=[]
    # Fixed robot geometry, independent of environment or episode identities.
    for index,extent in enumerate(half.detach().cpu().tolist()):
        count=[max(2,math.ceil(2*h/spacing)+1) if h>0 else 1 for h in extent]
        axes=[torch.linspace(-h,h,n,device=half.device,dtype=half.dtype) for h,n in zip(extent,count)]
        p=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        points.append(p);owners.append(torch.full((len(p),),index,device=half.device,dtype=torch.long))
        radii.append(math.sqrt(sum((h/(n-1) if n>1 else 0)**2 for h,n in zip(extent,count))))
    return torch.cat(points),torch.cat(owners),half.new_tensor(radii)
