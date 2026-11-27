from types import SimpleNamespace
import torch
from gr00t.rl.robot_control.rigid_link_proposal import rigid_link_proxy


def fixture():
    generator=torch.Generator().manual_seed(831)
    q,_=torch.linalg.qr(torch.randn(6,3,3,generator=generator,dtype=torch.float64))
    return SimpleNamespace(half=torch.rand(6,3,generator=generator,dtype=torch.float64)*.1+.01,
        local_center=torch.randn(6,3,generator=generator,dtype=torch.float64)*.15,
        local_axes=q,body_indices=torch.tensor([0,0,0,2,2,4]),nonfoot=torch.tensor([True,True,True,True,True,False]))


def corners(model):
    signs=model.half.new_tensor([[x,y,z] for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    return model.local_center[:,None]+torch.einsum('bij,bkj->bki',model.local_axes,signs[None]*model.half[:,None])


def test_rigid_enclosure_and_no_mutation_of_verification_model():
    model=fixture();before={name:getattr(model,name).clone() for name in ('half','local_center','local_axes','body_indices','nonfoot')}
    proxy=rigid_link_proxy(model)
    assert len(proxy.half)==3
    assert proxy.body_indices.tolist()==[0,2,4]
    assert proxy.nonfoot.tolist()==[True,True,False]
    for name,value in before.items():assert torch.equal(getattr(model,name),value)
    index=torch.searchsorted(proxy.body_indices,model.body_indices)
    assert ((corners(model)-proxy.local_center[index,None]).abs()<=proxy.half[index,None]+1e-12).all()
    assert rigid_link_proxy(model) is proxy


def test_enclosure_after_arbitrary_joint_rigid_transforms():
    model=fixture();proxy=rigid_link_proxy(model)
    generator=torch.Generator().manual_seed(54)
    rotations,_=torch.linalg.qr(torch.randn(12,5,3,3,generator=generator,dtype=torch.float64))
    translations=torch.randn(12,5,3,generator=generator,dtype=torch.float64)
    world=torch.einsum('nbij,bkj->nbki',rotations[:,model.body_indices],corners(model))+translations[:,model.body_indices,None]
    index=torch.searchsorted(proxy.body_indices,model.body_indices)
    centers=torch.einsum('nbij,bj->nbi',rotations[:,model.body_indices],proxy.local_center[index])+translations[:,model.body_indices]
    local=torch.einsum('nbji,nbkj->nbki',rotations[:,model.body_indices],world-centers[:,:,None])
    assert (local.abs()<=proxy.half[index][None,:,None]+1e-12).all()
