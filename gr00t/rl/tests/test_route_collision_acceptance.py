"""The same endpoint rule applies to red/body and every external object."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_external_objects_body_red_and_panel_prefix(monkeypatch,device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open import route_collision_acceptance as mod
    n,width=2,15
    p=torch.zeros(n,width,3,device=device);q=torch.zeros(n,width,4,device=device);q[...,0]=1
    a=torch.zeros(n,width,device=device);length=torch.tensor([13,15],device=device)
    rows=torch.tensor([7,2],device=device)
    class Body:
        def __init__(self,scene,*args):self.scene=scene
        def clear_at_margin(self,*args,query_mask,**kwargs):
            assert args[2]==0.
            return ~self.scene.body
    class Red:
        def __init__(self,touch):self.touch=touch
        def distance(self,*args):return torch.where(self.touch,-.001,.01)
    monkeypatch.setattr(mod,'GripperTransitGeometry',Body)
    body=torch.zeros(n,width,device=device,dtype=torch.bool)
    red=body.clone();body[0,:2]=True;red[0,3]=True
    # Object zero: a red recontact cannot inherit a different body's prefix.
    # Object one (panel): long prefix is legal only with the explicit mask.
    panel=body.clone();panel[:]=False;panel[1,:12]=True
    prepared=[(8,NS(body=body),Red(red)),(4,NS(body=panel),Red(panel&False))]
    args=(None,None,None,rows,p,q,a,length,.2)
    assert mod.collision_counts(*args,prepared=prepared).tolist()==[1,7]
    assert mod.collision_counts(*args,prepared=prepared,panel_index=4,
                               release_handoff=torch.tensor([0,10],device=device)).tolist()==[1,1]
    assert mod.collision_counts(*args,prepared=prepared,panel_index=4,
                               release_handoff=torch.tensor([0,11],device=device)).tolist()==[1,0]
