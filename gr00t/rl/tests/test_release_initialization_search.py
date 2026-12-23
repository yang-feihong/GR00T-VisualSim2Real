"""Release direction must follow geometry, including a mirrored obstacle."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_release_probe_can_choose_up_or_down_without_a_direction_rule(monkeypatch,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open import ee_route_initialization as mod,ee_route_lattice as lattice,red_handle_acceptance
    n=2;rows=torch.arange(n,device=device)
    start=torch.tensor([[0.,0.,1.]]*n,device=device,dtype=torch.float64)
    end=start.clone();end[:,0]=.15
    q=start.new_tensor([1.,0.,0.,0.]).expand(n,-1)
    joints=start.new_zeros(n,6);roots=start.new_zeros(n,13)
    class Field:
        def __init__(self,model,scene,rows,*args,**kwargs):
            self.rows=rows;self.cover=NS(points=start.new_zeros(1,1,3));self.target_object=0
        def select(self,owners):return Field(None,None,self.rows[owners])
        def distance(self,p,q,a):
            sign=torch.where(self.rows==0,1.,-1.)[:,None]
            return torch.maximum((p[...,2]-1)*sign-.01+(-a)*.01,p[...,0]-.02)[...,None]
    monkeypatch.setattr(mod,'GripperObjectSoftRegions',Field)
    monkeypatch.setattr(red_handle_acceptance,'target_region',lambda *args:NS(scene=None))
    monkeypatch.setattr(mod,'endpoint_inverse',lambda p,q,r,j,l:(torch.ones(len(p),device=device,dtype=torch.bool),j.clone()))
    monkeypatch.setattr(lattice,'endpoint_inverse',mod.endpoint_inverse)
    def fk(roots,first,last,p0,q0,p1,q1):
        u=torch.linspace(0,1,65,device=device,dtype=start.dtype)[None,:,None]
        return torch.lerp(p0[:,None],p1[:,None],u),q0[:,None].expand(-1,65,-1),first[:,None].expand(-1,65,-1)
    monkeypatch.setattr(mod,'fk_curve',fk)
    corners=start.new_tensor([[x,y,z]for x in [-.03,.03]for y in [-.03,.03]for z in [-.03,.03]])
    model=NS(fixed_box_corners=corners[None],moving_box_corners=corners[None],pivot=start.new_zeros(3))
    p,qq,a,witness,first,phase,metrics=mod.initialize_route(model,None,None,rows,start,q,end,q,
        start.new_zeros(n),start.new_full((n,),-1.),start.new_zeros(n),roots,joints,
        start.new_tensor([[-3.,3.]]*6),release=True)
    assert metrics['release_z_probe_m'][0]>0
    assert metrics['release_z_probe_m'][1]<0
    torch.testing.assert_close(metrics['release_z_probe_m'][0],-metrics['release_z_probe_m'][1])
    assert ((phase>0)&(phase<1)).all()
    assert torch.equal(p[:,0],start) and torch.equal(p[:,-1],end)
    from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
    assert closure_is_monotone(a,torch.full((n,),65,device=device)).all()
