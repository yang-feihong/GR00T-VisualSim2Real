"""Direct existing handle-surface checks retain all per-sample contact gates."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open import joint_grasp as grasp

def test_queries_all_requested_original_samples_without_capsule_prefilter(monkeypatch):
    monkeypatch.setattr(grasp,'original_hand_scene',lambda model,scene:scene)
    monkeypatch.setattr(grasp,'world_boxes',lambda model,p,q,a:p[...,None,None,:].expand(*p.shape[:-1],1,8,3))
    model=SimpleNamespace(distances=lambda *a:pytest.fail('Capsule-axis prefilter must not run'))
    p=torch.zeros(2,3,3,dtype=torch.float64);p[1,0,0]=.6
    q=torch.zeros(2,3,4,dtype=torch.float64);q[...,0]=1.
    angle=torch.arange(6,dtype=torch.float64).reshape(2,3)*.1
    rows=torch.tensor([4,2]);calls=[]
    class Lever:
        def gaps(self,owner,hand,position,orientation,aperture,**kwargs):
            calls.append((owner.clone(),position.clone(),orientation.clone(),aperture.clone(),kwargs))
            fg=p.new_tensor([.003,-.001,-.0002,.003,.0008,.003]);mg=p.new_tensor([.003,.003,.003,.003,.003,-.0006])
            fn=p.new_zeros((6,3));fn[:,0]=p.new_tensor([1.,0.,0.,1.,.9,0.])
            mn=p.new_zeros((6,3));mn[0,0]=1.
            return fg,mg,fn,mn
    scene=SimpleNamespace(clear=lambda owner,corners,margin:(corners[...,0].mean(-1)<.5))
    valid,checks=grasp._trajectory_geometry_chunk(model,scene,rows,p,q,angle,p[:,0],p[:,0],torch.ones(2),torch.ones(2),lever=Lever())
    assert valid.tolist()==[[True,False,True],[False,True,False]]
    owner,position,orientation,aperture,kw=calls[0]
    assert owner.tolist()==[4,4,4,2,2,2]
    assert torch.equal(position,p.reshape(-1,3))and torch.equal(orientation,q.reshape(-1,4))and torch.equal(aperture,angle.reshape(-1))
    assert kw=={'maximum_distance':.003}
    assert checks['fixed_gap'].shape==(2,3)and checks['moving_normal'].shape==(2,3,3)
