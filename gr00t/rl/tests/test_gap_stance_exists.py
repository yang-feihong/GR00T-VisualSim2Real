from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from gr00t.rl.auto_open import gap_stance_exists as lazy
from gr00t.rl.auto_open.gap_stance_reachability import fixed_height_depth_width_suffix,evaluate_angle_field as exhaustive_angle


def test_random_existential_certificates_preserve_all_suffix_decisions():
    torch.manual_seed(7)
    for p in (.05,.4,.8,1.):
        truth=torch.rand(120,3,3,2,6)<p
        body=torch.rand(120,3)>.1
        calls=[]
        def fake(reference,points,angles,*args,**kwargs):
            wi=int(kwargs['width_m'])-1;di=int(kwargs['insertion_depth_m'])-1;hi=int(args[-1][0])-1
            rows=torch.tensor(np.asarray(points)[:,0],dtype=torch.long)
            f=truth[rows,wi,hi:hi+len(args[-1]),di].clone();known=torch.zeros_like(f);active=torch.ones(f.shape[:2],dtype=torch.bool)
            for ai in range(5,-1,-1):
                known[:,:,ai]=active;f[:,:,ai] &= active;active &= f[:,:,ai]
            calls.append((len(rows),len(args[-1])))
            return dict(angle_has_yaw=f,angle_evaluated=known,witness_yaw_index=torch.where(f,0,-1),valid_by_start_angle=f.flip(-1).int().cumprod(-1).bool().flip(-1).any(1))
        base=SimpleNamespace(body_stance_clear=lambda reference,points,model,limits,**kw:body[:,int(kw['width_m'])-1],evaluate_angle_field=None,evaluate=fake)
        out=lazy.evaluate(base,{"tangent_sign":1.},np.c_[np.arange(120),np.zeros((120,2))],range(6),None,None,None,torch.zeros(6,2),[1,2,3],[1,2,3],[1,2],None)
        full=fixed_height_depth_width_suffix(truth)['valid_by_start_angle']&body.all(1)[:,None]
        assert torch.equal(out['valid_by_start_angle'],full)
        lazy.validate_certificates({k:v.numpy() for k,v in out.items()})
        if p==1.:assert sum(n for n,h in calls)==int(body.all(1).sum())*3  # One pair per width.


def test_unknown_values_cannot_be_reported_as_a_rejection():
    shape=(1,2,2,2,3)
    d=dict(angle_has_yaw=np.zeros(shape,bool),angle_evaluated=np.zeros(shape,bool),body_clear_by_width=np.ones((1,2),bool),valid_by_start_angle=np.zeros((1,3),bool))
    with pytest.raises(ValueError,match='Unknown'):lazy.validate_certificates(d)
    d['angle_evaluated'][:,0,:,:,-1]=True
    lazy.validate_certificates(d)  # Every pair fails at the last angle in width0.

@dataclass
class Inverse:
    position_error:torch.Tensor
    orientation_error:torch.Tensor
    arm_joint_positions:torch.Tensor

@pytest.mark.parametrize('chunk',[1,3,12])
def test_yaw_short_circuit_matches_exhaustive_with_geometry_and_failed_angles(chunk):
    def inverse(p,q,**kwargs):
        fits=(q[:,3]>.3)&(p[:,1]<.1)&(p[:,2]<1.05)
        error=torch.zeros_like(p);error[:,0]=torch.where(fits,0.,1.)
        return Inverse(error,torch.zeros_like(p),torch.zeros(len(p),6,dtype=p.dtype))
    dtype=torch.float64;root=torch.zeros(2,13,dtype=dtype);root[:,3]=1;zero=torch.zeros(2,3,dtype=dtype)
    args=(root,torch.zeros(2,6,dtype=dtype),torch.tensor([[-3.,3.]]*6,dtype=dtype))
    kwargs=dict(hinge=zero,contact_zero=torch.tensor([[.5,0.,0.],[.1,0.,0.]],dtype=dtype),tip_local=torch.tensor([[.1,.02,.03]]*2,dtype=dtype),depth_local=torch.tensor([[1.,0.,0.]]*2,dtype=dtype),roll_sign=torch.ones(2,dtype=dtype),hinge_sign=torch.ones(2,dtype=dtype),heights=torch.tensor([.9,1.1],dtype=dtype),angles_deg=torch.tensor([5.,10.,30.],dtype=dtype),yaw_deg=torch.arange(-180.,181.,15.,dtype=dtype),reference=(zero,root[:,3:7],zero),comfort_radius=torch.ones(2,dtype=dtype)*10,inverse_solver=inverse,pose_filter=lambda p,q:p[:,:,0]>.0)
    old=exhaustive_angle(*args,**kwargs);new=lazy.evaluate_angle_field(*args,**kwargs,yaw_chunk=chunk)
    assert torch.equal(old['valid_by_start_angle'],new['valid_by_start_angle'])
    assert not (new['angle_has_yaw']&~new['angle_evaluated']).any()
