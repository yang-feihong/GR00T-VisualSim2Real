"""Margin-aware updates must use the existing iteration/query budget."""
import torch
import pytest
from types import SimpleNamespace
from gr00t.rl.auto_open.grasp_clearance_planning import wall_knot_step,wall_penalty


def test_curve_changes_both_position_and_aperture_but_preserves_ends():
    p=torch.zeros(1,65,3);a=torch.zeros(1,65)
    gap=torch.zeros(1,65);gradient=torch.zeros_like(p);gradient[...,1]=1
    opening=torch.full_like(a,-.06)
    pp,aa=wall_knot_step(p,a,gap,gradient,opening,torch.tensor([-1.]),torch.tensor([0.]))
    assert 0<pp[0,32,1]<.01 and aa[0,32]<0
    assert wall_penalty(pp[0,32,1])<wall_penalty(gap[0,32])
    torch.testing.assert_close(pp[:,[0,-1]],p[:,[0,-1]])
    torch.testing.assert_close(aa[:,[0,-1]],a[:,[0,-1]])
    assert (aa<=0).all() and (aa>=-1).all()


def test_capture_fit_uses_only_original_two_distance_batches():
    from gr00t.rl.auto_open.grasp_routes import fit_capture_surface
    calls=[]
    def gaps(rows,model,p,q,a,**kw):
        calls.append(len(rows))
        n=len(rows);normal=p.new_tensor([0.,0.,1.]).expand(n,3)
        gradient=p.new_tensor([0.,1.,0.]).expand(n,3)
        return p.new_full((n,),.001),p.new_zeros(n),normal,-normal,p.new_zeros(n),gradient,p.new_full((n,),-.06)
    lever=SimpleNamespace(gaps=gaps)
    p=torch.zeros(1,65,3);p[0,:,0]=torch.linspace(0,.2,65)
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,65,4);a=p.new_zeros((1,65))
    pp,qq,aa,length=fit_capture_surface(p,q,a,torch.tensor([65]),torch.tensor([0]),None,lever,
        p.new_tensor([-1.]),p.new_tensor([0.]),dt=.02,capacity=1024)
    assert calls==[65,65]
    end=int(length[0])-1
    assert pp[0,:end+1,1].max()>.005
    assert aa[0,:end+1].min()<0
    assert (pp[0,1:end+1]-pp[0,:end]).norm(dim=-1).max()<=.001501
    assert (aa[0,1:end+1]-aa[0,:end]).abs().max()<=.010001


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_existing_two_iterations_really_plan_around_a_clearance_plane(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.grasp_routes import fit_capture_surface
    calls=[]
    def gaps(rows,model,p,q,a,**kw):
        calls.append(len(p));n=len(p)
        normal=p.new_tensor([0.,0.,1.]).expand(n,3)
        gradient=p.new_tensor([0.,1.,0.]).expand(n,3)
        return p.new_full((n,),.001),p.new_zeros(n),normal,-normal,p[:,1],gradient,p.new_zeros(n)
    p=torch.zeros(1,65,3,dtype=torch.float64,device=device);p[0,:,0]=torch.linspace(0,.2,65,device=device)
    p[0,:,1]=.02-.02*torch.sin(torch.linspace(0,torch.pi,65,device=device))
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,65,4);a=p.new_zeros((1,65))
    pp,qq,aa,length=fit_capture_surface(p,q,a,torch.tensor([65],device=device),torch.tensor([0],device=device),None,
        SimpleNamespace(gaps=gaps),p.new_tensor([-1.]),p.new_tensor([0.]),dt=.02,capacity=1024)
    assert calls==[65,65]
    assert pp[0,:int(length[0]),1].min()>p[0,:,1].min()
    assert wall_penalty(pp[0,:int(length[0]),1]).max()<wall_penalty(p[0,:,1]).max()
    torch.testing.assert_close(pp[0,0],p[0,0])
    torch.testing.assert_close(pp[0,int(length[0])-1],p[0,-1])
