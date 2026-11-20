import math
import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from gr00t.rl.pick.grasp_domains import project_affine_y_interval,sample_y_interval


def fixture(device='cpu'):
    zero=torch.zeros(1,1,3,dtype=torch.float64,device=device)
    y=zero.new_tensor([[[1.,0.,0.]]]);retreat=zero.new_tensor([[[0.,-1.,0.]]])
    roots=zero.new_zeros(1,13);roots[:,3]=1
    return zero,y,retreat,roots


def test_ellipse_and_halfplanes_have_known_extrema_and_empty_domain():
    zero,y,r,root=fixture();h=zero.new_tensor([[[[1.,0.],[0.,1.]]]])
    bounds=zero.new_tensor([[[.3,.2]]]);valid=torch.ones(1,1,dtype=torch.bool)
    lo,hi,live=project_affine_y_interval(zero,y,r,root,h,bounds,1.,valid)
    assert live.item();assert abs(lo.item()-.3)<1e-10;assert abs(hi.item()-math.sqrt(.96))<1e-10
    bounds[...,0]=2
    lo,hi,live=project_affine_y_interval(zero,y,r,root,h,bounds,1.,valid)
    assert not live.item() and lo.isinf().all() and hi.isneginf().all()


def test_lower_dimensional_feasible_set_is_retained_without_duplicate_nodes():
    zero,y,r,root=fixture();h=zero.new_tensor([[[[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]]])
    bounds=zero.new_tensor([[[.4,-.4,.2,-.6]]]);valid=torch.ones(1,1,dtype=torch.bool)
    lo,hi,live=project_affine_y_interval(zero,y,r,root,h,bounds,1.,valid)
    assert live.item();torch.testing.assert_close(lo,lo.new_full((1,1),.4),atol=1e-10,rtol=0);torch.testing.assert_close(lo,hi,atol=1e-10,rtol=0)
    index=lo.new_tensor([-1.,-.5,0.,.5,1.]);values,unique=sample_y_interval(lo.expand(1,5),hi.expand(1,5),index)
    assert unique.tolist()==[[False,False,True,False,False]]


def test_uniform_interval_nodes_keep_admissible_center_and_one_sided_boundary():
    lower=torch.tensor([[-.04]*5,[.03]*5,[-.05]*5],dtype=torch.float64)
    upper=torch.tensor([[.02]*5,[.05]*5,[-.03]*5],dtype=torch.float64)
    index=lower.new_tensor([-1.,-.5,0.,.5,1.]);values,unique=sample_y_interval(lower,upper,index)
    expected=lower.new_tensor([[-.04,-.02,0.,.01,.02],[.045,.035,.03,.04,.05],[-.045,-.035,-.03,-.04,-.05]])
    torch.testing.assert_close(values,expected);assert unique.all()


def test_sheared_domains_agree_with_independent_convex_optimizer():
    for angle in [.2,.7]:
        zero,y,r,root=fixture();zero[0,0]=zero.new_tensor([.1,-.2,.3]);y[0,0]=zero.new_tensor([math.cos(angle),math.sin(angle),.1]);r[0,0]=zero.new_tensor([-math.sin(angle),math.cos(angle),.2])
        h=zero.new_tensor([[[[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]]]);bounds=zero.new_tensor([[[-.6,-.7,.1,-1.2]]]);valid=torch.ones(1,1,dtype=torch.bool)
        lo,hi,live=project_affine_y_interval(zero,y,r,root,h,bounds,1.2,valid);assert live.item()
        A=np.stack((y[0,0].numpy(),-r[0,0].numpy()),-1);off=zero[0,0].numpy();H=h[0,0].numpy();b=bounds[0,0].numpy()
        for sign,actual in [(1,lo.item()),(-1,hi.item())]:
            result=minimize(lambda u:sign*u[0],[0.,.3],jac=lambda u:np.array([sign,0.]),constraints=[{'type':'ineq','fun':lambda u:H@u-b,'jac':lambda u:H},{'type':'ineq','fun':lambda u:1.2**2-np.linalg.norm(off+A@u)**2,'jac':lambda u:-2*A.T@(off+A@u)}],method='SLSQP',options={'ftol':1e-12,'maxiter':200})
            assert result.success;assert abs(actual-result.x[0])<1e-7


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_gpu_projection_matches_cpu():
    zero,y,r,root=fixture();h=zero.new_tensor([[[[1.,0.],[0.,1.]]]]);b=zero.new_tensor([[[.3,.2]]]);valid=torch.ones(1,1,dtype=torch.bool)
    expected=project_affine_y_interval(zero,y,r,root,h,b,1.,valid)
    actual=project_affine_y_interval(*[x.cuda() for x in [zero,y,r,root,h,b]],1.,valid.cuda())
    for a,e in zip(actual,expected):torch.testing.assert_close(a.cpu(),e,atol=1e-9,rtol=0)


@pytest.mark.parametrize('top',[False,True])
def test_constructed_bank_keeps_gap_height_reach_and_actual_y(top):
    from gr00t.rl.pick.pregrasp_search import pose_candidates,axial_object_gap
    from gr00t.rl.robot_control.axial_pose_planning import robot_reach_bound
    ref=torch.zeros(1,dtype=torch.float64);points=torch.cartesian_prod(ref.new_tensor([-.02,.02]),ref.new_tensor([-.02,.02]),ref.new_tensor([-.02,.02]))[None];mask=torch.ones(1,8,dtype=torch.bool)
    root=ref.new_zeros(1,13);root[:,3]=1;obj=root.clone();obj[:,:3]=ref.new_tensor([.7,0.,.05 if top else .6]);state=dict(root_states=root,object_state=obj)
    profile={k:torch.tensor([v]) for k,v in dict(top_allowed=top,direction_sensitive=False,direction_sensitive_two_axis=False,top_long_axis_graspable_size=True,top_short_axis_graspable_size=True).items()}
    nominal=ref.new_tensor([[math.sqrt(.5),0.,math.sqrt(.5),0.]]) if top else ref.new_tensor([[1.,0.,0.,0.]])
    diag={};p,q,allowed=pose_candidates(state,points,mask,ref.new_zeros(1),nominal,profile,None,object(),diagnostics=diag)
    live=torch.isfinite(p).all(-1);assert live.any() and allowed.any()
    assert (p[...,2][live]>=.3-1e-8).all();assert (p.norm(dim=-1)[live]<=robot_reach_bound()+1e-8).all()
    world=points+obj[:,None,:3]
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    d=nominal_insertion_direction(q.flatten(0,1)).reshape_as(p)
    assert (axial_object_gap(p,q,d,world,mask)[live]>=.05-1e-8).all()
    torch.testing.assert_close(diag['pregrasp_candidate_C_base_xyz_m'][...,1][live],diag['pregrasp_grid_y_rx_ry_rz'][...,0][live],atol=1e-9,rtol=0)
    assert diag['pregrasp_protocol_alignment_error_m'][live].abs().max()<1e-9
