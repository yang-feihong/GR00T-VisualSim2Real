"""The whole gripper/outer region has one strong distance loss and 2cm band."""
import pytest
import torch
from gr00t.rl.auto_open.gripper_soft_objective import distance_penalty
from gr00t.rl.auto_open.gripper_soft_region import region_distance


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_body_and_red_have_identical_losses_and_distance_derivatives(device):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    gaps=torch.tensor([[-.005],[-.001],[0.],[.005],[.019],[.020],[.030]],device=device,
                      dtype=torch.float64,requires_grad=True)
    body=distance_penalty(gaps).sum(-1)
    red=distance_penalty(region_distance(gaps,torch.ones_like(gaps)))
    torch.testing.assert_close(body,red)
    bg,=torch.autograd.grad(body.sum(),gaps,retain_graph=True)
    rg,=torch.autograd.grad(red.sum(),gaps)
    torch.testing.assert_close(bg,rg)
    assert (bg[:5]<0).all() and (bg[5:]==0).all()
    assert (body[:2]>body[2]).all() and body[2]>body[3]>body[4]>0


def test_red_mesh_query_keeps_a_live_gradient_at_10mm_clearance():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from types import SimpleNamespace as NS
    from gr00t.rl.tests.test_ee_red_boxes import mesh_scene
    from gr00t.rl.auto_open.ee_red_box_cover import BoxCover
    from gr00t.rl.auto_open.gripper_soft_region import GripperSoftRegion
    scene=mesh_scene([[-.1,-.1,0.],[.1,-.1,0.],[0.,.1,0.]],[[0,1,2]])
    cover=BoxCover(points=torch.zeros(1,1,3,device='cuda'),
        halves=torch.full((1,1,3),.005,device='cuda'),weights=torch.ones(1,1,device='cuda'),
        local_axes=[1.,0.,0.,0.],angle_low=-1.,angle_step=2.,stats={})
    region=GripperSoftRegion(NS(_ee_red_box_cover=cover),scene,
        torch.tensor([0],device='cuda'),panel_index=0)
    # A 5mm half box centered 15mm above the plane has 10mm clearance.
    p=torch.tensor([[[-928.,384.,.815]]],device='cuda',dtype=torch.float64,requires_grad=True)
    q=p.new_tensor([[[1.,0.,0.,0.]]]);a=p.new_zeros(1,1)
    cost=region.penalty(p,q,a)
    torch.testing.assert_close(cost,p.new_tensor([[.0001]]).float(),atol=1e-8,rtol=1e-4)
    cost.sum().backward()
    torch.testing.assert_close(p.grad[...,2],p.new_tensor([[-.020]]),atol=2e-6,rtol=1e-4)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_union_distance_precedes_penalty_and_overlap_is_not_double_charged(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.gripper_soft_objective import union_distance
    body=torch.tensor([[-.003,.01],[.01,.012],[.03,.04]],device=device,dtype=torch.float64,requires_grad=True)
    red=torch.tensor([-.003,.005,.025],device=device,dtype=torch.float64,requires_grad=True)
    cost=distance_penalty(union_distance(body,red))
    torch.testing.assert_close(cost,distance_penalty(red))
    # The overlapping body/red component has the cost of ONE incursion.
    assert cost[0] < distance_penalty(body[0]).sum()+distance_penalty(red[0])
    cost.sum().backward()
    assert body.grad[0,0]<0 and red.grad[0]<0  # tie shares, not doubles, derivative
    assert body.grad[1:].eq(0).all() and red.grad[1]<0 and red.grad[2]==0
    expected=torch.tensor([-.003],device=device,dtype=torch.float64,requires_grad=True)
    gradient,=torch.autograd.grad(distance_penalty(expected).sum(),expected)
    torch.testing.assert_close(body.grad[0,0]+red.grad[0],gradient[0])


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_duplicate_red_cover_does_not_change_distance_cost_or_pose_gradient(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    x=torch.tensor([-.004,.008],device=device,dtype=torch.float64,requires_grad=True)
    one=distance_penalty(region_distance(x[:,None],torch.ones(2,1,device=device)))
    repeated=distance_penalty(region_distance(x[:,None].expand(-1,7),torch.ones(2,7,device=device)))
    torch.testing.assert_close(one,repeated)
    a,=torch.autograd.grad(one.sum(),x,retain_graph=True)
    b,=torch.autograd.grad(repeated.sum(),x)
    torch.testing.assert_close(a,b)


def test_published_score_queries_body_only_for_selected_handle_and_applies_once():
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open.gripper_soft_objective import published_soft_cost
    seen=[]
    class Lever:
        def gaps(self,rows,model,p,q,a,**kwargs):
            seen.append(rows.clone())
            return p.new_full((len(p),),-.004),p.new_full((len(p),),.01)
    class Soft:
        rows=torch.tensor([9,3])
        def distance(self,p,q,a):return p.new_full(p.shape[:2],-.004)
    p=torch.zeros(2,4,3,dtype=torch.float64);q=torch.zeros(2,4,4);q[...,0]=1
    length=torch.tensor([2,3])
    actual=published_soft_cost(Soft(),NS(fixed=None),Lever(),p,q,p[...,0],length,dt=.02)
    torch.testing.assert_close(actual,distance_penalty(p.new_tensor(-.004))*length*.02)
    assert seen[0].tolist()==[9,9,3,3,3]
