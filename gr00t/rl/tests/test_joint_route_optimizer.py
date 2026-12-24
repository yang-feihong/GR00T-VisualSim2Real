"""Exercise the actual shared optimizer with synthetic geometry and certificates."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('certificate_policy',['accept','second','reject'])
@pytest.mark.parametrize('evaluation_limit',[3,11])
def test_one_curve_fixed_boundaries_and_bounded_evaluations(monkeypatch,reverse,device,certificate_policy,evaluation_limit):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    count=3
    from gr00t.rl.auto_open import ee_gradient_route as opt
    from gr00t.rl.robot_control import pose_planning as ik
    class Soft:
        def __init__(self,*args,**kwargs):
            self.cover=NS(angle_step=.01,points=torch.zeros(1,1,3),stats={'cell_m':.003})
        def distance(self,p,q,a):return p[...,2]-.8
    monkeypatch.setattr(opt,'GripperSoftRegion',Soft)
    monkeypatch.setattr(ik,'solve_pose_grid',lambda p,q,*args,**kwargs:NS(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        command_position_world=p.clone(),command_orientation_world_wxyz=q.clone()))
    class Guide:
        def __init__(self):
            self.roots=torch.zeros(count,13,device=device);self.roots[:,3]=1
            self.joints=torch.zeros(count,6,device=device);self.limits=torch.tensor([[-3.,3.]]*6,device=device)
            self.lever=None;self.future_clearance_history=[];self.certificate_attempts=torch.zeros(count,dtype=torch.long,device=device)
            self.mesh_valid=torch.zeros(count,dtype=torch.bool,device=device);self.inverse_checked=self.mesh_valid.clone();self.inverse_valid=self.mesh_valid.clone()
            self.checked_evaluations=[]
        def __call__(self,p,q,a):
            from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
            self.published_values=retime_grasp_knots(p,q,a[:,0],p.new_full((count,),-1.),a[:,-1],dt=.02,
                capacity=None,aperture_knots=a,continuous_clock=True,differentiable_clock=True)
            rp=self.published_values[0]
            self.published_body_gaps=rp.new_full((*rp.shape[:2],2),.08)
            cost=p.new_zeros(len(p))
            self.future_clearance_history.append(cost.detach())
            return cost*0,cost,torch.ones(len(p),dtype=torch.bool,device=device)
        def certify(self,p,q,a,length,*,owners):
            self.certificate_attempts[owners]+=1
            self.mesh_valid[owners]=True;self.inverse_checked[owners]=True;self.inverse_valid[owners]=True
            accepted=(self.certificate_attempts[owners]>=2 if certificate_policy=='second' else
                torch.full((len(p),),certificate_policy=='accept',dtype=torch.bool,device=device))
            self.checked_evaluations.append((len(self.future_clearance_history)-1,owners.tolist(),accepted.tolist()))
            return accepted
    u=torch.linspace(0,1,65,dtype=torch.float64,device=device)
    p=torch.stack((500+u*.1,u*0,.86+u*.02),-1)[None]
    p=p.expand(count,-1,-1).clone()
    q=p.new_tensor([1.,0.,0.,0.]).expand(count,65,4).clone()
    a=-.3*torch.sin(torch.pi*u)[None];a=a.expand(count,-1).clone();a[:,0]=0;a[:,-1]=0
    if reverse:p=p.flip(1);q=q.flip(1);a=a.flip(1)
    guide=Guide();scene=NS()
    budget={'iterations':evaluation_limit-1} if evaluation_limit==3 else {}
    pp,qq,aa,length=opt.optimize_route(p,q,a,torch.full((count,),65,device=device),torch.arange(count,device=device),None,scene,
        p.new_full((count,),-1.),a[:,-1],dt=.02,capacity=1024,panel_index=1,guide=guide,**budget)
    assert torch.equal(pp[:,0].double(),p[:,0].float().double())
    assert torch.equal(pp[0,length[0]-1].double(),p[0,-1].float().double())
    assert torch.equal(qq[:,0].double(),q[:,0].float().double())
    assert aa[0,0]==a[0,0] and aa[0,length[0]-1]==a[0,-1]
    assert torch.isfinite(pp).all() and torch.isfinite(qq).all() and torch.isfinite(aa).all()
    raw_metrics=scene._ee_gradient_last_metrics
    assert raw_metrics['evaluated_costs'].device==p.device
    metrics={key:value.detach().cpu().tolist() if torch.is_tensor(value) else value
             for key,value in raw_metrics.items()}
    evaluations=metrics['objective_evaluations']
    assert metrics['main_evaluation_limit']==evaluation_limit
    assert metrics['objective_evaluations']==metrics['main_objective_evaluations']
    assert evaluations==(evaluation_limit if certificate_policy=='reject' else 2)
    assert len(guide.future_clearance_history)==evaluations
    if certificate_policy in ('accept','second'):
        for row in range(count):
            admitted=[evaluation for evaluation,owners,accepted in guide.checked_evaluations
                      for owner,passed in zip(owners,accepted) if owner==row and passed]
            assert admitted
            expected=min(admitted,key=lambda evaluation:(metrics['evaluated_primary_terms'][row][evaluation][0],
                                                         metrics['evaluated_costs'][row][evaluation]))
            assert metrics['selected_objective_evaluation'][row]==expected
            assert metrics['final_cost'][row]==metrics['evaluated_costs'][row][expected]
            assert int(guide.certificate_attempts[row])==sum(row in owners for _,owners,_ in guide.checked_evaluations)
        assert guide.mesh_valid.all() and guide.inverse_valid.all()
    else:
        assert metrics['selected_objective_evaluation']==[-1]*count
        assert metrics['sampled_route_feasible']==[False]*count
        assert not guide.mesh_valid.any() and not guide.inverse_valid.any()
        assert all(value==float('inf') for value in metrics['final_cost'])
        assert guide.certificate_attempts.tolist()==[evaluations]*count
    assert guide.published_values is None
    assert all(v.device==p.device for v in raw_metrics.values() if torch.is_tensor(v))
    assert pp.device.type==p.device.type


def test_optimizer_rejects_more_than_twenty_evaluations():
    from gr00t.rl.auto_open.ee_gradient_route import optimize_route
    with pytest.raises(ValueError,match='20'):
        optimize_route(None,None,None,None,None,None,None,None,None,dt=.02,capacity=1,panel_index=1,guide=None,iterations=20)
