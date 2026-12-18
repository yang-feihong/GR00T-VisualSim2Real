"""Front-clear reset timing and EE/preset execution policy."""
import torch
from types import SimpleNamespace as NS
from gr00t.rl.auto_open import traversal_reference as module


def test_reset_uses_first_front_clear_sample_even_with_nonmonotonic_clearance():
    clear=torch.tensor([[False,False,True,False,True],[True,False,False,False,False]])
    assert module.earliest_reset(clear,torch.tensor([5,5])).tolist()==[2,0]


def test_reset_cannot_wait_until_base_arrival():
    clear=torch.tensor([[False,False,True],[False,False,False]])
    assert module.earliest_reset(clear,torch.tensor([3,3])).tolist()==[-1,-1]


def test_after_front_clear_only_middle_is_published_and_prefix_is_ee(monkeypatch):
    f=NS(target=torch.full((1,6),.1));p=torch.zeros(1,6,3);p[0,:,0]=torch.arange(6)*.005;j=torch.zeros(1,6,6)
    monkeypatch.setattr(module,'front_space_clear',lambda *a:torch.tensor([[False,False,True,True,True,True]]))
    def reference(req,poses,guide,L,owners):
        assert L.tolist()==[2]
        return p,torch.tensor([1.,0.,0.,0.]).expand(1,6,4),j,torch.tensor([True]),dict()
    monkeypatch.setattr(module,'reference',reference)
    def geometry(req,poses,commands,length,owners,**kwargs):
        assert kwargs['preset_start'].tolist()==[2]
        torch.testing.assert_close(commands[:,2:],f.target[:,None].expand(-1,68,-1))
        return torch.tensor([True]),dict(stages=[]),dict(commands=commands,length=length)
    valid,certificate,out=module.certify(f,p,j,torch.tensor([6]),torch.tensor([0]),geometry)
    assert valid.all() and out['preset_start_tick'].tolist()==[2]
    assert certificate['base_arrival_tick'].tolist()==[5]


def test_arrival_excludes_stationary_arm_settling_tail():
    poses=torch.zeros(1,8,3);poses[0,:,0]=torch.tensor([0.,.1,.2,.3,.3,.3,.3,.3])
    assert module.base_arrival_tick(poses,torch.tensor([8])).tolist()==[3]
    clear=torch.tensor([[False,False,False,True,True,True,True,True]])
    assert module.earliest_reset(clear,module.base_arrival_tick(poses,torch.tensor([8]))+1).tolist()==[-1]


def test_no_goal_failure_retains_ee_and_reset_output_contract():
    from gr00t.rl.auto_open.joint_trajectory import plan_joint_routes
    request=NS(start=torch.zeros(2,3),q0=torch.zeros(2,6),phase='traversal',
               capacity=8,goal_mask=torch.zeros(2,0,dtype=torch.bool),env=NS(dt=.02))
    plan=plan_joint_routes(request)
    assert not plan.valid.any()
    assert plan.report['ee_positions'].shape==(2,8,3)
    assert plan.report['ee_orientations'].shape==(2,8,4)
    assert plan.report['preset_start_tick'].tolist()==[-1,-1]
