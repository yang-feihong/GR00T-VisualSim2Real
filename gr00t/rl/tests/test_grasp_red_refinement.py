"""A lower soft score cannot replace a path unless all original gates pass."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('reject',[None,'mesh','inverse','rates','boundary','worse','overflow'])
def test_refinement_returns_failure_instead_of_admitting_old_path(monkeypatch,reject):
    from gr00t.rl.auto_open import grasp_red_refinement as module, grasp_connection_search
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.auto_open import red_handle_acceptance
    monkeypatch.setattr(red_handle_acceptance,'target_region',lambda *a,**kw:None)
    monkeypatch.setattr(red_handle_acceptance,'region_rejection_counts',lambda red,p,q,a,length,dt:torch.zeros_like(length))
    p=torch.zeros(2,8,3,dtype=torch.float64);p[:,:,2]=.2
    q=p.new_tensor([1.,0.,0.,0.]).expand(2,8,4).clone();a=p.new_full((2,8),-.2)
    length=torch.full((2,),8);witness=p.new_zeros(2,8,6);calls=[]
    class Soft:
        def __init__(self,*args,**kw):pass
        def select(self,owners):return self
        def penalty(self,p,q,a):return p[...,2].square()
    def optimize(pp,qq,aa,ll,rows,*args,**kw):
        calls.append((len(pp),rows.tolist(),kw['iterations']))
        kw['guide'].future_clearance_history.extend([pp.new_zeros(len(pp))]*28)
        kw['guide'].main_objective_evaluations=20
        kw['guide'].aperture_objective_evaluations=8
        # The optimizer publishes the current guide's mesh certificate.
        # The former grasp_route_geometry hook is no longer this certificate.
        kw['guide'].mesh_valid[:]=reject!='mesh';kw['guide'].inverse_valid[:]=True
        pp=pp.clone();pp[:,1:-1,2]=.3 if reject=='worse' else .1
        if reject=='boundary':pp[:,0,0]+=.01
        return pp,qq.clone(),aa.clone(),ll+int(reject=='overflow')
    monkeypatch.setattr(module,'GripperSoftRegion',Soft)
    from gr00t.rl.auto_open.gripper_soft_objective import trajectory_soft_cost
    monkeypatch.setattr(module,'published_soft_cost',lambda soft,model,lever,p,q,a,length,dt=.02: trajectory_soft_cost(soft.penalty(p,q,a),length,dt))
    monkeypatch.setattr(module,'optimize_route',optimize)
    monkeypatch.setattr(grasp_connection_search,'published_rates_valid',lambda p,*args,**kw:
        torch.full((len(p),),reject!='rates',dtype=torch.bool))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',lambda p,*args,**kw:NS(arm_joint_positions=p.new_zeros(len(p),6)))
    monkeypatch.setattr(pose_planning,'solve_pose_grid',lambda p,*args,**kw:
        NS(arm_joint_positions=p.new_zeros(*p.shape[:2],6)))
    monkeypatch.setattr(pose_planning,'validate_pose_path',lambda p,*args,**kw:
        (torch.full((len(p),),reject!='inverse',dtype=torch.bool),{}))
    original=[x.clone() for x in (p,q,a,length,witness)]
    result=module.refine_grasp(p,q,a,length,witness,torch.tensor([7,2]),p.new_zeros(2,13),
        p.new_zeros(2,6),p.new_tensor([[-3.,3.]]*6),-p.new_ones(2),model=None,scene=NS(),lever=None,
        center=p.new_zeros(2,3),axis=p.new_zeros(2,3),half=p.new_ones(2),radius=p.new_ones(2),panel_index=1,dt=.02)
    assert calls==[(2,[7,2],19)]
    assert result[-1]['used'].tolist()==[reject in (None,'worse')]*2
    assert result[-1]['valid'].tolist()==[reject in (None,'worse')]*2
    assert result[-1]['evaluations'].tolist()==[20,20]
    assert result[-1]['aperture_evaluations'].tolist()==[8,8]
    if reject and reject!='worse':
        assert all(torch.equal(old,new) for old,new in zip(original,result[:5]))
    else:
        assert torch.isfinite(result[-1]['after']).all()
        assert torch.equal(result[0][:,0],original[0][:,0])
        assert torch.equal(result[0][:,-1],original[0][:,-1])
