"""Numerical IK seeds travel in command order for all environments together."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.auto_open import ik_reference_continuation as module


@pytest.mark.parametrize('reverse',[False,True])
def test_reference_inverse_carries_the_previous_solution_without_changing_targets(monkeypatch,reverse):
    p=torch.arange(24,dtype=torch.float64).reshape(2,4,3)/100
    q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(2,4,4).clone()
    original_p=p.clone();original_q=q.clone()
    roots=torch.zeros(2,13,dtype=torch.float64);roots[:,3]=1
    initial=torch.tensor([1.,7.],dtype=torch.float64)[:,None].expand(-1,6).clone()
    calls=[]
    def solve(position,orientation,*,initial_arm_joint_positions,**kwargs):
        calls.append((position.clone(),initial_arm_joint_positions.clone()))
        return NS(arm_joint_positions=initial_arm_joint_positions+1,
            position_error=position*0+.001,orientation_error=position*0,
            command_position_world=position+.001,command_orientation_world_wxyz=orientation.clone())
    monkeypatch.setattr(module,'solve_pose_targets',solve)
    joints,pe,qe,achieved_p,achieved_q=module.reference_continuation(p,q,roots,initial,
        torch.tensor([[-10.,10.]]*6),reverse=reverse)
    for tick,(target,seed) in enumerate(calls):
        torch.testing.assert_close(target,p[:,3-tick if reverse else tick])
        torch.testing.assert_close(seed,initial+tick)
    expected=initial[:,None]+torch.arange(1,5,dtype=torch.float64)[None,:,None]
    assert torch.equal(joints,expected.flip(1)if reverse else expected)
    torch.testing.assert_close(achieved_p,p+.001)
    assert torch.equal(achieved_q,q) and (qe==0).all() and (pe>0).all()
    assert torch.equal(p,original_p) and torch.equal(q,original_q)
