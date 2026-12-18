"""Command-owned Cartesian takeover origins in the common approach planner."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.auto_open.approach_reference import inherit_start,reference_path,realize_reference


def request(count=3):
    roots=torch.zeros(count,13,dtype=torch.float64);roots[:,3]=1
    measured=torch.zeros(count,6,dtype=torch.float64);measured[:,0]=.559
    env=NS(dt=.02,arm_joint_ids=torch.arange(6),dof_pos_limits=torch.tensor([[-3.,3.]]*6,dtype=torch.float64))
    state=dict(root_states=roots,dof_pos=measured)
    return NS(env=env,state=state,q0=measured.clone(),target=measured.clone(),ee_start=None,
              goal_mask=torch.ones(count,1,dtype=torch.bool))


def fake_fk(monkeypatch):
    from gr00t.rl.robot_control import kinematics
    def fk(p,q,joints):
        return p+joints[:,:3],torch.eye(3,dtype=p.dtype)[None].expand(len(p),-1,-1),None
    monkeypatch.setattr(kinematics,'b2z1_gripper_pose_and_jacobian',fk)


@pytest.mark.parametrize('scheduling',['SYNC','RTC'])
def test_command_start_uses_measurement_only_as_inverse_seed(monkeypatch,scheduling):
    from gr00t.rl.robot_control import pose_planning
    f=request();original=f.state['dof_pos'].clone()
    state=dict(f.state,ee_pos=original[:,:3].clone(),ee_orn=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1),
        ee_goal_cart_world=torch.tensor([[.4,0.,0.],[.4,0.,0.],[.4,0.,0.]]),
        ee_goal_orn_quat_world=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1),
        ee_reference_cart_world=torch.tensor([[.5,0.,0.],[.5,0.,0.],[.5,0.,0.]]),
        ee_reference_orn_quat_world=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1),
        ee_reference_valid=torch.ones(3,dtype=torch.bool),arm_joint_control_mask=torch.tensor([False,True,False]))
    calls=[]
    def solve(p,q,**kw):
        calls.append(kw['initial_arm_joint_positions'].clone())
        joints=torch.zeros(len(p),6,dtype=p.dtype);joints[:,:3]=p
        return NS(arm_joint_positions=joints,position_error=torch.zeros(len(p),3,dtype=p.dtype),orientation_error=torch.zeros(len(p),3,dtype=p.dtype))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',solve)
    inherit_start(f,state,torch.arange(3))
    assert len(calls)==1 and calls[0][:,0].tolist()==[.559,.559]
    assert f.ee_start[2].tolist()==[True,False,True]
    assert f.q0[:,0].tolist()==[.5,.559,.5]
    torch.testing.assert_close(f.state['dof_pos'],original)
    fake_fk(monkeypatch)
    commands=f.q0[:,None].expand(-1,4,-1).clone();commands[:,:,0]+=torch.arange(4)*.001
    poses=torch.zeros(3,4,3,dtype=torch.float64);poses[:,:,0]=torch.arange(4)*.002
    p,q,roots=reference_path(f,torch.arange(3),poses,commands,torch.tensor([4,4,4]))
    torch.testing.assert_close(p[[0,2],0],state['ee_reference_cart_world'][[0,2]].to(p))
    # The next reference progresses from the command; it never returns to .559.
    assert (p[[0,2],:,0]<.52).all()
    assert p[1,0,0]==pytest.approx(.559)
    torch.testing.assert_close(roots[:,:,:2],poses[:,:,:2])


def test_startup_without_ee_mode_keeps_measured_joint_start(monkeypatch):
    from gr00t.rl.robot_control import pose_planning
    monkeypatch.setattr(pose_planning,'solve_pose_targets',lambda *a,**k:pytest.fail('startup IK'))
    f=request();before=f.q0.clone()
    inherit_start(f,f.state,torch.arange(3))
    torch.testing.assert_close(f.q0,before)
    assert f.ee_start is None
    state=dict(f.state,arm_joint_control_mask=torch.ones(3,dtype=torch.bool))
    inherit_start(f,state,torch.arange(3))
    torch.testing.assert_close(f.q0,before)
    assert f.ee_start is None


def test_sparse_selected_rows_never_seed_from_other_environments(monkeypatch):
    from gr00t.rl.robot_control import pose_planning
    f=request(2);f.state['root_states'][:,0]=torch.tensor([30.,10.])
    state=dict(root_states=torch.zeros(4,13),dof_pos=torch.zeros(4,6),ee_pos=torch.zeros(4,3),
        ee_orn=torch.tensor([1.,0.,0.,0.]).expand(4,4),
        ee_goal_cart_world=torch.tensor([[0.,0.,0.],[11.,0.,0.],[22.,0.,0.],[33.,0.,0.]]),
        ee_goal_orn_quat_world=torch.tensor([1.,0.,0.,0.]).expand(4,4),
        arm_joint_control_mask=torch.tensor([True,True,True,False]))
    calls=[]
    def solve(p,q,**kw):
        calls.append((p.clone(),kw['base_position_world'].clone()))
        return NS(arm_joint_positions=torch.zeros(len(p),6,dtype=p.dtype),position_error=torch.zeros(len(p),3,dtype=p.dtype),orientation_error=torch.zeros(len(p),3,dtype=p.dtype))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',solve)
    inherit_start(f,state,torch.tensor([3,1]))
    assert f.ee_start[2].tolist()==[True,False]
    assert calls[0][0][:,0].tolist()==[33.]
    assert calls[0][1][:,0].tolist()==[30.]


@pytest.mark.parametrize("offset",[0.,.01])
def test_final_reference_inverse_is_reused_for_original_collision_sweeps(monkeypatch,offset):
    from gr00t.rl.robot_control import pose_planning
    fake_fk(monkeypatch)
    f=request(1);f.q0[:,0]=.5
    f.ee_start=(torch.tensor([[.5+offset,0.,0.]]),torch.tensor([[1.,0.,0.,0.]]),torch.tensor([True]))
    poses=torch.zeros(1,4,3,dtype=torch.float64);poses[0,:,0]=torch.tensor([0.,.002,.004,.004])
    commands=f.q0[:,None].expand(-1,4,-1).clone()
    lengths=torch.tensor([3]);seen=[]
    def grid(p,q,roots,seeds,limits,**kw):
        seen.append((p.clone(),roots.clone(),seeds.clone()))
        if not kw['query_mask'].any():return None
        joints=kw['sample_seeds'].clone();joints[:,:,0]+=.001
        from legged_gym.utils.ee_steady_inverse_gpu import BatchedSteadyEeInverseResult
        return BatchedSteadyEeInverseResult(p,q,joints,joints,torch.zeros_like(p),torch.zeros_like(p),torch.ones(p.shape[:2],dtype=torch.bool))
    monkeypatch.setattr(pose_planning,'solve_pose_grid',grid)
    realized,good=realize_reference(f,torch.tensor([0]),poses,commands,lengths)
    assert good.item() and len(seen)==1
    assert seen[0][2][0,0]==pytest.approx(.559)
    assert (realized[:,:,0]==(.501 if offset else .5)).all()
    assert (commands[:,:,0]==.5).all()
    assert seen[0][0][0,0,0]==pytest.approx(.5+offset)


def test_missing_previous_command_in_active_ee_mode_is_not_replaced_by_fk():
    f=request()
    state=dict(f.state,ee_pos=torch.zeros(3,3),ee_orn=torch.tensor([1.,0.,0.,0.]).expand(3,4),
               arm_joint_control_mask=torch.zeros(3,dtype=torch.bool))
    with pytest.raises(ValueError,match='previous EE command'):
        inherit_start(f,state,torch.arange(3))
