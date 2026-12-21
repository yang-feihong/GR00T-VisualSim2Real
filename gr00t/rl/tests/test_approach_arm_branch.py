"""Reject invented takeover branches; prefer a shoulder facing the handle."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.auto_open import approach_reference as reference,approach_gaze as gaze,joint_trajectory as joint


@pytest.mark.parametrize('error,change,valid',[(.04,1.5,False),(.001,1.5,False),(.001,.05,True),(.01,.05,False)])
def test_inaccurate_inverse_cannot_replace_start_by_another_branch(monkeypatch,error,change,valid):
    roots=torch.zeros(1,13,dtype=torch.float64);roots[:,3]=1
    measured=torch.zeros(1,6,dtype=torch.float64)
    env=NS(arm_joint_ids=torch.arange(6),dof_pos_limits=torch.tensor([[-3.,3.]]*6))
    f=NS(env=env,state=dict(root_states=roots,dof_pos=measured),q0=measured.clone(),target=measured.clone(),goal_mask=torch.ones(1,1,dtype=torch.bool))
    state=dict(f.state,ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]),ee_goal_cart_world=torch.ones(1,3),ee_goal_orn_quat_world=torch.tensor([[1.,0.,0.,0.]]),arm_joint_control_mask=torch.tensor([False]))
    from gr00t.rl.robot_control import pose_planning
    def inverse(*args,**kwargs):
        q=measured.clone();q[:,0]=change
        return NS(arm_joint_positions=q,position_error=torch.tensor([[error,0.,0.]]),orientation_error=torch.zeros(1,3))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',inverse)
    from gr00t.rl.auto_open import approach_recovery
    recovery_calls=[]
    def recover(req,selected,p,q,initial):
        recovery_calls.append(selected.tolist());req.recovery=NS(length=torch.tensor([5]))
        return initial+.01,torch.ones(len(selected),dtype=torch.bool)
    monkeypatch.setattr(approach_recovery,'build_recovery',recover)
    reference.inherit_start(f,state,torch.tensor([0]))
    assert bool(f.ee_start_valid[0])
    assert bool(recovery_calls)==(not valid)
    assert f.q0[0,0]==(change if valid else 0.)
    torch.testing.assert_close(f.ee_start[0],state['ee_goal_cart_world'])
    assert not measured.any()


def test_invalid_boundary_cannot_spend_a_solve_or_return_a_path(monkeypatch):
    q=torch.zeros(1,6);f=joint.JointRequest(NS(),{},None,NS(departure_start=torch.zeros(1,3)),torch.ones(1,1,3),torch.ones(1,1,dtype=torch.bool),'approach',torch.zeros(1),q,q,ee_start_valid=torch.tensor([False]))
    monkeypatch.setattr(joint,'prepare',lambda *a:pytest.fail('invalid boundary reached optimizer setup'))
    p=joint.plan_joint_routes(f)
    assert not p.valid.any() and not p.timeline.length.any()
    assert not p.report['ee_start_valid'].any() and p.report['endpoint_available'].all()
    assert p.report['optimizer_batches']==[]


def shoulder_request():
    roots=torch.zeros(1,13,dtype=torch.float64);roots[:,2]=.6;roots[:,3]=1
    limits=torch.tensor([[-2.618,2.618],[0.,2.967],[-2.88,0.],[-1.518,1.518],[-1.344,1.344],[-2.793,2.793]],dtype=torch.float64)
    env=NS(arm_joint_ids=torch.arange(6),dof_pos_limits=limits)
    return NS(env=env,state={'root_states':roots},task=gaze.approach_gaze_task(env,torch.tensor([[1.5,0.,1.]],dtype=torch.float64),roots))


def test_shoulder_cost_detects_reverse_branch_even_with_forward_gripper():
    f=shoulder_request();base=torch.zeros(1,13,3,dtype=torch.float64);owners=torch.tensor([0]);anchor=torch.zeros(1,2,dtype=torch.float64)
    target,_=gaze.shoulder_target(f,owners,base,anchor)
    q=base.new_tensor([0.,1.,-1.,0.,0.,0.])[None,None].expand(1,13,6).clone();q[:,:,0]=target
    reverse=q.clone();reverse[:,:,0]+=torch.pi
    assert gaze.posture_cost(f,reverse,owners=owners,base=base,anchor=anchor)>gaze.posture_cost(f,q,owners=owners,base=base,anchor=anchor)+1
    shift=base.new_tensor([1200.,-700.]);f.state['root_states'][:,:2]+=shift;f.task['gaze_target_world'][:,:2]+=shift
    actual,_=gaze.shoulder_target(f,owners,base,anchor+shift)
    torch.testing.assert_close(actual,target)


def test_shoulder_seed_keeps_owned_start_and_uses_interior_elbow_wrist():
    f=shoulder_request();base=torch.zeros(1,13,3,dtype=torch.float64);owners=torch.tensor([0]);anchor=torch.zeros(1,2,dtype=torch.float64)
    q=base.new_tensor([1.3,.003,-.23,-1.517,-.61,-2.791])[None,None].expand(1,13,6).clone()
    seed=gaze.seed_gaze(f,owners,base,q,anchor);target,_=gaze.shoulder_target(f,owners,base,anchor)
    torch.testing.assert_close(seed[:,0],q[:,0]);assert torch.isfinite(seed).all()
    assert (seed[:,-1,0]-target[:,-1]).abs().max()<1e-5
    limits=f.env.dof_pos_limits
    assert ((seed>=limits[:,0])&(seed<=limits[:,1])).all()
    # Prefer the lower elbow branch with room from both joint limits. Either
    # pitch joint may aim the camera; wrist yaw/roll remain neutral seeds.
    elbow=(seed[:,-1,1]-limits[1,0])/(limits[1,1]-limits[1,0])
    assert ((elbow>=.1)&(elbow<=.5)).all()
    assert (seed[:,-1,[4,5]]-limits[[4,5]].mean(-1)).abs().max()<1e-5


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_recovery_reference_is_continuous_and_matches_deployed_dls_first_step():
    from gr00t.rl.auto_open.approach_recovery import build_recovery
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz,_orientation_error
    from legged_gym.utils.constrained_ik import batched_constrained_dls_delta
    f=shoulder_request();f.env.arm_joint_ids=f.env.arm_joint_ids.cuda();f.env.dof_pos_limits=f.env.dof_pos_limits.cuda();f.env.dt=.02
    f.state['root_states']=f.state['root_states'].cuda();f.q0=torch.tensor([[-1.,1.2,-.6,-.6,.1,0.]],device='cuda',dtype=torch.float64)
    roots=f.state['root_states'];p,rotation,jac=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],f.q0)
    q=_matrix_to_quaternion_wxyz(rotation);start=p+p.new_tensor([[.03,0.,0.]])
    end,valid=build_recovery(f,torch.tensor([0],device='cuda'),start,q,f.q0)
    assert valid.all();rec=f.recovery;n=int(rec.length[0]);j=rec.commands[0,:n]
    torch.testing.assert_close(rec.positions[0,0],start[0]);torch.testing.assert_close(rec.orientations[0,0],q[0]);torch.testing.assert_close(j[0],f.q0[0])
    assert ((j[1:]-j[:-1]).abs()<=.02000001).all()
    assert ((rec.positions[0,1:n]-rec.positions[0,:n-1]).norm(dim=-1)<=.00300001).all()
    error=torch.cat((rec.positions[:,1]-p,_orientation_error(rec.orientations[:,1],rotation)*2.),-1)
    delta=batched_constrained_dls_delta(jac,error,f.q0,f.env.dof_pos_limits,.05).clamp(-.02,.02)
    torch.testing.assert_close(j[1],f.q0[0]+delta[0],atol=1e-7,rtol=1e-8)
    # Compare every tick to the deployed controller, including the saturation
    # and the final settling tail; matching only the first tick is insufficient.
    for tick in range(1,n):
        actual,rot,jac=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],j[tick-1:tick])
        err=torch.cat((rec.positions[:,tick]-actual,_orientation_error(rec.orientations[:,tick],rot)*2.),-1)
        delta=batched_constrained_dls_delta(jac,err,j[tick-1:tick],f.env.dof_pos_limits,.05).clamp(-.02,.02)
        torch.testing.assert_close(j[tick],j[tick-1]+delta[0],atol=1e-7,rtol=1e-8)
    achieved,rot,_=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],end)
    assert (achieved-p).norm()<.0001 and _orientation_error(q,rot).norm()<1e-5


def test_mixed_recovery_prefix_round_trip_and_owner_permutation():
    from gr00t.rl.auto_open.approach_recovery import prepend,main_grid,restore_grid
    f=NS(capacity=20,recovery=NS(length=torch.tensor([4,1]),commands=torch.arange(2*256*6).reshape(2,256,6).double()))
    owners=torch.tensor([1,0,1]);p=torch.arange(3*5*3).reshape(3,5,3).double();q=torch.arange(3*5*6).reshape(3,5,6).double()
    q[1,0]=f.recovery.commands[0,3]
    poses,joints,lengths=prepend(f,owners,p,q,torch.tensor([5,5,3]))
    assert lengths.tolist()==[5,8,3]
    for row,extra in enumerate((0,3,0)):
        torch.testing.assert_close(poses[row,:extra],p[row,:1].expand(extra,-1))
        torch.testing.assert_close(joints[row,extra:extra+5],q[row,:min(5,joints.shape[1]-extra)])
    restored=restore_grid(f,owners,main_grid(f,owners,joints),f.recovery.commands)
    torch.testing.assert_close(restored,joints)
