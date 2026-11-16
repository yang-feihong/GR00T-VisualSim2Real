"""Pregrasp qualification shares grasp planning and uses its realized endpoint."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open import joint_grasp_precheck as precheck


@pytest.mark.parametrize('reject_early', [False,True])
def test_fk_state_scene_owners_and_new_grasp_followup(monkeypatch,reject_early):
    number=8;count=3;rows=torch.tensor([7]);joint_calls=[];post_starts=[]
    roots=torch.zeros(number,13);roots[:,2]=.5;roots[:,3]=1
    bodies=torch.zeros(number,2,13);bodies[...,3]=1;bodies[:,0,:3]=torch.tensor([.6,.3,1.])
    state=dict(root_states=roots,dof_pos=torch.zeros(number,6),door_body_state_w=bodies,door_joint_position=torch.zeros(number,1))
    original={k:v.clone() for k,v in state.items()}
    position=torch.zeros(number,count,3);position[...,2]=.9;position[7,:,0]=torch.tensor([1.,2.,3.])
    quat=torch.tensor([1.,0.,0.,0.]).expand(number,count,4).clone()
    geometry=dict(door_normal=torch.tensor([[-1.,0.,0.]]*number),handle_center_local=torch.zeros(number,3),handle_axis_local=torch.tensor([[0.,1.,0.]]*number),handle_free_axis_local=torch.tensor([[0.,1.,0.]]*number),handle_radius=torch.full((number,),.01),handle_half_length=torch.full((number,),.08))
    cache=dict(position=position,quat=quat,geometry=geometry)
    def update(live):
        assert live is state
    calls=[]
    def inverse(fsm,live,owners,p,q,length):
        packed=torch.arange(len(p));commands=p[:,0].clone();error=torch.zeros(len(p),3)
        if not calls:
            assert owners.tolist()==[7,7,7]
            commands[:,2]+=.001
            joints=commands[:,:1].expand(-1,6).clone()
        else:
            assert owners.max()<len(live['dof_pos'])
            joints=live['dof_pos'][owners].clone()
            post_starts.append(p[0,0].clone())
            if reject_early:error[joints[:,0]==2,0]=.01
        calls.append(len(p))
        return SimpleNamespace(position_error=error,orientation_error=torch.zeros_like(error),command_position_world=commands,command_orientation_world_wxyz=q[:,0],arm_joint_positions=joints),packed,torch.zeros_like(packed)
    planner=SimpleNamespace(gpu_stage_constants=cache,arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-3.,3.]]*6),joint_grasp_scene=SimpleNamespace(update=update),joint_grasp_lever=SimpleNamespace(update=update),joint_grasp_model=None,_inverse_pose_bank=inverse,_record_stats=lambda *a,**k:None)
    fsm=SimpleNamespace(device='cpu',env=SimpleNamespace(dt=.02),q_open=torch.full((number,),-1.04719755),q_closed=torch.zeros(number),grasp_path=SimpleNamespace(capacity=512),handle_body_idx=0,panel_body_idx=1,handle_joint_idx=0,handle_joint_axis_panel_local=torch.tensor([[1.,0.,0.]]*number),hinge_axis_sign=torch.ones(number),turn_gap_angle=torch.full((number,),.1),turn_gap_margin=torch.zeros(number),hinge_world=torch.zeros(number,3))
    def joint(hyp,actual,*args,**kwargs):
        assert actual.tolist()==[7]
        assert kwargs['state_rows'].tolist()==[0]
        assert kwargs['control_dt']==.02
        assert torch.allclose(hyp['ee_pos'][:,2],torch.tensor([.901]))
        assert torch.allclose(hyp['gripper_position'],fsm.q_open[actual,None])
        torch.testing.assert_close(hyp['ee_goal_cart_world'],hyp['ee_pos'])
        torch.testing.assert_close(hyp['ee_goal_orn_quat_world'],hyp['ee_orn'])
        torch.testing.assert_close(hyp['gripper_command'],fsm.q_open[actual,None])
        label=int(hyp['dof_pos'][0,0]);joint_calls.append(label)
        endpoint=hyp['ee_pos'].clone();endpoint[:,0]+=.123;endpoint[:,2]-=.03
        return SimpleNamespace(valid=torch.tensor([not reject_early or label!=1]),positions=torch.stack((hyp['ee_pos'],endpoint),1),orientations=hyp['ee_orn'][:,None].expand(-1,2,-1),lengths=torch.tensor([2]),diagnostics=dict(candidate_label=torch.tensor([label])))
    monkeypatch.setattr(precheck,'plan_joint_grasp',joint)
    result=precheck.qualify_pregrasp(planner,fsm,state,rows)
    assert joint_calls==([1,2,3] if reject_early else [1])
    assert result['valid'].tolist()==([[False,False,True]] if reject_early else [[True,False,False]])
    assert result['joint_checked'].tolist()==([[True,True,True]] if reject_early else [[True,False,False]])
    labels=result['diagnostics']['candidate_label'][0].tolist()
    assert labels==([1,2,3] if reject_early else [1,0,0])
    expected_label=2 if reject_early else 1
    torch.testing.assert_close(post_starts[0],torch.tensor([expected_label+.123,0.,.871]))
    for key,value in original.items():assert torch.equal(state[key],value)
