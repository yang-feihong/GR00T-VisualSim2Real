"""Pregrasp qualification shares grasp planning and uses its realized endpoint."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open import joint_grasp_precheck as precheck


@pytest.mark.parametrize('reject_early', [False,True])
def test_live_start_no_pregrasp_gate_and_single_selected_bank(monkeypatch,reject_early):
    number=8;count=3;rows=torch.tensor([7]);joint_calls=[];post_starts=[]
    roots=torch.zeros(number,13);roots[:,2]=.5;roots[:,3]=1
    bodies=torch.zeros(number,2,13);bodies[...,3]=1;bodies[:,0,:3]=torch.tensor([.6,.3,1.])
    state=dict(root_states=roots,dof_pos=torch.zeros(number,6),door_body_state_w=bodies,door_joint_position=torch.zeros(number,1))
    state.update(ee_pos=torch.tensor([[.1,0.,.9]]*number),ee_orn=torch.tensor([[1.,0.,0.,0.]]*number),
        gripper_position=torch.zeros(number,1),gripper_command=torch.zeros(number,1))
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
        assert live is not state
        assert (owners==0).all()
        post_starts.append(p[0,0].clone())
        joints=live['dof_pos'][owners].clone()
        if reject_early:error[joints[:,0]==2,0]=.01
        calls.append(len(p))
        return SimpleNamespace(position_error=error,orientation_error=torch.zeros_like(error),command_position_world=commands,command_orientation_world_wxyz=q[:,0],arm_joint_positions=joints),packed,torch.zeros_like(packed)
    planner=SimpleNamespace(gpu_stage_constants=cache,arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-3.,3.]]*6),joint_grasp_scene=SimpleNamespace(update=update),joint_grasp_lever=SimpleNamespace(update=update),joint_grasp_model=None,_inverse_pose_bank=inverse,_record_stats=lambda *a,**k:None)
    fsm=SimpleNamespace(device='cpu',env=SimpleNamespace(dt=.02),q_open=torch.full((number,),-1.04719755),q_closed=torch.zeros(number),grasp_path=SimpleNamespace(capacity=512),handle_body_idx=0,panel_body_idx=1,handle_joint_idx=0,handle_joint_axis_panel_local=torch.tensor([[1.,0.,0.]]*number),hinge_axis_sign=torch.ones(number),turn_gap_angle=torch.full((number,),.1),hinge_world=torch.zeros(number,3))
    def joint(hyp,actual,*args,**kwargs):
        assert actual.tolist()==[7]
        assert kwargs.get('state_rows') is None
        assert kwargs['control_dt']==.02
        assert hyp is state
        assert hyp['gripper_position'][actual].eq(0).all()
        label=len(joint_calls)+1;joint_calls.append(label)
        endpoint=hyp['ee_pos'][actual].clone();endpoint[:,0]+=.123*label;endpoint[:,2]-=.03
        positions=endpoint[:,None].expand(-1,512,-1).clone()
        positions[:,0]=hyp['ee_pos'][actual]
        seeds=torch.zeros(1,1,6);seeds[:,:,0]=label
        feasible=kwargs['endpoint_filter'](endpoint[:,None],hyp['ee_orn'][actual,None],torch.ones(1,1,dtype=torch.bool),seeds)
        return SimpleNamespace(valid=torch.tensor([not reject_early or label!=1])&feasible[:,0],positions=positions,
            orientations=hyp['ee_orn'][actual,None].expand(-1,512,-1),
            apertures=torch.full((1,512),-.2),lengths=torch.tensor([2]),diagnostics=dict(candidate_label=torch.tensor([label]),attempted_routes=torch.tensor([int((not reject_early or label!=1) and feasible[0,0])],dtype=torch.long)))
    monkeypatch.setattr(precheck,'plan_joint_grasp',joint)
    result=precheck._search_grasp(planner,fsm,state,rows,planner.joint_grasp_model,planner.joint_grasp_scene)
    assert joint_calls == ([1,2,3] if reject_early else [1])
    assert result['valid'].tolist() == ([[False,False,True]] if reject_early else [[True,False,False]])
    assert result['joint_checked'].tolist() == ([[True,True,True]] if reject_early else [[True,False,False]])
    labels=result['diagnostics']['candidate_label'][0].tolist()
    assert labels == ([1,2,3] if reject_early else [1,0,0])
    expected_label=1
    torch.testing.assert_close(post_starts[0],torch.tensor([.1+.123*expected_label,0.,.87]))
    selected_label=3 if reject_early else 1
    torch.testing.assert_close(result['plan'].positions[0,1].float(),torch.tensor([.1+.123*selected_label,0.,.87]))
    assert result['plan'].valid.item()
    for key,value in original.items():assert torch.equal(state[key],value)
