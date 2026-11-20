"""Sampled stances must pass the execution grasp qualifier unchanged."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open import approach_grasp as module


@pytest.mark.parametrize('fails', [False, True])
def test_planned_terminal_state_uses_complete_qualifier_without_mutating_live(monkeypatch, fails):
    roots = torch.zeros(4, 13, dtype=torch.float64); roots[:, 3] = 1
    roots[:, 7:] = 2
    state = dict(root_states=roots, dof_pos=torch.zeros(4, 8),
        ee_pos=torch.zeros(4, 3), ee_orn=torch.tensor([[1., 0, 0, 0]]*4),
        ee_goal_cart_world=torch.ones(4, 3),
        ee_goal_orn_quat_world=torch.tensor([[1., 0, 0, 0]]*4),
        gripper_command=torch.ones(4, 1), gripper_position=torch.ones(4, 1),
        door_body_state_w=torch.randn(4, 2, 13))
    saved = {k: v.clone() for k, v in state.items()}
    updates = []
    planner = SimpleNamespace(arm_joint_ids=torch.tensor([1,2,3,4,5,6]),
        joint_grasp_scene=SimpleNamespace(update=lambda s: updates.append(s)),
        joint_grasp_lever=SimpleNamespace(update=lambda s: updates.append(s)))
    fsm = SimpleNamespace(env=SimpleNamespace(), q_closed=torch.full((4,), -.1))
    timeline = SimpleNamespace(length=torch.tensor([2,3]), poses=torch.zeros(2, 3, 3))
    timeline.poses[1, 2] = torch.tensor([.8, .3, torch.pi/2])
    positions = torch.randn(2, 3, 3); quats = torch.zeros(2, 3, 4); quats[..., 0] = 1
    commands = torch.randn(2, 3, 6)
    def qualify(p, f, predicted, rows):
        assert p is planner and f is fsm and rows.tolist() == [3]
        torch.testing.assert_close(predicted['root_states'][3, :2].float(), timeline.poses[1, 2, :2])
        torch.testing.assert_close(predicted['root_states'][3, 3:7].float(), torch.tensor([2**-.5, 0., 0., 2**-.5]))
        assert not predicted['root_states'][3, 7:].any()
        torch.testing.assert_close(predicted['dof_pos'][3, 1:7], commands[1, 2])
        for key in ('ee_pos', 'ee_goal_cart_world'):
            torch.testing.assert_close(predicted[key][3], positions[1, 2])
        assert predicted['gripper_command'][3, 0].item() == pytest.approx(-.1)
        assert predicted['door_body_state_w'] is state['door_body_state_w']
        assert predicted['root_states'][0].equal(state['root_states'][0])
        if fails: raise RuntimeError('qualification failed')
        return {'valid': torch.tensor([[False, True]])}
    monkeypatch.setattr(module, 'qualify_pregrasp', qualify)
    accept = module.ApproachGraspAcceptance(planner, fsm, state)
    args = (torch.tensor([3]), timeline, commands, torch.tensor([1]), positions, quats)
    if fails:
        with pytest.raises(RuntimeError): accept(*args)
    else:
        assert accept(*args).tolist() == [True]
    for key in state: torch.testing.assert_close(state[key], saved[key])
    assert len(updates) == 2 and all(s is state for s in updates)


def test_grasp_rejection_resamples_stance_and_keeps_accepted_rows(monkeypatch):
    from gr00t.rl.auto_open import coupled_approach as coupled
    from gr00t.rl.robot_control import pose_collision as poses
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    roots = torch.zeros(2,13); roots[:,3] = 1
    state = dict(root_states=roots, dof_pos=torch.zeros(2,6))
    env = SimpleNamespace(arm_joint_ids=torch.arange(6), dt=.02)
    def arm(env,state,goal,routes,valid,obstacles,*,rows):
        timeline = BasePoseTrajectory(len(rows),'cpu')
        timeline.install(torch.arange(len(rows)), torch.zeros(len(rows),3),routes,.02)
        env.coupled_approach_ee_positions = timeline.poses.clone()
        env.coupled_approach_ee_orientations = torch.zeros(len(rows),4096,4)
        return timeline,torch.zeros(len(rows),4096,6),torch.ones(len(rows),dtype=torch.bool),{
            'arm_endpoint_available': torch.ones(len(rows),dtype=torch.bool)}
    monkeypatch.setattr(coupled,'plan_arm',arm)
    monkeypatch.setattr(poses,'plan_pose_routes',lambda checker,rows,start,goal:
        (goal[:,None],torch.ones(len(rows),dtype=torch.bool),dict(endpoint_clear=torch.ones(len(rows),dtype=torch.bool), route_variant=rows*0)))
    seen=[]
    def grasp(rows,timeline,commands,local,positions,orientations):
        seen.append(rows.tolist())
        end=timeline.poses[local,timeline.length[local]-1,0]
        return (rows==0)|(end>=.02)
    accept=coupled.CoupledRouteAcceptance(env,state,object(),grasp_acceptor=grasp)
    _,_,valid,record=poses.sample_pose_routes(
        SimpleNamespace(clear=lambda rows,start:torch.ones(len(rows),dtype=torch.bool)),
        torch.arange(2),torch.zeros(2,3),
        lambda rows,attempt:(torch.tensor([.01*(attempt+1),0.,0.]).expand(len(rows),-1).clone(),{}),
        max_attempts=2,route_acceptor=accept)
    assert valid.tolist()==[True,True]
    assert seen==[[0,1],[1]]
    assert record['sampling_attempts'].tolist()==[1,2]
    report=accept.finish()[3]
    assert report['arm_plan_rejections'].tolist()==[0,0]
    assert report['grasp_plan_rejections'].tolist()==[0,1]
