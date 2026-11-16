"""Offline contracts for whole-chain, bounded target resampling."""
from types import SimpleNamespace
import torch
import pytest
from gr00t.rl.auto_open import coupled_approach as coupled
from gr00t.rl.robot_control import pose_collision as poses
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory


def test_resample_complete_chain_and_preserve_accepted_rows(monkeypatch):
    n = 3
    roots = torch.zeros(n,13); roots[:,3] = 1
    state = dict(root_states=roots,dof_pos=torch.zeros(n,6))
    env = SimpleNamespace(device='cpu',arm_joint_ids=list(range(6)),dt=.02)
    seen = []

    def body(checker, rows, start, goal):
        # Row 2's first target fails the dog planner, so arm must not see it.
        valid = ~((rows == 2) & (goal[:,0] == 1))
        return goal[:,None].expand(-1,4,-1).clone(), valid, dict(
            endpoint_clear=valid,route_variant=torch.zeros(len(rows),dtype=torch.long))

    def arm(env, state, goal, routes, body_valid, obstacles, *, rows):
        seen.append((rows.clone(),goal.clone()))
        # Row 0 succeeds first; row 1 needs a new target; row 2 always fails.
        valid = (rows == 0) | ((rows == 1) & (goal[:,0] == 2))
        timeline = BasePoseTrajectory(len(rows),'cpu')
        timeline.install(torch.arange(len(rows)),torch.zeros(len(rows),3),routes,.02)
        env.coupled_approach_ee_positions = goal[:,None].expand(-1,4096,-1).clone()
        env.coupled_approach_ee_orientations = torch.ones(len(rows),4096,4)*goal[:,0,None,None]
        commands = goal[:,0,None,None].expand(-1,4096,6).clone()
        return timeline,commands,valid,dict(arm_dense_valid=valid,arm_initial_clear=torch.zeros_like(valid),arm_endpoint_available=torch.zeros_like(valid))

    monkeypatch.setattr(poses,'plan_pose_routes',body)
    monkeypatch.setattr(poses,'search_pose_routes',lambda checker,rows,start,goal,**kw:
                        (goal[:,None].expand(-1,64,-1).clone(),torch.zeros(len(rows),dtype=torch.bool)))
    monkeypatch.setattr(coupled,'plan_arm',arm)
    accept = coupled.CoupledRouteAcceptance(env,state,object())
    def sample(rows, attempt):
        return torch.tensor([float(attempt+1),0.,0.]).expand(len(rows),-1).clone(), {}
    goal,route,valid,record = poses.sample_pose_routes(
        SimpleNamespace(clear=lambda rows,start:torch.ones(len(rows),dtype=torch.bool)),
        torch.arange(n),torch.zeros(n,3),sample,max_attempts=3,route_acceptor=accept)
    timeline,commands,arm_valid,report = accept.finish()
    assert valid.tolist() == [True,True,False]
    assert torch.equal(valid,arm_valid)
    assert record['sampling_attempts'].tolist() == [1,2,3]
    assert report['body_route_candidates'].tolist() == [1,2,2]
    assert report['arm_plan_rejections'].tolist() == [0,1,2]
    assert [rows.tolist() for rows,_ in seen] == [[0,1],[1,2],[2]]
    assert goal[:2,0].tolist() == [1.,2.]
    assert commands[:,0,0].tolist() == [1.,2.,3.]
    assert env.coupled_approach_ee_positions[:,0,0].tolist() == [1.,2.,3.]
    assert timeline.poses[0,timeline.length[0]-1,0] == 1
    assert timeline.poses[1,timeline.length[1]-1,0] == 2
    assert not state['dof_pos'].any()
    assert torch.equal(state['root_states'],roots)


def test_fallback_route_also_requires_arm_acceptance(monkeypatch):
    monkeypatch.setattr(poses,'plan_pose_routes',lambda checker,rows,start,goal:
        (goal[:,None].expand(-1,4,-1),torch.zeros(len(rows),dtype=torch.bool),
         dict(endpoint_clear=torch.ones(len(rows),dtype=torch.bool),route_variant=rows)))
    monkeypatch.setattr(poses,'search_pose_routes',lambda checker,rows,start,goal,**kw:
        (goal[:,None].expand(-1,64,-1),torch.ones(len(rows),dtype=torch.bool)))
    calls = []
    def reject(rows,goal,route):
        calls.append(rows.tolist())
        return torch.zeros(len(rows),dtype=torch.bool)
    _,_,valid,record = poses.sample_pose_routes(
        SimpleNamespace(clear=lambda rows,start:torch.ones(len(rows),dtype=torch.bool)),
        torch.arange(2),torch.zeros(2,3),
        lambda rows,attempt:(torch.ones(len(rows),3),{}),max_attempts=2,route_acceptor=reject)
    assert calls == [[0,1]]
    assert not valid.any()
    assert record['sampling_attempts'].tolist() == [2,2]


def test_arm_pending_subset_maps_collision_queries_to_original_environment(monkeypatch):
    from gr00t.rl.tests.test_coupled_approach import fixture
    original = coupled.plan_arm
    queried = []
    def selected(env,state,goal,routes,valid,obstacles):
        clear = obstacles.clear
        def observe(rows,corners,**kwargs):
            queried.extend(rows.tolist())
            return clear(rows,corners,**kwargs)
        obstacles.clear = observe
        return original(env,state,goal[1:],routes[1:],valid[1:],obstacles,rows=torch.tensor([1]))
    monkeypatch.setattr(coupled,'plan_arm',selected)
    timeline,commands,valid,report = fixture(monkeypatch,2.)
    assert valid.tolist() == [True]
    assert timeline.length.tolist() == [26]
    assert queried and set(queried) == {1}


@pytest.mark.parametrize('planning_dtype', [torch.float32, torch.float64])
def test_local_retiming_updates_both_base_and_executed_ee_clock(monkeypatch, planning_dtype):
    from gr00t.rl.auto_open import coupled_timing
    roots=torch.zeros(1,13);roots[:,3]=1
    state=dict(root_states=roots,dof_pos=torch.zeros(1,6))
    env=SimpleNamespace(device='cpu',arm_joint_ids=list(range(6)),dt=.02)
    def nominal(env,state,goal,routes,body_valid,obstacles,*,rows):
        timeline=BasePoseTrajectory(1,'cpu')
        timeline.install(torch.tensor([0]),torch.zeros(1,3),routes,.02)
        env.coupled_approach_ee_positions=torch.zeros(1,4096,3)
        env.coupled_approach_ee_orientations=torch.zeros(1,4096,4)
        no=torch.zeros(1,dtype=torch.bool);yes=~no
        return timeline,torch.zeros(1,4096,6,dtype=planning_dtype),no,dict(arm_initial_clear=yes,arm_endpoint_available=yes,
            arm_graph_valid=no.clone(),arm_joint_speed_valid=yes.clone(),arm_dense_valid=no.clone(),
            arm_retraction_m=torch.zeros(1,dtype=planning_dtype),arm_peak_retraction_m=torch.zeros(1,dtype=planning_dtype),base_path_frames=timeline.length)
    base=torch.tensor([[0.,0.,0.],[.0025,0.,0.],[.005,0.,0.]])
    joints=torch.zeros(3,6);joints[:,0]=torch.tensor([0.,-.01,-.02])
    def timing(env, state, rows, poses, lengths, obstacles):
        assert rows.tolist() == [0]
        output = poses.clone(); output[:, :3] = base; output[:, 3:] = base[-1]
        command = torch.zeros(1, poses.shape[1], 6)
        command[:, :3] = joints; command[:, 3:] = joints[-1]
        return SimpleNamespace(valid=torch.tensor([True]), poses=output, joints=command,
            lengths=torch.tensor([3]), endpoint_retraction_m=torch.tensor([.02]),
            peak_retraction_m=torch.tensor([.02]), extra_time_s=torch.tensor([.02]))
    def ee(roots,timeline,commands):
        positions=timeline.poses.clone();positions[:,:,2]=commands[:,:,0]
        return positions,torch.ones(1,4096,4)
    monkeypatch.setattr(coupled,'plan_arm',nominal)
    monkeypatch.setattr(coupled_timing,'plan_local_timing',timing)
    monkeypatch.setattr(coupled,'ee_paths',ee)
    accept=coupled.CoupledRouteAcceptance(env,state,object())
    assert accept(torch.tensor([0]),base[-1:],base[-1:][None]).tolist()==[True]
    timeline,commands,valid,report=accept.finish()
    assert timeline.length.tolist()==[3]
    torch.testing.assert_close(timeline.poses[0,:3],base)
    torch.testing.assert_close(commands[0,:3],joints)
    torch.testing.assert_close(env.coupled_approach_ee_positions[0,:3,0],base[:,0])
    torch.testing.assert_close(env.coupled_approach_ee_positions[0,:3,2],joints[:,0])
    assert report['local_timing_successes'].tolist()==[1]
    assert report['arm_plan_rejections'].tolist()==[0]
    assert report['arm_nominal_graph_valid'].tolist()==[False]


def test_local_timing_is_one_batch_call_and_keeps_failed_rows(monkeypatch):
    from gr00t.rl.auto_open import coupled_timing
    n = 4
    roots = torch.zeros(n, 13); roots[:, 3] = 1
    state = dict(root_states=roots, dof_pos=torch.zeros(n, 6))
    env = SimpleNamespace(device='cpu', arm_joint_ids=list(range(6)), dt=.02)
    calls = []

    def nominal(env, state, goal, routes, body_valid, obstacles, *, rows):
        timeline = BasePoseTrajectory(len(rows), 'cpu')
        timeline.install(torch.arange(len(rows)), torch.zeros(len(rows), 3), routes, .02)
        env.coupled_approach_ee_positions = timeline.poses.clone()
        env.coupled_approach_ee_orientations = torch.zeros(len(rows), 4096, 4)
        valid = rows == 1
        return timeline, torch.zeros(len(rows), 4096, 6), valid, dict(
            arm_initial_clear=~valid, arm_endpoint_available=~valid,
            arm_graph_valid=valid.clone(), arm_joint_speed_valid=valid.clone(), arm_dense_valid=valid.clone(),
            arm_retraction_m=torch.zeros(len(rows)), arm_peak_retraction_m=torch.zeros(len(rows)),
            base_path_frames=timeline.length)

    def timing(env, state, owners, poses, lengths, obstacles):
        calls.append(owners.tolist())
        assert owners.tolist() == [3, 0, 2]
        output = poses.clone(); output[:, :, 1] = .01
        return SimpleNamespace(valid=torch.tensor([True, False, True]), poses=output,
            joints=torch.ones(3, 4096, 6), lengths=lengths,
            endpoint_retraction_m=torch.tensor([.01, 0, .02]),
            peak_retraction_m=torch.tensor([.02, 0, .03]), extra_time_s=torch.tensor([.04, 0, .06]))

    monkeypatch.setattr(coupled, 'plan_arm', nominal)
    monkeypatch.setattr(coupled_timing, 'plan_local_timing', timing)
    monkeypatch.setattr(coupled, 'ee_paths', lambda roots, timeline, commands:
                        (timeline.poses.clone(), torch.zeros(len(roots), 4096, 4)))
    accept = coupled.CoupledRouteAcceptance(env, state, object())
    rows = torch.tensor([3, 1, 0, 2]); goal = torch.tensor([[.02, 0, 0]]).expand(n, -1)
    valid = accept(rows, goal, goal[:, None])
    assert calls == [[3, 0, 2]]
    assert valid.tolist() == [True, True, False, True]
    timeline, commands, valid, report = accept.finish()
    assert report['local_timing_attempts'].tolist() == [1, 0, 1, 1]
    assert report['local_timing_successes'].tolist() == [0, 0, 1, 1]
    assert timeline.poses[1, 0, 1] == 0
    assert timeline.poses[0, 0, 1] == 0
    assert not commands[0].any() and not commands[1].any()
    assert commands[2].all() and commands[3].all()
