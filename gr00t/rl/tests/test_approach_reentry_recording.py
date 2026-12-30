"""Expert reentry exports the selected path and exact noncontiguous inputs."""
from enum import IntEnum
from types import SimpleNamespace as NS
import numpy as np
import torch


def test_reentry_approach_journal_roundtrip(monkeypatch, tmp_path):
    from gr00t.rl.auto_open import approach_planning as approach, joint_trajectory as joint
    from gr00t.rl.auto_open import stance_sampling, approach_gaze, takeover_plans
    from gr00t.rl.auto_open.dagger_takeover import PushTakeover
    from gr00t.rl.data_collection.planning import PlanningJournal
    from gr00t.rl.robot_control import scene_collision
    class Stage(IntEnum):
        APPROACH_HANDLE = 1
    n, width = 8, 5
    rows = torch.tensor([7, 2])
    roots = torch.zeros(n, 13); roots[:, 0] = torch.arange(n)
    state = dict(root_states=roots, dof_pos=torch.zeros(n, 19),
                 ee_pos=torch.zeros(n, 3), ee_orn=torch.ones(n, 4),
                 ee_reference_cart_world=torch.arange(n*3).reshape(n, 3).double(),
                 ee_reference_orn_quat_world=torch.ones(n, 4).double(),
                 ee_reference_valid=torch.ones(n, dtype=torch.bool),
                 arm_joint_control_mask=torch.zeros(n, dtype=torch.bool))
    env = NS(scene=NS(env_origins=torch.zeros(n, 3)), arm_joint_ids=torch.arange(6),
             ee_goal_center_offset=torch.zeros(n,3),
             dof_pos_limits=torch.zeros(19, 2), dt=.02,
             arm_joint_safety_targets=torch.arange(n*6).reshape(n, 6))
    journal = PlanningJournal()
    fsm = NS(num_envs=n, device='cpu', stage=torch.ones(n, dtype=torch.long), Stage=Stage, env=env)
    planner = NS(planning_journal=journal)
    poses = torch.arange(n*width*3).reshape(n, width, 3).float()
    joints = torch.zeros(n, width, 6)
    lengths = torch.tensor([5, 5, 3, 5, 5, 5, 5, 4])
    valid = torch.ones(n, dtype=torch.bool); valid[2] = False
    goals = torch.zeros(n, 1, 3)
    solution = NS(valid=valid, goal=goals[:, 0], timeline=NS(poses=poses, length=lengths),
                  commands=joints, report=dict(body_route_candidates=torch.ones(n),
                                              candidate_budget_exhausted=~valid))
    req = NS(checker=object(), ee_start=None, admitted_mask=torch.ones(n, 1, dtype=torch.bool))
    req.goal_clearance_cost=torch.linspace(0, 1, n)[:,None]
    req.goal_clearance_lower_m=torch.linspace(.05, .1, n)[:,None]
    monkeypatch.setattr(stance_sampling, 'JointStanceDistribution', lambda *a: NS(count=torch.ones(n)))
    monkeypatch.setattr(approach, 'sample_approach_goals', lambda *a: (goals, dict(candidate_generated=torch.ones(n, 1, dtype=torch.bool))))
    monkeypatch.setattr(approach, 'approach_scene_collision', lambda *a, **k: None)
    monkeypatch.setattr(approach_gaze, 'approach_gaze_task', lambda *a: {})
    monkeypatch.setattr(scene_collision, 'scene_ground_heights', lambda env: torch.zeros(n))
    monkeypatch.setattr(joint, 'make_request', lambda *a, **k: req)
    monkeypatch.setattr(joint, 'plan_joint_routes', lambda r: solution)
    monkeypatch.setattr(joint, 'ee_paths', lambda *a: (poses.clone(), torch.ones(n, width, 4)))
    monkeypatch.setattr(takeover_plans, 'invalidate_expert_motion', lambda *a: None)
    def replan(self, step, fsm, planner, state, rows):
        approach.plan_approach(env, state, torch.zeros(n, 2), torch.tensor([[1., 0.]]).expand(n, -1),
            torch.zeros(n, 2), torch.arange(n), standoff=torch.zeros(n),
            handle_center=torch.zeros(n, 3), motion='push')
    monkeypatch.setattr(PushTakeover, '_resume', replan)
    takeover = PushTakeover(range(n), 0, 0, lambda event: None)
    takeover.resume(224, fsm, planner, state, rows)
    # Clones must survive later command-buffer reuse.
    state['ee_reference_cart_world'].zero_(); poses.zero_()
    episodes = journal.episodes(n)
    assert episodes[0] == []
    for row in rows.tolist():
        record = episodes[row][0]
        assert record['frame_index'] == 224 and record['label'] == 'dagger_expert_reentry'
        assert record['inputs']['root_states'].shape == (13,)
        assert record['inputs']['root_states'][0] == row
        np.testing.assert_array_equal(record['inputs']['ee_reference_cart_world'], np.arange(row*3, row*3+3))
        assert record['inputs']['arm_actuator']['arm_joint_ids'].shape == (6,)
        np.testing.assert_allclose(np.abs(record['searches'][0]['parameters']['base_facing_yaw_world']), np.pi, atol=1e-6)
        np.testing.assert_allclose(record['searches'][0]['scores']['extra_clearance_cost'], [row/(n-1)], atol=1e-6)
        assert len(record['trajectories']) == 1
        path = record['trajectories'][0]
        assert bool(path['accepted']) == bool(valid[row])
        assert set(path['channels']) == {'base_pose_world_xy_yaw_rad', 'arm_joints_rad', 'ee_position_world_m', 'ee_orientation_world_wxyz', 'ee_position_hi_command_m', 'ee_orientation_hi_wxyz'}
        assert path['channels']['base_pose_world_xy_yaw_rad'].shape == (int(lengths[row]), 3)
        assert path['channels']['base_pose_world_xy_yaw_rad'][0, 0] == row*width*3
        from gr00t.rl.data_collection.episode import EpisodeData, EpisodeWriter, EpisodeReader
        directory = tmp_path / str(row)
        episode = EpisodeData(episode_index=0, seed=row, planning=episodes[row],
            observation_state=np.zeros((1, 58)), action=np.zeros((1, 25)),
            raw_audit=dict(frame_index=np.array([0]), sim_time_ns=np.array([0]), task_stage=['APPROACH_HANDLE']))
        EpisodeWriter(directory).write(episode, reasons=['offline_test'])
        restored = EpisodeReader(directory).records('planning')[0]
        np.testing.assert_array_equal(restored['searches'][0]['scores']['horizontal_clearance_score_floor_m'], record['searches'][0]['scores']['horizontal_clearance_score_floor_m'])
        np.testing.assert_array_equal(restored['inputs']['ee_reference_cart_world'], record['inputs']['ee_reference_cart_world'])
        for key, value in path['channels'].items():
            np.testing.assert_array_equal(restored['trajectories'][0]['channels'][key], value)
