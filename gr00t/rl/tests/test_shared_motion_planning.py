"""Shared planners accept task-owned geometry without importing either task."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control import ee_planning, joint_planning, motion_planning, pose_collision


def test_common_entry_exports_canonical_implementations_without_task_dependencies():
    assert motion_planning.plan_ee_path is ee_planning.plan_ee_path
    assert motion_planning.plan_joint_path is joint_planning.plan_joint_path
    assert motion_planning.sample_pose_routes is pose_collision.sample_pose_routes
    for module in (motion_planning, ee_planning, joint_planning, pose_collision):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('gr00t.rl.pick', 'gr00t.rl.auto_open'))
            elif isinstance(node, ast.Import):
                assert all(not alias.name.startswith(('gr00t.rl.pick', 'gr00t.rl.auto_open'))
                           for alias in node.names)


@pytest.mark.parametrize('carrying', [False, True])
def test_joint_planner_uses_caller_presets_and_local_payload_without_object_state(carrying):
    # No episode, task stage, object world state, simulator or robot actor required.
    roots = torch.tensor([[0., 0., .55, 1., 0., 0., 0.]])
    start = torch.tensor([[0., 1.5, -.8, -.5, 0., 0.]])
    state = dict(root_states=roots, arm_joint_positions=start)
    before = {key: value.clone() for key, value in state.items()}
    goal = start + torch.tensor([[.2, -.1, 0., .1, 0., 0.]])
    payload = torch.tensor([[[.01, .02, .03], [-.01, -.02, -.03]]])
    queries = []

    class Scene:
        def select(self, rows):
            return self

        def rigid_surface_clearance(self, p, q, points, **options):
            torch.testing.assert_close(points, payload.double().expand(len(p), -1, -1))
            queries.append(p.shape)
            return p.new_full(p.shape[:-1], .02)

    collision = SimpleNamespace(
        clearance=lambda scene, roots, joints, **kw: joints.new_full(joints.shape[:-1], .02),
        gripper_pose_clearance=lambda scene, p, q, aperture, **kw: p.new_full(p.shape[:-1], .02),
    )
    commands, path, valid, report = motion_planning.plan_joint_path(
        state, goal, start.new_tensor([[-3., 3.]] * 6), collision, Scene(), .02,
        points=payload, mask=torch.ones(1, 2, dtype=torch.bool), aperture=torch.zeros(1),
        carrying=carrying, capacity=512,
        route_presets=torch.stack((start[0] + .03, start[0] - .03)),
    )
    assert valid.all()
    torch.testing.assert_close(commands[:, 0], start.double())
    torch.testing.assert_close(commands[torch.arange(1), path[2] - 1], goal.double())
    assert bool(queries) == carrying
    assert report['candidate_feasible'].shape == (1, 4)
    for key, value in before.items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)


@pytest.mark.parametrize('goal_angle,expected', [(.3,True),(1.,False)])
def test_joint_contact_grace_uses_rest_to_rest_time_not_geometric_node_count(goal_angle,expected):
    start=torch.tensor([[0.,1.5,-.8,-.5,0.,0.]])
    goal=start.clone(); goal[:,0]=goal_angle
    roots=torch.tensor([[0.,0.,.55,1.,0.,0.,0.]])
    state=dict(root_states=roots,arm_joint_positions=start)
    collision=SimpleNamespace(
        clearance=lambda scene, roots, joints, **kw: torch.where(joints[...,0]<goal_angle*.9,-.001,.01),
        gripper_pose_clearance=lambda scene,p,q,aperture,**kw:p.new_full(p.shape[:-1],.01))
    scene=SimpleNamespace(select=lambda rows: scene)
    _,_,valid,_=joint_planning._plan_preset_candidates(
        state,goal,start.new_tensor([[-3.,3.]]*6),collision,scene,.02,
        points=start.new_zeros(1,1,3),mask=torch.ones(1,1,dtype=torch.bool),
        aperture=torch.zeros(1),carrying=False,capacity=512,
        waypoints=torch.stack((start,goal,goal,goal),1)[:,None],route_presets=torch.stack((start[0],start[0])))
    assert valid.item()==expected
