"""Prediction snapshots must not advance the real actuator or its filters."""
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.vwb_input_model import VWBInputModel, VWBInputModelFactory


def environment(monkeypatch):
    # Goals use an injected pure transform. The SDK import is stubbed because
    # importing the full robot environment requires a running SimulationApp.
    sdk = ModuleType('legged_gym.envs.manip_loco.manip_loco')
    sdk.cart2sphere = torch.zeros_like
    sdk._compute_ee_goal_pose_from_ref = lambda q, o, center, local, *unused: (o + center + local, None)
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)

    class Filter:
        def __init__(self):
            self.stages = torch.zeros(2, 3)
            self.valid = torch.ones(2, dtype=torch.bool)

        def update(self, time, measured):
            self.stages.add_(1)
            self.valid.zero_()
            return measured + measured.new_tensor([.01, 0, 0])

    root = torch.tensor([[0., 0, .5], [1., 0, .5]])
    quaternion = torch.tensor([[1., 0, 0, 0]]).expand(2, -1).clone()
    bodies = torch.zeros(2, 1, 13)
    bodies[:, 0, :3] = root + torch.tensor([.5, 0, .1])
    bodies[:, 0, 3:7] = quaternion
    jacobian = torch.eye(6).expand(2, 1, -1, -1).clone()
    cfg = SimpleNamespace(
        goal_ee=SimpleNamespace(ik_damping=.05, teleop_ik_orientation_gain=1.),
        env=SimpleNamespace(teleop_ee_goal_x_limit=[-.5, 1.],
                            teleop_ee_goal_y_limit=[-.7, .7],
                            teleop_ee_goal_z_limit=[-.75, .6]),
    )
    return SimpleNamespace(
        cfg=cfg, num_dofs=6, gripper_idx=0, arm_joint_ids=torch.arange(6),
        dof_pos=torch.arange(12).reshape(2, 6).float() * .01,
        dof_pos_limits=torch.tensor([[-2., 2.]]).expand(6, -1).clone(),
        robot=SimpleNamespace(
            data=SimpleNamespace(root_pos_w=root, body_state_w=bodies),
            root_physx_view=SimpleNamespace(get_jacobians=lambda: jacobian),
        ),
        base_quat=quaternion, _trunk_control_filter=Filter(),
        get_invariant_goal_reference_origin=lambda: torch.zeros_like(root),
        global_steps=7, dt=.02, uses_goal_height_reference_mask=False,
        ee_goal_center_offset=torch.tensor([[.22, 0, .7]]).expand(2, -1).clone(),
        arm_induced_pitch=0., teleop_raw_ee_goal_cart=torch.zeros(2, 3),
    )


def test_snapshot_clones_live_state_and_uses_private_prediction_callbacks(monkeypatch):
    env = environment(monkeypatch)
    calls = {}

    def public(q, origin, center, local, *unused):
        calls['local'] = local.clone()
        return origin + center + local, None

    def ik(jacobian, error, joints, limits, damping):
        calls['ik_joints'] = joints.clone()
        calls['damping'] = damping
        return torch.zeros_like(joints)

    before = env.dof_pos.clone()
    model = VWBInputModel(env, ik_solver=ik, public_transform=public)
    assert torch.equal(env._trunk_control_filter.stages, torch.zeros(2, 3))
    assert env._trunk_control_filter.valid.all()
    assert model.filter.stages.eq(1).all() and not model.filter.valid.any()
    rows = torch.tensor([1])
    local = torch.tensor([[[.2, .01, -.1], [2., -.01, .9]]])
    original = local.clone()
    q = torch.tensor([[[1., 0, 0, 0], [1., 0, 0, 0]]])
    target, _, goals = model.solve(rows, local, q)
    torch.testing.assert_close(calls['local'], torch.tensor([[.2, .01, -.1], [1., -.01, .6]]))
    torch.testing.assert_close(goals[0], goals[2] - torch.tensor([0., 0, .01]))
    torch.testing.assert_close(goals[1], q, rtol=0, atol=0)
    torch.testing.assert_close(target, before[rows, None].expand(1, 2, 6), rtol=0, atol=0)
    assert calls['damping'] == .05
    torch.testing.assert_close(local, original, rtol=0, atol=0)
    torch.testing.assert_close(env.dof_pos, before, rtol=0, atol=0)
    env.dof_pos.add_(1)
    torch.testing.assert_close(model.q, before, rtol=0, atol=0)


def test_factory_binds_environment_and_damping_without_mutating_filter(monkeypatch):
    env = environment(monkeypatch)
    factory = VWBInputModelFactory(env)
    assert not factory.accelerated and factory.runtime_cold_captures() == (0, 0)
    factory(env)
    assert env._trunk_control_filter.stages.eq(0).all()
    with pytest.raises(ValueError, match='one environment'):
        factory(environment(monkeypatch))
    env.cfg.goal_ee.ik_damping = .1
    with pytest.raises(ValueError, match='damping changed'):
        factory(env)


@pytest.mark.parametrize('masked,automatic', [(False, False), (True, False), (True, True)])
def test_mask_query_matches_original_goals_without_calling_transform(monkeypatch, masked, automatic):
    env = environment(monkeypatch)
    sdk = sys.modules['legged_gym.envs.manip_loco.manip_loco']
    sdk.cart2sphere = lambda x: torch.stack((x.norm(dim=-1), torch.atan2(x[:, 2], x[:, :2].norm(dim=-1)), torch.atan2(x[:, 1], x[:, 0])), -1)
    env.uses_goal_height_reference_mask = masked
    env.cfg.env.teleop_auto_height_reference = automatic
    env.goal_height_follow_mask = torch.tensor([False, True])
    env.arm_mount_yaw_offset = 0.
    env.cfg.goal_ee.sphere_center = SimpleNamespace(trunk_follow_anchor='arm_base')
    env.arm_base_offset = env.ee_goal_center_offset.clone()
    env.arm_waist_offset = env.arm_base_offset.clone()
    env.arm_shoulder_offset = env.arm_base_offset.clone()
    calls = []
    def transform(q, origin, center, local, *unused):
        calls.append(1)
        return origin + center + local, None
    model = VWBInputModel(env, public_transform=transform)
    rows = torch.tensor([1, 0])
    local = torch.tensor([[[-2., 2., .8], [2., .01, -.9]], [[-.3, 0., 0.], [.1, 0., 0.]]])
    original = local.clone()
    quaternion = torch.tensor([1., 0., 0., 0.]).expand(2, 2, 4).clone()
    expected = model.goals(rows, local, quaternion)[3]
    assert len(calls) == 1
    actual = model.follow_mask(rows, local)
    assert len(calls) == 1
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(local, original, atol=0, rtol=0)
    semantic = (torch.tensor([[True, False], [True, False]]) if masked and automatic
                else env.goal_height_follow_mask[rows, None].expand(2, 2) if masked
                else torch.zeros(2, 2, dtype=torch.bool))
    assert torch.equal(actual, semantic)
    assert torch.equal(env._trunk_control_filter.stages, torch.zeros(2, 3))
