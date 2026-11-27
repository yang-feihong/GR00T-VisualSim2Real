from types import SimpleNamespace
import pytest
import torch

from gr00t.rl.robot_control.ee_commands import ee_command_start


def test_mixed_modes_continue_commands_and_only_joint_handoffs_use_measurement():
    state = dict(ee_pos=torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
                 ee_orn=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
                 ee_goal_cart_world=torch.zeros(2, 3),
                 ee_goal_orn_quat_world=torch.tensor([[0., 1., 0., 0.]]).repeat(2, 1),
                 arm_joint_control_mask=torch.tensor([False, True]))
    p, q = ee_command_start(state, torch.arange(2))
    torch.testing.assert_close(p[0], state['ee_goal_cart_world'][0])
    torch.testing.assert_close(q[0], state['ee_goal_orn_quat_world'][0])
    torch.testing.assert_close(p[1], state['ee_pos'][1])
    torch.testing.assert_close(q[1], state['ee_orn'][1])
    state['ee_pos'] += 100
    p2, _ = ee_command_start(state, torch.arange(2))
    torch.testing.assert_close(p2[0], p[0])


def test_missing_cartesian_command_never_silently_uses_measurement():
    state = dict(ee_pos=torch.zeros(1, 3), ee_orn=torch.tensor([[1., 0., 0., 0.]]))
    with pytest.raises(ValueError, match='previous EE command'):
        ee_command_start(state, torch.tensor([0]))
    p, _ = ee_command_start(state, torch.tensor([0]),
                           SimpleNamespace(teleop_arm_joint_control_mask=torch.tensor([True])))
    assert not p.any()


def test_initialization_host_snapshot_obeys_the_same_mode_rule():
    import numpy as np
    state=dict(ee_pos=np.zeros((2,3),dtype=np.float32),
               ee_orn=np.tile([1.,0.,0.,0.],(2,1)).astype(np.float32),
               ee_goal_cart_world=np.ones((2,3),dtype=np.float32),
               ee_goal_orn_quat_world=np.tile([1.,0.,0.,0.],(2,1)).astype(np.float32),
               arm_joint_control_mask=np.array([False,True]))
    p,_=ee_command_start(state,torch.arange(2))
    torch.testing.assert_close(p,torch.tensor([[1.,1.,1.],[0.,0.,0.]]))


def test_soft_handle_distance_cost_prefers_detour_even_when_direct_path_is_clear(monkeypatch):
    from gr00t.rl.robot_control import ee_planning, pose_planning
    monkeypatch.setattr(ee_planning, 'check_edges',
                        lambda state, p0, *args, **kwargs: torch.ones(len(p0), dtype=torch.bool))
    def inverse(p, q, *args, **kwargs):
        return SimpleNamespace(arm_joint_positions=torch.zeros(*p.shape[:2], 6),
                               position_error=torch.zeros_like(p), orientation_error=torch.zeros_like(p))
    monkeypatch.setattr(pose_planning, 'solve_pose_grid', inverse)
    class Geometry:
        def select(self, rows): return self
        def gripper_clearance(self, geometry, p, q, **kwargs):
            return torch.full(p.shape[:2], .1)
    geometry = Geometry()
    q = torch.tensor([[1., 0., 0., 0.]])
    state = dict(ee_pos=torch.tensor([[-.1, 0., 0.]]), ee_orn=q,
                 root_states=torch.zeros(1, 13), arm_joint_positions=torch.zeros(1, 6))
    end = torch.tensor([[.1, 0., 0.]])
    def nodes(*args):
        p = torch.tensor([[[-.08, .08, 0.], [0., .08, 0.], [.08, .08, 0.],
                           [-.06, .1, 0.], [0., .1, 0.], [.06, .1, 0.],
                           [-.04, .12, 0.], [.04, .12, 0.]]])
        return p, q[:, None].expand(-1, 8, -1)
    def cost(owners, p, q, active):
        return 100.*((p[..., 0].abs()<.04) & (p[..., 1].abs()<.04)).to(p)
    p, _, lengths, found = ee_planning.plan_ee_path(
        state, end, q, torch.tensor([[-3., 3.]]).repeat(6, 1), geometry, geometry,
        node_sampler=nodes, node_refiner=None, clearance_cost=cost)
    assert found.all()
    assert lengths[0] > 2
    assert p[0, :lengths[0], 1].max() >= .07999
    torch.testing.assert_close(p[0, 0], state['ee_pos'][0].to(p))
    torch.testing.assert_close(p[0, lengths[0]-1], end[0].to(p))


def test_stow_soft_cost_queries_only_handle_while_hard_checks_keep_entire_scene(monkeypatch):
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.robot_control import ee_planning
    scene = SimpleNamespace(room=object(), mesh_groups=[(0, 'panel'), (1, 'handle'), (2, 'frame')],
                            box_groups=[(i, None, None, None) for i in range(3)])
    seen = []
    class Geometry:
        def __init__(self, scene, rows, model, angles): self.scene = scene
        def select(self, owners): return self
        def positive_clearance(self, p, q, maximum, active):
            seen.append(self.scene)
            return torch.full(p.shape[:2], .01)
    from types import MethodType
    from gr00t.rl.auto_open import gripper_transit_geometry
    monkeypatch.setattr(gripper_transit_geometry, 'GripperTransitGeometry', Geometry)
    full = Geometry(scene, None, None, None)
    def search(local, end, end_q, limits, collision, geometry, *, clearance_cost, **kwargs):
        assert collision is full and geometry is full
        assert collision.scene.room is not None and len(collision.scene.mesh_groups) == 3
        penalty = clearance_cost(torch.tensor([0]), end[:, None], end_q[:, None], torch.ones(1, 1, dtype=torch.bool))
        assert penalty.item() > 0
        return 'route'
    monkeypatch.setattr(ee_planning, 'plan_ee_path', search)
    planner = SimpleNamespace(_retract_geometry=lambda *args: full, retract_scene=scene,
        planning_environment=SimpleNamespace(dt=.02), arm_joint_ids=torch.arange(6),
        joint_limits=torch.zeros(6, 2), joint_grasp_model=object(),
        gpu_stage_constants={'geometry': {'handle_body_idx': 1}})
    planner._retract_handle_geometry = MethodType(GPUStagePlanningMixin._retract_handle_geometry, planner)
    state = dict(ee_pos=torch.zeros(1, 3), ee_orn=torch.tensor([[1., 0., 0., 0.]]),
        ee_goal_cart_world=torch.ones(1, 3), ee_goal_orn_quat_world=torch.tensor([[1., 0., 0., 0.]]),
        root_states=torch.zeros(1, 13), dof_pos=torch.zeros(1, 6), gripper_position=torch.zeros(1, 1))
    assert GPUStagePlanningMixin._retract_route(planner, state, torch.tensor([0]),
        torch.zeros(1, 3), state['ee_orn'], handle_cost=True) == 'route'
    assert seen[0].room is None
    assert seen[0].mesh_groups == [(1, 'handle')]
    assert [x[0] for x in seen[0].box_groups] == [1]
