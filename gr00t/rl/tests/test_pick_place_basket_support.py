from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick import transfer
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def test_external_release_accepts_same_support_regardless_of_landing_offset():
    # Nearby wrong furniture must fail; distant placement on the correct
    # furniture must pass. A ray hit below an airborne object is not support.
    class Supports:
        def rays(self, origins, targets):
            actual = origins[:, 0] > 0
            self.last_hit_support_ids = torch.where(
                actual, torch.tensor([7, 7, 8, 7]), 7
            )
            self.last_hit_types = torch.full((4,), 5)
            hits = origins.clone()
            hits[:, 2] = 0.5
            normals = torch.zeros_like(hits)
            normals[:, 2] = 1
            return hits, normals, origins[:, 2] - hits[:, 2]

    pose = torch.zeros(4, 13)
    pose[:, 0] = torch.tensor([0.084, 0.5, 0.01, 0.5])
    pose[:, 2] = torch.tensor([0.5, 0.5, 0.5, 0.6])
    pose[:, 3] = 1
    runtime = SimpleNamespace(
        fsm=SimpleNamespace(command_compensation=SimpleNamespace(ground_z=torch.zeros(4))),
        to_basket=False,
        points=torch.zeros(4, 1, 3),
        point_mask=torch.ones(4, 1, dtype=torch.bool),
        external=torch.zeros(4, 3),
        external_z=torch.full((4,), 0.5),
        geometry=Supports(),
    )
    assert transfer.TransferRuntime.placement_supported(
        runtime, {"object_state": pose}
    ).tolist() == [True, True, False, False]


@pytest.mark.parametrize('to_basket', [False, True])
def test_release_uses_actual_support_and_is_independent_of_basket_rim(monkeypatch, to_basket):
    roots = torch.zeros(2, 13)
    roots[:, :3] = torch.tensor([[2., 4., .10], [7., -2., 3.10]])
    roots[:, 3] = 1
    roots[1, 3] = torch.cos(torch.tensor(.1))
    roots[1, 5] = torch.sin(torch.tensor(.1))
    obj = roots.clone()
    state = dict(root_states=roots, ee_pos=roots[:, :3].clone(),
                 ee_orn=torch.tensor([[1., 0., 0., 0.]]).expand(2, -1),
                 object_state=obj, dof_pos=torch.zeros(2, 1))
    center = torch.tensor([.05, .02])
    support_height = torch.tensor([.10])
    basket = SimpleNamespace(floor_lower=torch.tensor([-.10, -.08, .08]),
                             floor_upper=torch.tensor([.20, .12, .10]), rim_z=.4,
                             support=lambda xy: (support_height, torch.ones(1)))
    fsm = SimpleNamespace(num_envs=2, device='cpu', rows=torch.arange(2),
                          env=SimpleNamespace(gripper_joint_ids=[0]),
                          arm_path=SimpleNamespace(capacity=2),
                          command_compensation=SimpleNamespace(ground_z=torch.tensor([0., 3.])))
    points = torch.cartesian_prod(*[torch.tensor([-.02, .02])]*3)[None].expand(2, -1, -1)
    geometry = object()
    runtime = SimpleNamespace(fsm=fsm, points=points, point_mask=torch.ones(2, 8, dtype=torch.bool),
                              basket=basket, to_basket=to_basket, external_top=torch.ones(2, dtype=torch.bool),
                              external=torch.tensor([[8., 4., .5], [9., 3., 3.7]]),
                              external_z=torch.tensor([.45, 3.65]), place_goal=torch.zeros(2, 3),
                              scene=lambda coordinator, state: geometry)
    model = SimpleNamespace(_release_closing_sweep=torch.tensor([[-.01, -.01, -.01], [.01, .01, .01]]))
    coordinator = SimpleNamespace(controllers=[SimpleNamespace(collision=model)])
    captured = []
    original = transfer.release_pose
    class CapturedRelease(Exception):
        pass
    def inspect(state, held, mask, destination, surface, q, collision, *args, **kwargs):
        end, _ = original(state, held, mask, destination, surface, q, collision, *args, **kwargs)
        captured.append((destination.clone(), surface.clone(), end.clone()))
        raise CapturedRelease
    monkeypatch.setattr(transfer, 'release_pose', inspect)
    for rim in [.4, 1.4]:
        basket.rim_z = rim
        with pytest.raises(CapturedRelease):
            transfer.plan_place_batch(runtime, coordinator, state, torch.arange(2))
    if to_basket:
        local = torch.tensor([center[0], center[1], support_height[0]]).expand(2, -1)
        expected = _quat_rotate(roots[:, 3:7], local) + roots[:, :3]
        torch.testing.assert_close(captured[0][0], expected)
        torch.testing.assert_close(captured[0][1], expected[:, 2])
    else:
        torch.testing.assert_close(captured[0][0], runtime.external)
        torch.testing.assert_close(captured[0][1], runtime.external_z)
    for before, after in zip(captured[0], captured[1]):
        torch.testing.assert_close(before, after)
    assert (captured[0][2][:, 2] >= fsm.command_compensation.ground_z.double()+.30).all()
