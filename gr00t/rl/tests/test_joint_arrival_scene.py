"""Distance adapters retained for joint arrival and original mesh queries."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.tests.test_follow_panel import geometry
from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
from gr00t.rl.auto_open.follow_panel import PANEL_ACTUAL_MARGIN


def test_joint_arrival_adapter_excludes_panel_but_keeps_frame():
    from gr00t.rl.auto_open.joint_arrival_scene import JointArrivalScene
    env, state, _ = geometry()
    scene = SimpleNamespace(room=None, mesh_groups=[],
        moving_with_panel=torch.tensor([[True, False]]),
        body=torch.tensor([[[0., 0., .5, 1., 0., 0., 0.],
                            [2., 0., .5, 1., 0., 0., 0.]]]),
        box_groups=[(i, torch.zeros(1, 1, 3), torch.eye(3).expand(1, 1, 3, 3),
                     torch.full((1, 1, 3), .1)) for i in range(2)])
    checker = RobotPoseCollision.from_env(env, state, JointArrivalScene(scene))
    checker.margin = checker.margin.new_tensor(PANEL_ACTUAL_MARGIN)
    assert checker.clear(torch.tensor([0]), torch.zeros(1, 3)).item()
    scene.body[0, 1, 0] = .2
    assert not checker.clear(torch.tensor([0]), torch.zeros(1, 3)).item()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_named_mesh_distance_pairs_match_aggregate_and_keep_both_colliders(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.tests.test_scene_distance_margin import box
    corners, _ = box([0, 0, .5], [.08, .06, .05], device=device)
    # Both triangles collide, so a pair query must not stop after finding the first.
    vertices = corners.new_tensor([[.1,-2,-1],[.1,2,-1],[.1,0,2],
                                  [-.1,-2,-1],[-.1,2,-1],[-.1,0,2]])
    geo = TriangleCollision(vertices, device, face_groups=[0, 1], group_count=2)
    scene = MeshSceneCollision([geo], torch.tensor([0], device=device), corners.new_zeros(1, 3))
    rows = torch.tensor([0], device=device)
    for x in (0., .2, .5):
        cloud = corners[None, None].clone()
        cloud[..., 0] += x
        margin = corners.new_tensor(PANEL_ACTUAL_MARGIN)
        pairs, strict = scene.clear_distance_margin(rows, cloud, margin, return_pairs=True)
        aggregate = scene.clear_distance_margin(rows, cloud, margin)
        assert torch.equal(strict & pairs.all(-1), aggregate)
        if x == 0.:
            assert not pairs.any() and strict.all()
