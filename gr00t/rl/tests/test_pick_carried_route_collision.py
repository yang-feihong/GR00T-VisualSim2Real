"""Basket self-contact is allowed; carried bodies still collide with the room."""

from types import SimpleNamespace

import torch

from gr00t.rl.pick import approach_collision
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


def test_fifty_routes_allow_payload_self_contact_but_check_its_swept_room_collision(monkeypatch):
    count = 50
    roots = torch.zeros(count, 13)
    roots[:, 2:4] = torch.tensor([1., 1.])
    signs = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    carried = roots[:, None, None, :3] + signs[None, None] * .10
    carried[..., 0] += .15  # Deliberate overlap with the robot's own box.
    room = object()
    geometry = SimpleNamespace(route_environment=room, carried_corners=carried)
    model = SimpleNamespace(
        half=torch.tensor([[.20, .20, .20]]),
        nonfoot=torch.ones(1, dtype=torch.bool),
        local_boxes=lambda joints: (
            torch.zeros(count, 1, 3), torch.eye(3).expand(count, 1, 3, 3),
        ),
    )
    env = SimpleNamespace(_shared_robot_collision_model=model,arm_joint_ids=torch.tensor([0]))
    state = {'root_states': roots, 'dof_pos': torch.zeros(count, 1)}
    obstacle = BoxSceneCollision(
        torch.tensor([[[1.29, 0, 1.]]]).expand(count, -1, -1),
        torch.eye(3).expand(count, 1, 3, 3),
        torch.full((count, 1, 3), .03),
    )

    def scene(geometry_input, ground):
        assert geometry_input is geometry
        # Exercise the real adapter's selection of environment rather than contents.
        selected = getattr(geometry_input, 'route_environment', geometry_input)
        assert selected is room
        return obstacle

    monkeypatch.setattr(approach_collision, 'scene_collision', scene)
    rows = torch.arange(count)
    start = torch.zeros(count, 3)

    def routes(checker, selected, initial, sampler, **kwargs):
        assert checker.corners.shape == (count, 2, 8, 3)
        assert checker.clear(rows, start).all()
        moved = start.clone()
        moved[:, 0] = 1.
        # Robot ends at 1.20 with 6cm room clearance; the payload reaches
        # 1.25 and violates the same 5cm clearance.
        assert not checker.clear(rows, moved).any()
        checker.corners = checker.corners[:, :1]
        checker.nonfoot = checker.nonfoot[:1]
        assert checker.clear(rows, moved).all()
        return initial, initial[:, None], torch.ones(count, dtype=torch.bool), {}

    monkeypatch.setattr(approach_collision, 'sample_pose_routes', routes)
    approach_collision.plan_pick_approach(
        env, state, geometry, torch.zeros(count), rows, start, start[:, :2],
        torch.ones(count, 2), torch.zeros(count), rows, signs.float(),
    )


def test_scene_adapter_uses_basket_route_environment(monkeypatch):
    room = SimpleNamespace(geometries=[], scene_indices=torch.zeros(1, dtype=torch.long),
                           origins=torch.zeros(1, 3), orientations=None)
    geometry = SimpleNamespace(route_environment=room, nonrobot_geometry=object())
    adapted = approach_collision.scene_collision(geometry, torch.zeros(1))
    assert adapted.origins.shape == (1, 3)
    assert adapted.geometries == []
