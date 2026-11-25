"""Reuse room and object BVHs; bind current and predicted basket frames on the GPU."""

import math
import torch

from gr00t.rl.scene.batched_geometry import BatchedCompositeGeometry, BatchedSceneGeometry
from gr00t.rl.pick.scene_object_geometry import SceneObjectGeometryBatch, bind_rigid_frames, load_collider_mesh


class BatchedBasketPlanningGeometry(BatchedCompositeGeometry):
    def __init__(self, nonrobot, basket_world, basket_model, *, route_environment=None,
                 carried_corners=None):
        super().__init__((nonrobot, basket_world))
        self.nonrobot_geometry = nonrobot
        self.basket_world = basket_world
        self.basket_model = basket_model
        # Basket contents are carried bodies, not fixed world obstacles.
        self.route_environment = nonrobot if route_environment is None else route_environment
        self.carried_corners = carried_corners

    def select(self, rows):
        return type(self)(
            self.nonrobot_geometry.select(rows), self.basket_world.select(rows), self.basket_model,
            route_environment=self.route_environment.select(rows),
            carried_corners=None if self.carried_corners is None else self.carried_corners[rows],
        )

    def at_robot_roots(self, roots):
        """One shared-BVH view per predicted pose; the mounted basket follows its base."""
        samples = math.prod(roots.shape[1:-1])
        rows = torch.arange(roots.shape[0], device=roots.device).repeat_interleave(samples)
        basket = self.basket_world.select(rows)
        poses = roots.reshape(-1, roots.shape[-1])
        bind_rigid_frames(basket, poses[:, :3], poses[:, 3:7])
        return BatchedCompositeGeometry((self.nonrobot_geometry.select(rows), basket))


class BasketGeometryBatch(SceneObjectGeometryBatch):
    """Load immutable asset metadata once, then update only device pose tensors."""

    def __init__(self, controllers, *, mesh_loader=load_collider_mesh):
        super().__init__(
            [c.episode for c in controllers],
            BatchedSceneGeometry.from_views([c.static_scene for c in controllers]),
            mesh_loader=mesh_loader,
        )
        device = self.rooms.device
        origins = torch.zeros(self.count, 3, device=device)
        model = controllers[0].basket
        self.basket = BatchedSceneGeometry(
            [model.geometry], torch.zeros(self.count, dtype=torch.long, device=device), origins
        )
        self.geometry = BatchedBasketPlanningGeometry(
            self.nonrobot_geometry, self.basket, model, route_environment=self.rooms
        )

    def update(self, state):
        super().update(state)
        roots = state["root_states"]
        self._bind(self.basket, roots[:, :3], roots[:, 3:7])
        if "object_state" in state:
            # Bind target and every configured payload slot using their measured
            # poses. The shared robot route checker sweeps these boxes with the
            # base against the room, without testing robot/payload self-contact.
            super().with_target(state)
            from gr00t.rl.robot_control.planning_geometry import _quat_rotate

            signs = roots.new_tensor(
                [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
            ).bool()
            corners = []
            for view in (self.target, *self.props):
                bounds = torch.stack([
                    torch.where(signs, mesh.points.amax(0), mesh.points.amin(0))
                    for mesh in view.geometries
                ])[view.scene_indices]
                world = _quat_rotate(view.orientations[:, None], bounds) + view.origins[:, None]
                world = torch.where(view.present[:, None, None].bool(), world, roots[:, None, :3])
                corners.append(world)
            self.geometry.carried_corners = torch.stack(corners, 1)
        return self.geometry

    def with_target(self, state):
        """Bind the target collider for release/entry checks without rebuilding a BVH."""
        nonrobot, target = super().with_target(state)
        geometry = BatchedBasketPlanningGeometry(
            nonrobot,
            self.basket,
            self.geometry.basket_model,
            route_environment=self.rooms,
            carried_corners=self.geometry.carried_corners,
        )
        return geometry, target
