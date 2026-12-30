"""Pick scene adapters and station sampling over the shared robot route planner."""

import torch

from gr00t.rl.pick.approach_station import approach_station
from gr00t.rl.robot_control.motion_planning import RobotPoseCollision, sample_pose_routes
from gr00t.rl.robot_control.scene_collision import CompositeSceneCollision, MeshSceneCollision, DistanceScene
from gr00t.rl.robot_control.locomotion_geometry import locomotion_state, GroundClipScene
from gr00t.rl.robot_control.pose_collision import approach_pose_collision_margin
from gr00t.rl.robot_control.triangle_collision import TriangleCollision


def scene_collision(geometry, ground_z, *, include_robot=False):
    # A base-mounted basket moves with the robot, rather than staying at its
    # current world pose as an environmental obstacle. Gaze checks own self-clearance.
    if not include_robot:
        geometry = getattr(geometry, "route_environment",
                           getattr(geometry, "nonrobot_geometry", geometry))
    if hasattr(geometry, "components"):
        return CompositeSceneCollision(
            [scene_collision(part, ground_z, include_robot=include_robot) for part in geometry.components]
        )
    meshes = []
    for mesh in geometry.geometries:
        cached = getattr(mesh, "_pose_collision", None)
        if cached is None:
            if hasattr(mesh, "mesh"):
                cached = TriangleCollision.__new__(TriangleCollision)
                # mesh is a read-only property backed by the optional BVH cache.
                # Reuse this scene's existing BVH without rebuilding its surface.
                cached._acceleration_cache = None
                cached._mesh, cached.device = mesh.mesh, mesh.device
                cached.points, cached.indices = mesh.points, mesh.faces
                cached.face_groups=torch.empty(0,device=mesh.device,dtype=torch.int32)
                cached.group_count=0
            else:
                triangles = mesh.points[mesh.faces.long().reshape(-1, 3)]
                cached = TriangleCollision(triangles, mesh.device)
            labels = getattr(mesh, "labels", None)
            cached.floor_faces = (
                torch.empty(0, device=mesh.device, dtype=torch.int32)
                if labels is None else (labels == 0).to(dtype=torch.int32).reshape(-1).contiguous()
            )
            identities=getattr(mesh,'support_ids',None)
            if identities is not None and (identities>0).any():
                # Static scene loading already retains object-instance IDs.
                # Reuse them; an unlabelled all-zero mesh remains strict.
                cached.face_groups=identities.to(dtype=torch.int32).reshape(-1).contiguous()
                cached.group_count=int(cached.face_groups.max().item())+1
            mesh._pose_collision = cached
        meshes.append(cached)
    indices=geometry.scene_indices
    present=getattr(geometry,'present',None)
    if present is not None:
        # An absent per-row object must not become a ghost obstacle at the
        # padding frame when adapting a batched geometry for distance queries.
        indices=torch.where(present.bool(),indices,-1)
    return MeshSceneCollision(meshes,indices,geometry.origins,geometry.orientations,ground_z)


def plan_pick_approach(
    env, state, geometry, ground_z, rows, start, initial_xy, target_xy, height, seeds, base_points, *, carried_corners=None
):
    all_rows = torch.arange(len(state['root_states']),device=rows.device)
    predicted = locomotion_state(env,state,all_rows)
    obstacles = DistanceScene(GroundClipScene(scene_collision(geometry, ground_z),ground_z))
    checker = RobotPoseCollision.from_env(env,predicted,obstacles,ground_z=ground_z)
    checker.margin = approach_pose_collision_margin(state['root_states'])
    carried = carried_corners if carried_corners is not None else getattr(geometry, "carried_corners", None)
    if carried is not None:
        from gr00t.rl.robot_control.pose_collision import rotate_z
        carried = carried.to(checker.corners)
        relative = carried - state["root_states"][:, None, None, :3].to(carried)
        local = rotate_z(relative, -checker.departure_start[:, None, None, 2])
        checker.corners = torch.cat((checker.corners, local), 1)
        checker.nonfoot = torch.cat((
            checker.nonfoot,
            torch.ones(carried.shape[1], device=carried.device, dtype=torch.bool),
        ))
        checker.radius = checker.corners[..., :2].norm(dim=-1).amax((1, 2))

    def sample(pending, attempt):
        destination, diagnostics = approach_station(
            initial_xy[pending],
            target_xy[pending],
            height[pending],
            seeds[pending],
            base_points,
            attempt=attempt,
        )
        return destination, {
            key: value for key, value in diagnostics.items() if torch.is_tensor(value)
        }

    return sample_pose_routes(checker, rows, start, sample, max_attempts=50)
