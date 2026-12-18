"""Task CAD queries with measured rigid bodies and immutable static colliders."""
from gr00t.rl.startup_timing import startup_phase
import hashlib
import numpy as np
import torch
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision, BoxSceneCollision, paired_scene_clear, scene_ground_heights
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def _rigid_owner(prim, root):
    """Nearest physical owner inside the task subtree; None means static."""
    from pxr import UsdPhysics
    while prim and prim.GetPath().HasPrefix(root.GetPath()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
        prim = prim.GetParent()
    return None


class GraspScene:
    @startup_phase('precompute.grasp_collision_scene')
    def __init__(self,env,controllers,state,*,include_handle=False):
        from pxr import Usd,UsdGeom,UsdPhysics
        from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
        from gr00t.rl.auto_open.handle_surfaces import selected_handle_surface_paths
        from gr00t.rl.scene.collision_grid import obstacle_mesh_triangles
        from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes
        from gr00t.rl.robot_control.robot_collision_model import collider_boxes
        from gr00t.rl.robot_control.triangle_collision import TriangleCollision
        stage=env.sim.stage;xc=UsdGeom.XformCache();self.env=env
        ground_z=scene_ground_heights(env)
        self.mesh_groups=[];self.box_groups=[];device=env.device
        # Geometry is immutable for the environment lifetime. Grasp and retract
        # retain separate pose wrappers, but identical surfaces share one BVH.
        if not hasattr(env, '_joint_grasp_mesh_cache'):
            env._joint_grasp_mesh_cache = {}
        lookup = env._joint_grasp_mesh_cache
        from gr00t.rl.auto_open.approach_planning import _door_body_names
        names_by_row=[_door_body_names(env,row) for row in range(env.num_envs)]
        body_count=state['door_body_state_w'].shape[1]
        if any(len(names)!=body_count for names in names_by_row):
            raise ValueError('Door rigid-body names do not match batched body-state layout')
        roots=[stage.GetPrimAtPath(_resolved_door_prim_path(env,row)) for row in range(env.num_envs)]
        bodies=[{p.GetName():p for p in Usd.PrimRange(root)
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)} for root in roots]
        # Physical descendants of the panel rotate with its hinge, independent
        # of scene/asset naming. This is passive geometry-query metadata.
        moving = []
        for root, names, controller in zip(roots, names_by_row, controllers):
            children = {}
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdPhysics.Joint):
                    joint = UsdPhysics.Joint(prim)
                    parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                    if parent and child:
                        children.setdefault(parent[0].name, []).append(child[0].name)
            found = {names[controller.panel_body_idx]}
            for _ in names:
                found |= {child for parent in tuple(found) for child in children.get(parent, ())}
            moving.append([name in found for name in names])
        # A final fixed-pose slot owns static task geometry in root-local space.
        # Keep it in the existing groups so every shared scene consumer sees it,
        # including task-only endpoint scenes that deliberately omit the room.
        self.static_body_index = body_count
        # Static task geometry is rigid geometry whose pose never changes. Keep
        # it in the same root-local frame as every measured body so identical
        # assets share one BVH across environments; the environment offset and
        # the authored placement both live in this constant pose instead.
        # place_environment_origins authors the offset on the USD environment
        # parent. GetLocalToWorldTransform already includes it, just as measured
        # rigid-body poses do; adding env_origins again displaces static frames.
        static_pose = []
        for root in roots:
            transform = xc.GetLocalToWorldTransform(root)
            quaternion = transform.ExtractRotationQuat()
            imaginary = quaternion.GetImaginary()
            translation = transform.ExtractTranslation()
            static_pose.append([*translation,
                                quaternion.GetReal(), *imaginary])
        self.static_pose = torch.tensor(static_pose, device=device, dtype=torch.float64)
        self.moving_with_panel = torch.tensor(
            [row + [False] for row in moving], device=device, dtype=torch.bool)
        allowed_by_row=[]
        for root,c in zip(roots,controllers):
            paths = (() if include_handle else selected_handle_surface_paths(
                stage, str(root.GetPath()), c.robot_side, c.handle_collider_path))
            allowed_by_row.append(set(paths))
        # Static extraction is scene metadata work; all pose/collision queries
        # below remain batched. BVHs are shared for identical body-local meshes.
        for body_index in range(body_count + 1):
            geometries=[];indices=torch.full((env.num_envs,),-1,device=device,dtype=torch.long);primitives=[]
            for row in range(env.num_envs):
                static = body_index == self.static_body_index
                body = roots[row] if static else bodies[row][names_by_row[row][body_index]]
                allowed=allowed_by_row[row]
                def predicate(prim):
                    owner = _rigid_owner(prim, roots[row])
                    belongs = owner is None if static else owner == body
                    return belongs and str(prim.GetPath()) not in allowed
                mesh=[obstacle_mesh_triangles(p,xc,float(ground_z[row]),relative_to=body) for p in enabled_collision_meshes(stage,root=body) if predicate(p)]
                mesh=[part for part in mesh if len(part)]
                if mesh:
                    tri=np.concatenate(mesh)
                    labels=np.concatenate([np.full(len(part),i,dtype=np.int32)for i,part in enumerate(mesh)])
                    tri=tri.astype(np.float32)
                    # Pool local geometry within 0.1um; retain the first mesh.
                    # Environment placement never enters this geometry key.
                    key=hashlib.sha256(np.round(tri.astype(np.float64),7).tobytes()+labels.tobytes()).digest()
                    if key not in lookup:lookup[key]=TriangleCollision(tri,device,
                        face_groups=labels,group_count=len(mesh))
                    obj=lookup[key]
                    if obj not in geometries:geometries.append(obj)
                    indices[row]=geometries.index(obj)
                parts = collider_boxes(stage,body,relative_to=body,ground_z=float(ground_z[row]),predicate=lambda p: not p.IsA(UsdGeom.Mesh) and predicate(p))
                primitives.append(parts)
            # Origins are filled by update() before any query.
            self.mesh_groups.append((body_index,MeshSceneCollision(geometries,indices,
                torch.zeros((env.num_envs,3),device=device,dtype=torch.float64))))
            count=max(map(len,primitives),default=0)
            if count:
                center=torch.zeros((env.num_envs,count,3),device=device,dtype=torch.float64);axes=torch.eye(3,device=device,dtype=torch.float64).expand(env.num_envs,count,3,3).clone();half=torch.zeros_like(center)
                for row,parts in enumerate(primitives):
                    if parts:
                        center[row,:len(parts)]=torch.as_tensor(np.stack([p[1] for p in parts]),device=device)
                        axes[row,:len(parts)]=torch.as_tensor(np.stack([p[2] for p in parts]),device=device)
                        half[row,:len(parts)]=torch.as_tensor(np.stack([p[3] for p in parts]),device=device)
                self.box_groups.append((body_index,center,axes,half))
        self.room=None
        room=getattr(env,'vlnverse_clearance',None)
        if room is not None:
            groups=room._room_geometries();indices=torch.empty(env.num_envs,device=device,dtype=torch.long)
            for i,(_,owners) in enumerate(groups):indices[owners]=i
            self.room=MeshSceneCollision([g for g,_ in groups],indices,env.scene.env_origins.double())
        self.update(state)

    def update(self,state):
        self.contact_state = state
        self.body=state['door_body_state_w'].double()
        if hasattr(self, 'static_body_index'):
            # Runtime rigid-body states also carry linear/angular velocity.
            # Static colliders use the same layout, with zero velocity.
            static = self.body.new_zeros((len(self.body),1,self.body.shape[-1]))
            static[:,:,:7] = self.static_pose[:,None].to(self.body)
            self.body = torch.cat((self.body, static), dim=1)
        self._world_box_cache = {}
        for index,group in self.mesh_groups:
            group.origins=self.body[:,index,:3]
            group.orientations=self.body[:,index,3:7]

    def _world_box(self, index, center, axes, half):
        """Reuse obstacle transforms within an unchanged measured snapshot.

        Keep tensor references as well as mutation versions: replacing a
        snapshot or editing its poses/metadata must invalidate this cache.
        Inference tensors have no version counter, so remain uncached.
        """
        tensors = (self.body, center, axes, half)
        try:
            versions = tuple(t._version for t in tensors)
        except RuntimeError:
            versions = None
        cache = getattr(self, '_world_box_cache', None)
        if cache is None:
            cache = self._world_box_cache = {}
        previous = cache.get(index)
        if (versions is not None and previous is not None
                and all(a is b for a, b in zip(tensors, previous[0]))
                and versions == previous[1]):
            return previous[2]
        pose = self.body[:, index, :7]
        world = pose[:, None, :3] + _quat_rotate(pose[:, None, 3:7], center)
        rotation = _quat_rotate(pose[:, None, None, 3:7],
                               axes.transpose(-1, -2)).transpose(-1, -2)
        obstacle = BoxSceneCollision(world, rotation, half)
        if versions is not None:
            cache[index] = (tensors, versions, obstacle)
        return obstacle

    def clear(self,rows,corners,margin):
        result=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        if self.room is not None:result &= self.room.clear(rows,corners,margin)
        for _,group in self.mesh_groups:
            if group.geometries:result &= group.clear(rows,corners,margin)
        for index,center,axes,half in self.box_groups:
            pose=self.body[:,index,:7]
            world=pose[:,None,:3]+_quat_rotate(pose[:,None,3:7],center)
            # BoxSceneCollision stores orientation axes as columns.
            rot=_quat_rotate(pose[:,None,None,3:7],axes.transpose(-1,-2)).transpose(-1,-2)
            result &= BoxSceneCollision(world,rot,half).clear(rows,corners,margin)
        return result

    def clear_at_panel_angle(self, rows, corners, margin, hinge, delta, panel_body_index):
        pairs, strict = self.clear_pairs_at_panel_angle(
            rows, corners, margin, hinge, delta, panel_body_index)
        return strict & pairs.all(-1)

    def clear_pairs_at_panel_angle(self, rows, corners, margin, hinge, delta, panel_body_index):
        """Check room/frame and rotated hardware; panel contact is checked by caller.

        Inverse-rotate queries for panel descendants; never edit scene poses.
        """
        from gr00t.rl.robot_control.insertion_math import _yaw_rotate
        strict = torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        parts = []
        if self.room is not None:
            pairs,required=paired_scene_clear(self.room,rows,corners,margin)
            parts.append(pairs);strict &= required
        rotated = hinge[:,None,None]+_yaw_rotate(
            -delta[:,None,None].expand(corners.shape[:-1]),corners-hinge[:,None,None])
        for index,group in self.mesh_groups:
            if index == panel_body_index or not group.geometries:
                continue
            query = torch.where(self.moving_with_panel[rows,index,None,None,None],rotated,corners)
            pairs,required=paired_scene_clear(group,rows,query,margin)
            parts.append(pairs);strict &= required
        for index,center,axes,half in self.box_groups:
            if index == panel_body_index:
                continue
            pose = self.body[:,index,:7]
            world = pose[:,None,:3]+_quat_rotate(pose[:,None,3:7],center)
            rot = _quat_rotate(pose[:,None,None,3:7],axes.transpose(-1,-2)).transpose(-1,-2)
            query = torch.where(self.moving_with_panel[rows,index,None,None,None],rotated,corners)
            parts.append(BoxSceneCollision(world,rot,half).clear_pairs(rows,query,margin))
        pairs = (torch.cat(parts,-1) if parts else strict.new_ones((*strict.shape,0)))
        return pairs, strict

    def panel_clear(self,rows,corners,margin,panel_body_index,*,distance_margin=False):
        """Check only the panel; other obstacles keep their existing margins."""
        result=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        for index,group in self.mesh_groups:
            if index==panel_body_index and group.geometries:
                result &= (group.clear_distance_margin if distance_margin else group.clear)(rows,corners,margin)
        for index,center,axes,half in self.box_groups:
            if index!=panel_body_index:continue
            pose=self.body[:,index,:7]
            world=pose[:,None,:3]+_quat_rotate(pose[:,None,3:7],center)
            rot=_quat_rotate(pose[:,None,None,3:7],axes.transpose(-1,-2)).transpose(-1,-2)
            obstacle = BoxSceneCollision(world,rot,half)
            query = obstacle.clear_distance_margin if distance_margin else obstacle.clear
            result &= query(rows,corners,margin)
        return result

    def _query_components(self):
        return (([] if self.room is None else [self.room])
                + [group for _,group in self.mesh_groups if group.geometries]
                + [self._world_box(i,c,a,h)for i,c,a,h in self.box_groups])

    def clear_pairs(self, rows, corners, margin, *, distance_margin=False):
        components=self._query_components()
        strict = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        parts = []
        for component in components:
            pairs, required = paired_scene_clear(component, rows, corners, margin,
                                                  distance_margin=distance_margin)
            parts.append(pairs)
            strict &= required
        pairs = torch.cat(parts, -1) if parts else strict.new_ones((*strict.shape, 0))
        return pairs, strict

    def clear_distance_margin(self, rows, corners, margin, *, return_pairs=False):
        if not return_pairs:
            from gr00t.rl.robot_control.scene_collision import distance_scene_clear
            result=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
            for component in self._query_components():
                result &= distance_scene_clear(component,rows,corners,margin)
            return result
        pairs, strict = self.clear_pairs(rows, corners, margin, distance_margin=True)
        return (pairs, strict) if return_pairs else strict & pairs.all(-1)
