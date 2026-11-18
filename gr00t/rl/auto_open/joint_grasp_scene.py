"""Door CAD obstacle queries at measured rigid-body poses for joint grasping."""
import hashlib
import numpy as np
import torch
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision, BoxSceneCollision
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class GraspScene:
    def __init__(self,env,controllers,state,*,include_handle=False):
        from pxr import Usd,UsdGeom,UsdPhysics
        from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
        from gr00t.rl.auto_open.handle_surfaces import selected_handle_surface_paths
        from gr00t.rl.scene.collision_grid import mesh_triangles
        from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes
        from gr00t.rl.robot_control.robot_collision_model import collider_boxes
        from gr00t.rl.robot_control.triangle_collision import TriangleCollision
        stage=env.sim.stage;xc=UsdGeom.XformCache();self.env=env
        self.mesh_groups=[];self.box_groups=[];lookup={};device=env.device
        from gr00t.rl.auto_open.approach_planning import _door_body_names
        names_by_row=[_door_body_names(env,row) for row in range(env.num_envs)]
        body_count=state['door_body_state_w'].shape[1]
        if any(len(names)!=body_count for names in names_by_row):
            raise ValueError('Door rigid-body names do not match batched body-state layout')
        roots=[stage.GetPrimAtPath(_resolved_door_prim_path(env,row)) for row in range(env.num_envs)]
        bodies=[{p.GetName():p for p in Usd.PrimRange(root)
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)} for root in roots]
        allowed_by_row=[]
        for root,c in zip(roots,controllers):
            paths = (() if include_handle else selected_handle_surface_paths(
                stage, str(root.GetPath()), c.robot_side, c.handle_collider_path))
            allowed_by_row.append(set(paths))
        # Static extraction is scene metadata work; all pose/collision queries
        # below remain batched. BVHs are shared for identical body-local meshes.
        for body_index in range(body_count):
            geometries=[];indices=torch.full((env.num_envs,),-1,device=device,dtype=torch.long);primitives=[]
            for row,c in enumerate(controllers):
                body_name=names_by_row[row][body_index]
                body=bodies[row][body_name]
                allowed=allowed_by_row[row]
                predicate=lambda p: str(p.GetPath()) not in allowed
                inverse=np.asarray(xc.GetLocalToWorldTransform(body).GetInverse())
                mesh=[mesh_triangles(p,xc) for p in enabled_collision_meshes(stage,root=body) if predicate(p)]
                if mesh:
                    tri=np.concatenate(mesh)@inverse[:3,:3]+inverse[3,:3]
                    tri=tri.astype(np.float32);key=hashlib.sha256(tri.tobytes()).digest()
                    if key not in lookup:lookup[key]=TriangleCollision(tri,device)
                    obj=lookup[key]
                    if obj not in geometries:geometries.append(obj)
                    indices[row]=geometries.index(obj)
                primitives.append(collider_boxes(stage,body,relative_to=body,predicate=lambda p: not p.IsA(UsdGeom.Mesh) and predicate(p)))
            self.mesh_groups.append((body_index,MeshSceneCollision(geometries,indices,state['door_body_state_w'][:,body_index,:3].double(),state['door_body_state_w'][:,body_index,3:7].double())))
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
        self.body=state['door_body_state_w'].double()
        for index,group in self.mesh_groups:
            group.origins=self.body[:,index,:3]
            group.orientations=self.body[:,index,3:7]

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

    def panel_clear(self,rows,corners,margin,panel_body_index):
        """Check only the panel; other obstacles keep their existing margins."""
        result=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        for index,group in self.mesh_groups:
            if index==panel_body_index and group.geometries:
                result &= group.clear(rows,corners,margin)
        for index,center,axes,half in self.box_groups:
            if index!=panel_body_index:continue
            pose=self.body[:,index,:7]
            world=pose[:,None,:3]+_quat_rotate(pose[:,None,3:7],center)
            rot=_quat_rotate(pose[:,None,None,3:7],axes.transpose(-1,-2)).transpose(-1,-2)
            result &= BoxSceneCollision(world,rot,half).clear(rows,corners,margin)
        return result

    def clear_pairs(self, rows, corners, margin):
        """Retain individual analytic colliders; mesh BVHs keep strict checks.

        A room BVH combines many objects, so it must never inherit an exemption
        that could hide contact with a different object in that BVH.
        """
        parts = []
        strict = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        if self.room is not None:
            strict &= self.room.clear(rows, corners, margin)
        for _, group in self.mesh_groups:
            if group.geometries:
                strict &= group.clear(rows, corners, margin)
        for index, center, axes, half in self.box_groups:
            pose = self.body[:, index, :7]
            world = pose[:, None, :3] + _quat_rotate(pose[:, None, 3:7], center)
            rot = _quat_rotate(pose[:, None, None, 3:7], axes.transpose(-1, -2)).transpose(-1, -2)
            parts.append(BoxSceneCollision(world, rot, half).clear_pairs(rows, corners, margin))
        pairs = (torch.cat(parts, -1) if parts else
                 strict.new_ones((*strict.shape, 0)))
        return pairs, strict
