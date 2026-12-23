"""Shared exterior gripper-volume objective for grasp and withdrawal paths."""
from copy import copy
from dataclasses import dataclass

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from .gripper_soft_objective import distance_penalty


MAX_RED_QUERY_CELLS = 2_097_152


def soft_scene(scene, panel_index, lever=None):
    """Keep the room/frame/handle while omitting the panel from soft costs."""
    result = copy(scene)
    result.mesh_groups = [(i, g) for i, g in scene.mesh_groups if i != panel_index]
    result.box_groups = [g for g in scene.box_groups if g[0] != panel_index]
    if lever is not None:
        from types import SimpleNamespace
        from gr00t.rl.robot_control.triangle_collision import TriangleCollision
        geometries = getattr(lever, '_ee_soft_target_geometries', None)
        if geometries is None:
            geometries = [TriangleCollision(mesh.points, mesh.device, indices=mesh.faces)
                          for mesh in lever.root_target_meshes]
            lever._ee_soft_target_geometries = geometries
        group = SimpleNamespace(geometries=geometries, scene_indices=lever.root_target_indices,
                                origins=lever.pose[:, :3], orientations=lever.pose[:, 3:7],
                                ground_z=None)
        result.mesh_groups = result.mesh_groups + [(-2, group)]
    result._outer_scene_mesh_bank = None
    return result


def region_distance(gaps, active):
    """Distance reduction over the atlas support, independent of packing/count.

    Inactive padding cannot become part of the geometry. In particular there
    is no volume-weighted sum of penalties and no repeated charge for overlap.
    """
    return gaps.masked_fill(active<=0,torch.inf).amin(-1)


def select_red_routes(owners, scores, lengths, count):
    """Minimize soft red loss among already certified routes; duration breaks ties.

    Positive costs remain selectable, including when every route overlaps red.
    Durations cannot buy an arbitrarily larger red intrusion. Callers alone
    decide which candidates passed their unchanged hard certificates.
    """
    best=scores.new_full((count,),torch.inf)
    best.scatter_reduce_(0,owners,scores,reduce='amin',include_self=True)
    tied=(scores==best[owners])&torch.isfinite(scores)
    shortest=torch.full((count,),torch.iinfo(lengths.dtype).max,device=lengths.device,dtype=lengths.dtype)
    shortest.scatter_reduce_(0,owners,torch.where(tied,lengths,torch.iinfo(lengths.dtype).max),reduce='amin',include_self=True)
    tied &= lengths==shortest[owners]
    indices=torch.arange(len(scores),device=scores.device)
    selected=torch.full((count,),len(scores),device=scores.device,dtype=torch.long)
    selected.scatter_reduce_(0,owners,torch.where(tied,indices,len(scores)),reduce='amin',include_self=True)
    return selected


@dataclass
class _PreparedSoftRegion:
    query_scene: object
    local: torch.Tensor
    weights: torch.Tensor
    halves: torch.Tensor
    axes: list

    def distance(self, positions, orientations):
        with torch.no_grad():
            gap, normal, witness = self.query_scene.overlap(
                positions.detach(), orientations.detach(), self.local, self.halves, self.axes)
        # Preserve the grasp optimizer's witness-based derivative. Roadmap
        # scoring uses the identical values without enabling gradients.
        live = positions[:, :, None] + _quat_rotate(orientations[:, :, None], witness)
        gap = gap + (((live-live.detach())*normal).sum(-1)).to(gap)
        return region_distance(gap,self.weights)



class GripperSoftRegion:
    """The same registered 2cm exterior atlas and query at each jaw aperture."""
    def __init__(self, model, scene, rows, panel_index, *, lever=None):
        from .ee_red_box_cover import build_box_cover
        from .ee_red_boxes_gpu import PackedRedBoxScene
        self.cover = build_box_cover(model)
        self.scene = soft_scene(scene, panel_index, lever)
        self.rows = rows
        self.query_scene = PackedRedBoxScene(self.scene, rows)

    def select(self, owners):
        from .ee_red_boxes_gpu import PackedRedBoxScene
        result = copy(self)
        result.rows = self.rows[owners]
        result.query_scene = PackedRedBoxScene(self.scene, result.rows)
        return result

    def at_apertures(self, angles):
        """Prepare constant aperture bins once across local optimizer steps."""
        local, weights, halves = self.cover.select_boxes(angles)
        active = (weights > 0).reshape(-1, weights.shape[-1]).any(0)
        return _PreparedSoftRegion(self.query_scene, local[..., active, :].float(), weights[..., active].float(),
                                   halves[..., active, :], self.cover.local_axes)

    def distance(self, positions, orientations, angles):
        # Tile time, never individual environments. Checkpoint only the soft
        # query so normals/cuboid workspaces are recomputed during backward
        # instead of retaining the full path*environment*cell graph on GPU.
        from torch.utils.checkpoint import checkpoint
        if positions.ndim!=3:
            return self.at_apertures(angles).distance(positions,orientations)
        width=max(1,MAX_RED_QUERY_CELLS//max(1,len(positions)*self.cover.points.shape[-2]))
        values=[]
        for begin in range(0,positions.shape[1],width):
            stop=min(begin+width,positions.shape[1])
            bins=angles[:,begin:stop].detach()
            def query(p,q,bins=bins):
                return self.at_apertures(bins).distance(p,q)
            p,q=positions[:,begin:stop],orientations[:,begin:stop]
            if torch.is_grad_enabled() and (p.requires_grad or q.requires_grad):
                value=checkpoint(query,p,q,use_reentrant=False,preserve_rng_state=False)
            else:value=query(p,q)
            values.append(value)
        return torch.cat(values,dim=1)

    def penalty(self,positions,orientations,angles):
        """Red-only clients; the joint solver combines distances instead."""
        return distance_penalty(self.distance(positions,orientations,angles))

    def distance_active(self,positions,orientations,angles,lengths):
        """Query valid samples only, with no host read of a CUDA path length."""
        active=torch.arange(positions.shape[1],device=positions.device)[None]<lengths[:,None]
        owner,sample=torch.where(active)
        output=positions.new_full(positions.shape[:2],torch.inf)
        size=max(1,min(512,MAX_RED_QUERY_CELLS//self.cover.points.shape[-2]))
        for begin in range(0,len(owner),size):
            oi,si=owner[begin:begin+size],sample[begin:begin+size]
            output[oi,si]=self.select(oi).distance(positions[oi,si,None],
                orientations[oi,si,None],angles[oi,si,None])[:,0].to(output)
        return output


def prepare_body_cuboids(model):
    """One-time CAD preprocessing; never a per-environment planning step.

    Pack a conservative 3mm cover of the original convex solids. These cells
    guide soft optimization only; hard acceptance keeps the original meshes.
    """
    cached=getattr(model,'_ee_body_cuboids',None)
    if cached is not None:return cached
    import numpy as np
    from .gripper_soft_clearance import _cover, CELL_SIZE_M
    split=len(model.fixed_box_corners)
    cached=[]
    for parts in (model.original_mesh_spec.parts[:split],model.original_mesh_spec.parts[split:]):
        cells=np.rint(_cover(parts,CELL_SIZE_M)/CELL_SIZE_M-.5).astype(np.int64)
        low=cells.min(0);grid=np.zeros(tuple(cells.max(0)-low+1),dtype=bool)
        indices=cells-low;grid[tuple(indices.T)]=True
        centers=[];halves=[]
        while grid.any():
            x,y,z=np.argwhere(grid)[0];ex=x+1
            while ex<grid.shape[0] and grid[ex,y,z]:ex+=1
            ey=y+1
            while ey<grid.shape[1] and grid[x:ex,ey,z].all():ey+=1
            ez=z+1
            while ez<grid.shape[2] and grid[x:ex,y:ey,ez].all():ez+=1
            first=np.array([x,y,z])+low;last=np.array([ex,ey,ez])+low
            centers.append((first+last)*(.5*CELL_SIZE_M))
            halves.append((last-first)*(.5*CELL_SIZE_M))
            grid[x:ex,y:ey,z:ez]=False
        cached.append((torch.as_tensor(np.array(centers),device=model.pivot.device,dtype=torch.float32),
                       torch.as_tensor(np.array(halves),device=model.pivot.device,dtype=torch.float32)))
    model._ee_body_cuboids=cached
    return cached


class GripperUnionSoftRegion(GripperSoftRegion):
    """One lower envelope over red cells and both complete physical jaws."""
    def __init__(self,model,*args,**kwargs):
        super().__init__(model,*args,**kwargs)
        self.model=model
        self.body_cuboids=prepare_body_cuboids(model)

    def distance(self,positions,orientations,angles):
        from gr00t.rl.robot_control.motion_math import _quat_multiply
        red=super().distance(positions,orientations,angles)
        for moving,(local,half) in enumerate(self.body_cuboids):
            p,q=positions,orientations
            if moving:
                p=p+_quat_rotate(q,self.model.pivot.expand_as(p))
                q=_quat_multiply(q,self.model.moving_pose(angles))
            width=max(1,MAX_RED_QUERY_CELLS//max(1,len(p)*len(local)))
            values=[]
            for begin in range(0,p.shape[1],width):
                pp,qq=p[:,begin:begin+width],q[:,begin:begin+width]
                shape=(*pp.shape[:2],len(local))
                query=_PreparedSoftRegion(self.query_scene,local.expand(*shape,3),
                    torch.ones(shape,device=p.device),half.expand(*shape,3),[1.,0.,0.,0.])
                values.append(query.distance(pp,qq))
            red=torch.minimum(red,torch.cat(values,1))
        return red


class GripperObjectSoftRegions:
    """Robot components form one union; each external object keeps its cost.

    A contact with the panel must not hide a handle contact or the benefit of
    ending that handle contact. Selected target surfaces and their containing
    handle body belong to the same external object and are charged once.
    """
    def __init__(self,model,scene,rows,panel_index=None,*,lever=None):
        from .route_collision_acceptance import scene_partitions
        grouped={}
        handle=getattr(lever,'handle_body_index',-2)
        for index,subset in scene_partitions(scene,lever):
            key=handle if index==-2 else index
            if key in grouped:
                grouped[key].mesh_groups+=subset.mesh_groups
                grouped[key].box_groups+=subset.box_groups
            else:grouped[key]=copy(subset)
        self.object_ids=tuple(grouped)
        self.target_object=self.object_ids.index(handle) if handle in grouped else None
        self.fields=[GripperUnionSoftRegion(model,subset,rows,None) for subset in grouped.values()]
        self.cover=self.fields[0].cover

    def select(self,owners):
        result=copy(self);result.fields=[field.select(owners) for field in self.fields]
        return result

    def distance(self,p,q,a):
        return torch.stack([field.distance(p,q,a) for field in self.fields],-1)

    def distance_active(self,p,q,a,lengths):
        return torch.stack([field.distance_active(p,q,a,lengths) for field in self.fields],-1)
