"""Pack unchanged scene geometry for the red-volume cuboid query."""
import numpy as np
from types import SimpleNamespace as NS
import torch
import warp as wp
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate

def _parts(geometry):
    if hasattr(geometry,'components'):
        for component in geometry.components:
            yield from _parts(component)
    else:
        yield geometry


def managed_owner_partitions(scene, owners):
    """Group poses by their immutable room meshes without materializing handles."""
    groups=([scene.room] if scene.room is not None else [])+[g for _,g in scene.mesh_groups]
    managed={}
    for group in groups:
        components=[list(_parts(g)) for g in group.geometries]
        if any(getattr(p,'_acceleration_cache',None) is not None for parts in components for p in parts):
            for parts in components:
                for part in parts:
                    if getattr(part,'_acceleration_cache',None) is not None:
                        managed[id(part)]=part
    if not managed:
        return None
    # All referenced immutable meshes share one resident query bank. Runtime
    # owner selection stays on CUDA rather than grouping environments on CPU.
    return [(torch.arange(len(owners),device=owners.device),list(managed.values()))]


def _version(tensor):
    if tensor is None:
        return None
    try:
        return tensor._version
    except RuntimeError:
        return None


def mesh_bank(scene,device,selected_owners=None):
    groups=([scene.room] if scene.room is not None else [])+[g for _,g in scene.mesh_groups]
    signature=[(g,g.origins,g.orientations,(_version(g.origins),_version(g.orientations),_version(g.scene_indices)),g.scene_indices)for g in groups]
    cached=getattr(scene,'_outer_scene_mesh_bank',None) if selected_owners is None else None
    if cached is not None and len(cached.signature)==len(signature):
        same=all(a[0]is b[0] and a[1]is b[1] and a[2]is b[2] and a[3]==b[3] and a[4]is b[4]
                 for a,b in zip(cached.signature,signature))
        if same:
            return cached
    columns=[];origins=[];turns=[]
    for group in groups:
        # Only immutable geometry metadata is traversed here. Different owners'
        # mesh IDs occupy one bank; pose queries below have a single GPU launch.
        components=[list(_parts(geometry))for geometry in group.geometries]
        width=max(map(len,components),default=0)
        indices=group.scene_indices.long()
        for slot in range(width):
            table=torch.tensor([parts[slot].mesh.id if slot<len(parts) else 0
                                for parts in components],device=device,dtype=torch.int64)
            values=torch.where(indices>=0,table[indices.clamp_min(0)],0)
            columns.append(values)
            origins.append(group.origins.double())
            if group.orientations is None:
                identity=group.origins.new_zeros((len(indices),4));identity[:,0]=1
                turns.append(identity.double())
            else:
                turns.append(group.orientations.double())
    if columns:
        ids=torch.stack(columns,1).contiguous()
        bank=NS(meshes=wp.array(ptr=ids.data_ptr(),shape=tuple(ids.shape),
                               dtype=wp.uint64,device=str(device),copy=False),mesh_ids=ids,
            origins=torch.stack(origins,1).contiguous(),turns=torch.stack(turns,1).contiguous(),
            signature=signature,slots=len(columns))
    else:
        bank=NS(signature=signature,slots=0)
    if selected_owners is None:
        scene._outer_scene_mesh_bank=bank
    return bank



class PackedSoftScene:
    """Pack original CAD meshes and primitives for repeated trajectory owners."""
    def __init__(self,scene,owners,*,selected_bank=False):
        self.scene=scene;self.device=owners.device
        self.owners=owners.reshape(-1).long().contiguous();n=len(self.owners)
        self.bank=mesh_bank(scene,self.device,self.owners if selected_bank else None)
        positions=[];rotations=[];halves=[]
        for index,centers,axes,half in scene.box_groups:
            pose=scene.body[self.owners,index,:7].double()
            positions.append(pose[:,None,:3]+rotate(pose[:,None,3:7],centers[self.owners].double()))
            rotations.append(rotate(pose[:,None,None,3:7],axes[self.owners].double().transpose(-1,-2)).transpose(-1,-2))
            halves.append(half[self.owners].float())
        self.centers=torch.cat(positions,1).double().contiguous() if positions else torch.empty((n,0,3),device=self.device,dtype=torch.float64)
        self.axes=torch.cat(rotations,1).float().contiguous() if rotations else torch.empty((n,0,3,3),device=self.device)
        self.half=torch.cat(halves,1).contiguous() if halves else torch.empty((n,0,3),device=self.device)
        if not self.bank.slots:
            self.meshes=wp.zeros((0,0),dtype=wp.uint64,device=str(self.device));self.origins=wp.zeros((0,0),dtype=wp.vec3d,device=str(self.device));self.turns=wp.zeros((0,0),dtype=wp.vec4d,device=str(self.device))
        else:
            self.meshes=self.bank.meshes;self.origins=wp.from_torch(self.bank.origins,dtype=wp.vec3d);self.turns=wp.from_torch(self.bank.turns,dtype=wp.vec4d)

