"""Pack unchanged scene geometry for the red-volume cuboid query."""
import numpy as np
from types import SimpleNamespace as NS
import torch
import warp as wp
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate

def _parts(geometry):
    if hasattr(geometry,'mesh'):
        yield geometry
    else:
        for component in geometry.components:
            yield from _parts(component)


def _version(tensor):
    if tensor is None:
        return None
    try:
        return tensor._version
    except RuntimeError:
        return None


def mesh_bank(scene,device):
    groups=([scene.room] if scene.room is not None else [])+[g for _,g in scene.mesh_groups]
    signature=[(g,g.origins,g.orientations,(_version(g.origins),_version(g.orientations),_version(g.scene_indices)),g.scene_indices)for g in groups]
    cached=getattr(scene,'_outer_scene_mesh_bank',None)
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
        indices=group.scene_indices.detach().cpu().numpy()
        for slot in range(width):
            values=np.zeros(len(indices),dtype=np.uint64)
            for index,parts in enumerate(components):
                if slot<len(parts):
                    values[indices==index]=parts[slot].mesh.id
            columns.append(values)
            origins.append(group.origins.double())
            if group.orientations is None:
                identity=group.origins.new_zeros((len(indices),4));identity[:,0]=1
                turns.append(identity.double())
            else:
                turns.append(group.orientations.double())
    if columns:
        ids=np.stack(columns,1)
        bank=NS(meshes=wp.array(ids,dtype=wp.uint64,device=str(device)),
            origins=torch.stack(origins,1).contiguous(),turns=torch.stack(turns,1).contiguous(),
            signature=signature,slots=len(columns))
    else:
        bank=NS(signature=signature,slots=0)
    scene._outer_scene_mesh_bank=bank
    return bank



class PackedSoftScene:
    """Pack original CAD meshes and primitives for repeated trajectory owners."""
    def __init__(self,scene,owners):
        self.scene=scene;self.device=owners.device
        self.owners=owners.reshape(-1).long().contiguous();n=len(self.owners)
        self.bank=mesh_bank(scene,self.device)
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
            self.meshes=wp.zeros((int(self.owners.max())+1,0),dtype=wp.uint64,device=str(self.device));self.origins=wp.zeros((int(self.owners.max())+1,0),dtype=wp.vec3d,device=str(self.device));self.turns=wp.zeros((int(self.owners.max())+1,0),dtype=wp.vec4d,device=str(self.device))
        else:
            self.meshes=self.bank.meshes;self.origins=wp.from_torch(self.bank.origins,dtype=wp.vec3d);self.turns=wp.from_torch(self.bank.turns,dtype=wp.vec4d)

