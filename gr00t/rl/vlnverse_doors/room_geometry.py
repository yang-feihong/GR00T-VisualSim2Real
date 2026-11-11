"""Height-aware static triangle / robot rigid-envelope intersections on GPU.

The source door is omitted, but all other enabled scene collision meshes remain.
Floor contacts are evaluated by the task acceptance rather than this route query.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
import warp as wp


@wp.func
def separated(axis: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, half: wp.vec3):
    radius = wp.dot(wp.abs(axis), half)
    pa, pb, pc = wp.dot(axis, a), wp.dot(axis, b), wp.dot(axis, c)
    return wp.min(pa, wp.min(pb, pc)) > radius or wp.max(pa, wp.max(pb, pc)) < -radius


@wp.func
def triangle_box(a: wp.vec3, b: wp.vec3, c: wp.vec3, half: wp.vec3):
    ex, ey, ez = wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)
    if separated(ex, a, b, c, half) or separated(ey, a, b, c, half) or separated(ez, a, b, c, half):
        return False
    if separated(wp.cross(b-a, c-a), a, b, c, half):
        return False
    for edge_id in range(3):
        edge = b-a
        if edge_id == 1:
            edge = c-b
        elif edge_id == 2:
            edge = a-c
        if separated(wp.cross(edge, ex), a, b, c, half) or separated(wp.cross(edge, ey), a, b, c, half) or separated(wp.cross(edge, ez), a, b, c, half):
            return False
    return True


@wp.kernel
def boxes_clear(mesh: wp.uint64, centers: wp.array(dtype=wp.vec3),
                axes: wp.array2d(dtype=wp.vec3), halves: wp.array(dtype=wp.vec3),
                result: wp.array(dtype=wp.int32)):
    i = wp.tid()
    center, half = centers[i], halves[i]
    x, y, z = axes[i, 0], axes[i, 1], axes[i, 2]
    radius = wp.abs(x)*half[0]+wp.abs(y)*half[1]+wp.abs(z)*half[2]
    query = wp.mesh_query_aabb(mesh, center-radius, center+radius)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        av = wp.mesh_eval_position(mesh, face, 1.0, 0.0)-center
        bv = wp.mesh_eval_position(mesh, face, 0.0, 1.0)-center
        cv = wp.mesh_eval_position(mesh, face, 0.0, 0.0)-center
        a = wp.vec3(wp.dot(av,x),wp.dot(av,y),wp.dot(av,z))
        b = wp.vec3(wp.dot(bv,x),wp.dot(bv,y),wp.dot(bv,z))
        c = wp.vec3(wp.dot(cv,x),wp.dot(cv,y),wp.dot(cv,z))
        if triangle_box(a,b,c,half):
            result[i] = 0
            break


def clone_preserving_asset_specs(stage,paths,clone):
    """Preserve physics schemas, references and values across env0 cloning."""
    from pxr import Sdf
    layer=stage.GetRootLayer()
    saved=Sdf.Layer.CreateAnonymous('native_room_assets.usda')
    for path in paths:
        Sdf.CreatePrimInLayer(saved,Sdf.Path(path).GetParentPath())
        if not Sdf.CopySpec(layer,path,saved,path):
            raise RuntimeError('Could not preserve native room asset: '+path)
    result=clone()
    for path in paths:
        if not Sdf.CopySpec(saved,path,layer,path):
            raise RuntimeError('Could not restore native room asset: '+path)
    return result


def room_triangles(record):
    """Cache only enabled static colliders, using original scene coordinates."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
    from gr00t.rl.vlnverse_doors.scene_assets import door_scene_path
    from gr00t.rl.data_collection.auto_open_writer import _is_walkable_ground_path

    source = door_scene_path(record.get('collision_scene_usd',record['source_usd']))
    identity = f"{source}:{source.stat().st_mtime_ns}:{record['source_prim']}:enabled-room-v4-ground-support"
    path = Path(record['collision_grid']).parent / ('room_'+hashlib.sha256(identity.encode()).hexdigest()[:20]+'.npz')
    if path.is_file():
        with np.load(path) as values:
            return values['triangles']
    stage = Usd.Stage.Open(str(source))
    original = stage.GetPrimAtPath(record['source_prim'])
    if not original:
        raise ValueError('Missing source door: '+record['source_prim'])
    stage.SetEditTarget(stage.GetSessionLayer())
    original.SetActive(False)
    transforms = UsdGeom.XformCache()
    triangles = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or _is_walkable_ground_path(str(prim.GetPath())):
            continue
        collider = prim
        while collider and not collider.HasAPI(UsdPhysics.CollisionAPI):
            collider = collider.GetParent()
        if not collider or UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False:
            continue
        part = mesh_triangles(prim, transforms)
        if len(part):
            # Some native wall meshes include ground support faces. These are
            # floor for route checking, while their vertical wall faces remain.
            normal=np.cross(part[:,1]-part[:,0],part[:,2]-part[:,0])
            horizontal=np.abs(normal[:,2])>=.99*np.linalg.norm(normal,axis=-1)
            ground=((part[:,:,2]>=-.005)&(part[:,:,2]<=max(.005,record['center'][2]+.002))).all(-1)
            part=part[~(horizontal&ground)]
        if len(part):
            triangles.append(part)
    if not triangles:
        raise ValueError('No enabled room collision meshes')
    values = np.concatenate(triangles).astype(np.float32)
    import os, tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as temporary:
        temporary_path=Path(temporary.name)
        np.savez_compressed(temporary,triangles=values)
    os.replace(temporary_path,path)
    return values


class RoomGeometry:
    def __init__(self, triangles, device):
        wp.init()
        self.device = torch.device(device)
        self.points = torch.as_tensor(triangles.reshape(-1,3),device=device,dtype=torch.float32).contiguous()
        self.indices = torch.arange(len(self.points),device=device,dtype=torch.int32)
        self.mesh = wp.Mesh(points=wp.from_torch(self.points,dtype=wp.vec3),indices=wp.from_torch(self.indices,dtype=wp.int32))

    def clear(self, corners, margin=.02):
        """Exact triangle/OBB SAT for eight corners ordered x, y, z."""
        shape=corners.shape[:-2]
        corners=corners.reshape(-1,8,3).float()
        center=corners.mean(-2).contiguous()
        vectors=torch.stack([corners[:,4]-corners[:,0],corners[:,2]-corners[:,0],corners[:,1]-corners[:,0]],1)
        lengths=vectors.norm(dim=-1).clamp_min(1e-8)
        axes=(vectors/lengths[...,None]).contiguous()
        padding=torch.as_tensor(margin,device=self.device,dtype=lengths.dtype)
        if tuple(padding.shape)==tuple(shape)+(3,):
            # World-axis padding keeps horizontal gait sway independent from
            # vertical floor clearance, even for a pitched limb collider.
            padding=(axes.abs()*padding.reshape(-1,1,3)).sum(-1)
        elif padding.ndim:
            padding=padding.reshape(-1,1)
        half=(lengths*.5+padding).contiguous()
        result=torch.ones(len(center),device=self.device,dtype=torch.int32)
        kwargs={}
        if self.device.type=='cuda':
            kwargs['stream']=wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.launch(boxes_clear,dim=len(center),inputs=[self.mesh.id,wp.from_torch(center,dtype=wp.vec3),wp.from_torch(axes,dtype=wp.vec3),wp.from_torch(half,dtype=wp.vec3),wp.from_torch(result)],device=str(self.device),**kwargs)
        return result.bool().reshape(shape)


def randomized_handle_sweep_limit(record,device='cpu'):
    """Bound every current lever dimension/height randomization in the catalog.

    The normal extent includes the longest axle plus capsule radius; radial
    extent covers handle inset and lever length; Z covers .85..1.0m plus radius.
    Runtime additionally checks the exact seeded primitives before simulation.
    """
    geometry=RoomGeometry(room_triangles(record),device)
    normal=np.array([*record['normal_xy'],0.])
    tangent=np.array([*record['tangent_xy'],0.])
    hinge=np.array(record['hinge_position'])
    frame=np.array(record['center'])
    free=1 if record['hinge_side']=='left' else -1
    center=hinge+free*(record['door_width_m']-.185)*tangent
    center+=normal*np.dot(frame-hinge,normal)
    center[2]=frame[2]+.925
    offsets=np.array([[x,y,z] for x in (-.12,.12) for y in (-.12,.12) for z in (-.09,.09)])
    corners=offsets@np.stack([normal,tangent,np.array([0.,0.,1.])],1).T+center
    angles=np.arange(151)*np.pi/180*record['opening_world_z_sign']
    rotation=np.zeros((len(angles),3,3))
    rotation[:,0,0]=rotation[:,1,1]=np.cos(angles)
    rotation[:,0,1]=-np.sin(angles);rotation[:,1,0]=np.sin(angles);rotation[:,2,2]=1.
    swept=np.einsum('aij,kj->aki',rotation,corners-hinge)+hinge
    clear=geometry.clear(torch.as_tensor(swept,device=device,dtype=torch.float32),margin=.005)
    return int(clear.to(torch.int32).cumprod(0).sum())-1
