"""Bounded exterior point proposals; original convex/CAD admission remains shared.

28 physical support vertices per pose, at the existing 33 fitting nodes only.
Scene geometry groups are metadata loops; all owners/nodes/points share GPU
queries. This is deliberately a soft sparse model, not a clearance certificate.
"""
import numpy as np
from types import SimpleNamespace as NS
import torch
import warp as wp
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate



@wp.kernel
def nearest_bank(meshes: wp.array2d(dtype=wp.uint64),
                 origins: wp.array2d(dtype=wp.vec3d),
                 turns: wp.array2d(dtype=wp.vec4d),
                 owners: wp.array(dtype=wp.int64), points_per_owner: int,
                 points: wp.array(dtype=wp.vec3d),
                 distances: wp.array2d(dtype=float),
                 gradients: wp.array2d(dtype=wp.vec3)):
    i,slot=wp.tid()
    owner=owners[i//points_per_owner]
    mesh=meshes[owner,slot]
    if mesh!=wp.uint64(0):
        q=turns[owner,slot]
        rotation=wp.quatd(q[1],q[2],q[3],q[0])
        local=wp.quat_rotate_inv(rotation,points[i]-origins[owner,slot])
        point=wp.vec3(wp.float32(local[0]),wp.float32(local[1]),wp.float32(local[2]))
        query=wp.mesh_query_point_no_sign(mesh,point,0.03)
        if query.result:
            v=point-wp.mesh_eval_position(mesh,query.face,query.u,query.v)
            d=wp.length(v)
            distances[i,slot]=d
            if d>1.e-8:
                v=v/d
                normal=wp.quat_rotate(rotation,wp.vec3d(wp.float64(v[0]),wp.float64(v[1]),wp.float64(v[2])))
                gradients[i,slot]=wp.vec3(wp.float32(normal[0]),wp.float32(normal[1]),wp.float32(normal[2]))


def supports(model, angles):
    cached=getattr(model,'_outer_scene_supports',None)
    if cached is None:
        vertices=torch.cat(model.fixed_parts)
        directions=vertices.new_tensor([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]+
            [[x,y,z]for x in (-1,1)for y in (-1,1)for z in (-1,1)])
        directions=directions/directions.norm(dim=-1,keepdim=True)
        moving=torch.cat(model.moving_parts)
        fixed=vertices[(vertices@directions.T).argmax(0)]
        movable=moving[(moving@directions.T).argmax(0)]
        cached=(fixed,movable,directions)
        model._outer_scene_supports=cached
    fixed,movable,directions=cached
    mq=model.moving_pose(angles)
    moving=rotate(mq[...,None,:],movable)+model.pivot
    local=torch.cat((fixed.expand(*angles.shape,-1,-1),moving),-2)
    normals=torch.cat((directions.expand(*angles.shape,-1,-1),
                       rotate(mq[...,None,:],directions)),-2)
    return local,normals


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


def scene_distance(scene, rows, world):
    """Unsigned mesh distance and analytic primitive distance, capped 3cm."""
    shape=world.shape[:-1]
    best=world.new_full(shape,.03)
    gradient=torch.zeros_like(world)
    bank=mesh_bank(scene,world.device)
    if bank.slots:
        raw=world.double().reshape(-1,3).contiguous()
        distance=torch.full((len(raw),bank.slots),.03,device=world.device,dtype=torch.float32)
        normal=torch.zeros((len(raw),bank.slots,3),device=world.device,dtype=torch.float32)
        wp.launch(nearest_bank,dim=(len(raw),bank.slots),inputs=[bank.meshes,
            wp.from_torch(bank.origins,dtype=wp.vec3d),wp.from_torch(bank.turns,dtype=wp.vec4d),
            wp.from_torch(rows.contiguous(),dtype=wp.int64),shape[1]*shape[2],
            wp.from_torch(raw,dtype=wp.vec3d),wp.from_torch(distance),
            wp.from_torch(normal,dtype=wp.vec3)],device=str(world.device))
        distance,select=distance.min(-1)
        normal=normal.gather(1,select[:,None,None].expand(-1,1,3)).squeeze(1)
        best=distance.reshape(shape).to(world)
        gradient=normal.reshape(world.shape).to(world)
    for index,centers,axes,half in scene.box_groups:
        pose=scene.body[rows,index,:7]
        centers=pose[:,None,:3]+rotate(pose[:,None,3:7],centers[rows])
        rotation=rotate(pose[:,None,None,3:7],axes[rows].transpose(-1,-2)).transpose(-1,-2)
        delta=world[...,None,:]-centers[:,None,None,:,:]
        local=torch.einsum('nwsbj,nbjk->nwsbk',delta,rotation)
        h=half[rows,None,None]
        outside=(local.abs()-h).clamp_min(0)
        size=outside.norm(dim=-1)
        inset=(local.abs()-h).amax(-1).clamp_max(0)
        distance=size+inset
        active=(half[rows]>0).all(-1)
        distance=distance.masked_fill(~active[:,None,None,:],.03)
        normal=outside*local.sign()/size[...,None].clamp_min(1.e-12)
        closest=(local.abs()-h).argmax(-1)
        inner=torch.nn.functional.one_hot(closest,3).to(local)*torch.where(local>=0,1.,-1.)
        normal=torch.where((size<1.e-12)[...,None],inner,normal)
        normal=torch.einsum('nbjk,nwsbk->nwsbj',rotation,normal)
        select=distance.argmin(-1)
        d=distance.gather(-1,select[...,None]).squeeze(-1)
        normal=normal.gather(-2,select[...,None,None].expand(*select.shape,1,3)).squeeze(-2)
        improve=d<best
        gradient=torch.where(improve[...,None],normal,gradient)
        best=torch.minimum(best,d)
    return best,gradient


def propose(scene,rows,model,p,q,a):
    """Translate away from the worst weighted external sample, preserving endpoints."""
    from gr00t.rl.auto_open.outer_intent_planning import outside_weights
    local,normals=supports(model,a)
    world=p[...,None,:]+rotate(q[...,None,:],local)
    gap,gradient=scene_distance(scene,rows,world)
    weight=outside_weights(model,a.reshape(-1),local.reshape(-1,28,3),normals.reshape(-1,28,3)).reshape_as(gap)
    # The palm/back lies outside the functional jaw cavity even if a coarse
    # support direction happens to face the pad midpoint.
    root=model.fixed_triangles[...,0].amin()-.002
    weight=torch.where(local[...,0]<root,torch.ones_like(weight),weight)
    deficit=(.014-gap).clamp_min(0)*weight
    point=deficit.argmax(-1)
    amount=deficit.gather(-1,point[...,None])
    direction=gradient.gather(-2,point[...,None,None].expand(*point.shape,1,3)).squeeze(-2)
    update=.9*amount*direction
    update[:,0]=0;update[:,-1]=0
    return update
