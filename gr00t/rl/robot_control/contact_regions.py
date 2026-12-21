"""Bounded initial contact neighborhoods, independent of command generation.

Pairs near an actual/commanded start seed frozen regions. Nearby convex pieces
of the same physical bodies may inherit membership without growing a region.
It never grants a whole-body or whole-scene collision exemption.
"""
import torch

INITIAL_CONTACT_NEIGHBORHOOD_M = .003
CONTACT_SEPARATION_TOLERANCE_M = .0005


def contact_seed_margin(margin):
    value = torch.as_tensor(margin)
    return value.clamp_min(INITIAL_CONTACT_NEIGHBORHOOD_M)


class InitialContactRegions:
    def __init__(self, allowed, corners, part_bodies, obstacle_bounds=None, *, obstacle_bodies=None, additional_corners=(), patch_margin=INITIAL_CONTACT_NEIGHBORHOOD_M, motion_bound_m=0.):
        # allowed is [owners, moving parts, authored obstacle parts].
        n, parts, obstacles = allowed.shape
        self.allowed = allowed.flatten(1).clone()
        bodies = torch.as_tensor(part_bodies, device=corners.device)
        if bodies.shape == (parts,):
            bodies = bodies.expand(n, -1)
        if bodies.shape != (n, parts):
            raise ValueError('Contact body identities must identify every moving part')
        if obstacle_bodies is None:
            # Without physical ownership, a different authored obstacle is new.
            obstacle_bodies=torch.arange(obstacles,device=corners.device)[None].expand(n,-1)
        if obstacle_bodies.shape != (n,obstacles):
            raise ValueError('Obstacle body identities must follow authored pair order')
        source_low=corners.amin(-2)
        source_high=corners.amax(-2)
        for source in additional_corners:
            source_low=torch.minimum(source_low,source.amin(-2))
            source_high=torch.maximum(source_high,source.amax(-2))
        padding=torch.as_tensor(patch_margin,device=corners.device,dtype=corners.dtype).amax()+CONTACT_SEPARATION_TOLERANCE_M
        # A bounded departure can traverse the initially contacting feature.
        # Keep locality over its reachable neighborhood, not only the thin
        # starting moving-part AABB. Pair identities and history stay unchanged.
        padding=padding+corners.new_tensor([motion_bound_m,motion_bound_m,0.])
        self.indices = torch.full_like(self.allowed, -1, dtype=torch.long)
        counts = self.allowed.sum(-1)
        self.count = int(counts.max()) if len(counts) else 0
        if not self.count:
            return
        self.patch_low=corners.new_full((n,self.count,3),torch.inf)
        self.patch_high=corners.new_full((n,self.count,3),-torch.inf)
        present = torch.arange(self.count,device=corners.device)[None] < counts[:,None]
        selected = torch.zeros((n,self.count),device=corners.device,dtype=torch.long)
        owner,pair = torch.where(self.allowed)
        offsets = counts.cumsum(0)-counts
        slot = torch.arange(len(owner),device=corners.device)-offsets[owner]
        selected[owner,slot] = pair
        # The sparse graph is built for a bounded owner block, independently
        # of trajectory width. No per-environment host-side graph traversal.
        block = max(1,min(16,262144//max(1,self.count*self.count)))
        for begin in range(0,n,block):
            ids = selected[begin:begin+block]
            part,obstacle = ids//obstacles,ids%obstacles
            own = torch.arange(begin,min(n,begin+block),device=corners.device)
            body = bodies[own[:,None],part]
            cloud = corners[own[:,None],part]
            low,high = cloud.amin(-2),cloud.amax(-2)
            gap = torch.maximum(low[:,:,None]-high[:,None],low[:,None]-high[:,:,None]).clamp_min(0)
            obstacle_adjacent = obstacle[:,:,None] == obstacle[:,None]
            if obstacle_bounds is not None:
                bounds = obstacle_bounds[own[:,None],obstacle]
                obstacle_gap = torch.maximum(bounds[:,:,None,0]-bounds[:,None,:,1],
                                             bounds[:,None,:,0]-bounds[:,:,None,1]).clamp_min(0)
                same_body=obstacle_bodies[own[:,None],obstacle]
                obstacle_adjacent |= ((obstacle_gap.norm(dim=-1) <= INITIAL_CONTACT_NEIGHBORHOOD_M)
                                      & (same_body[:,:,None] == same_body[:,None]))
            active = present[own]
            adjacent = ((body[:,:,None] == body[:,None]) & obstacle_adjacent
                        & (gap.norm(dim=-1) <= INITIAL_CONTACT_NEIGHBORHOOD_M)
                        & active[:,:,None] & active[:,None])
            labels = torch.arange(self.count,device=corners.device)[None].expand(len(own),-1)
            for _ in range(self.count):
                updated = labels[:,None].expand_as(adjacent).masked_fill(~adjacent,self.count).amin(-1)
                if torch.equal(updated,labels):
                    break
                labels = updated
            oo,ss = torch.where(active)
            self.indices[own[oo],ids[oo,ss]] = labels[oo,ss]
            low=source_low[own[:,None],part]-padding
            high=source_high[own[:,None],part]+padding
            if obstacle_bounds is not None:
                bounds=obstacle_bounds[own[:,None],obstacle]
                known=torch.isfinite(bounds).all((-1,-2))
                low=torch.where(known[...,None],torch.maximum(low,bounds[:,:,0]-padding),low)
                high=torch.where(known[...,None],torch.minimum(high,bounds[:,:,1]+padding),high)
            index=labels.clamp_max(self.count-1)[...,None].expand(-1,-1,3)
            patch_low=corners.new_full((len(own),self.count,3),torch.inf)
            patch_high=corners.new_full((len(own),self.count,3),-torch.inf)
            patch_low.scatter_reduce_(1,index,low.masked_fill(~active[...,None],torch.inf),reduce='amin')
            patch_high.scatter_reduce_(1,index,high.masked_fill(~active[...,None],-torch.inf),reduce='amax')
            self.patch_low[own]=patch_low
            self.patch_high[own]=patch_high

        # Register unseeded convex pairs against the ORIGINAL region bank.
        # Never expand patches or flood-fill through newly admitted pieces.
        # An ambiguous pair remains strict rather than joining separate patches.
        owner,pair=torch.where(~self.allowed & (counts[:,None]>0))
        block=max(1,262144//self.count)
        for begin in range(0,len(owner),block):
            own=owner[begin:begin+block];ids=pair[begin:begin+block]
            part,obstacle=ids//obstacles,ids%obstacles
            seeds=selected[own];sp,so=seeds//obstacles,seeds%obstacles
            labels=self.indices[own[:,None],seeds].clamp_min(0)
            low=self.patch_low[own[:,None],labels];high=self.patch_high[own[:,None],labels]
            overlap=((source_high[own,part,None]>=low)&(source_low[own,part,None]<=high)).all(-1)
            neighbor=obstacle[:,None]==so
            if obstacle_bounds is not None:
                candidate=obstacle_bounds[own,obstacle]
                seed=obstacle_bounds[own[:,None],so]
                gap=torch.maximum(candidate[:,None,0]-seed[:,:,1],seed[:,:,0]-candidate[:,None,1]).clamp_min(0)
                same_body=obstacle_bodies[own,obstacle,None]==obstacle_bodies[own[:,None],so]
                neighbor |= same_body & (gap.norm(dim=-1)<=INITIAL_CONTACT_NEIGHBORHOOD_M)
                overlap &= ((candidate[:,None,1]>=low)&(candidate[:,None,0]<=high)).all(-1)
            eligible=(present[own]&overlap&neighbor
                      &(bodies[own,part,None]==bodies[own[:,None],sp]))
            first=labels.masked_fill(~eligible,self.count).amin(-1)
            last=labels.masked_fill(~eligible,-1).amax(-1)
            unique=(first==last)&(last>=0)
            self.indices[own[unique],ids[unique]]=first[unique]
            self.allowed[own[unique],ids[unique]]=True

    def local_pairs(self, owners, corners):
        """An initial collider id cannot grant contact elsewhere on a large wall."""
        if not self.count:
            return self.allowed[owners]
        parts=corners.shape[1]
        obstacles=self.allowed.shape[-1]//parts
        index=self.indices[owners].reshape(len(owners),parts,obstacles)
        low=self.patch_low[owners[:,None,None],index.clamp_min(0)]
        high=self.patch_high[owners[:,None,None],index.clamp_min(0)]
        overlaps=((corners.amax(-2)[:,:,None]>=low)&(corners.amin(-2)[:,:,None]<=high)).all(-1)
        return ((index>=0)&overlaps).flatten(1)


    def clear(self, owners, pairs):
        """Broadcast whole-region separation back to unchanged pair identities."""
        flat = pairs.reshape(len(owners), -1)
        if not self.count:
            return flat
        index = self.indices[owners]
        valid = index >= 0
        grouped = torch.ones((len(owners), self.count), device=flat.device, dtype=torch.int32)
        grouped.scatter_reduce_(1, index.clamp_min(0),
            torch.where(valid, flat, True).to(torch.int32), reduce='amin', include_self=True)
        return torch.where(valid, grouped.gather(1, index.clamp_min(0)).bool(), flat)


def _mesh_contact_group_bounds(mesh):
    """Immutable local bounds in the same column order as clear_pairs.

    Shared room geometry is an exact concatenation of common and delta
    components. Missing that case used to erase metadata for the whole scene,
    including known task rigid bodies following the room's query columns.
    """
    if not hasattr(mesh,'_contact_group_bounds'):
        if hasattr(mesh,'components'):
            bounds=[_mesh_contact_group_bounds(part) for part in mesh.components if part.group_count]
            low=torch.cat([v[0] for v in bounds],0)
            high=torch.cat([v[1] for v in bounds],0)
        else:
            vertices=mesh.points[mesh.indices.long()].reshape(-1,3,3).double()
            labels=mesh.face_groups.long()[:,None].expand(-1,3).reshape(-1)
            values=vertices.reshape(-1,3)
            low=values.new_full((mesh.group_count,3),torch.inf)
            high=values.new_full((mesh.group_count,3),-torch.inf)
            low.scatter_reduce_(0,labels[:,None].expand(-1,3),values,reduce='amin')
            high.scatter_reduce_(0,labels[:,None].expand(-1,3),values,reduce='amax')
        if len(low)!=mesh.group_count:
            raise ValueError('Contact metadata must follow authored collider column order')
        mesh._contact_group_bounds=(low,high)
    return mesh._contact_group_bounds


def authored_obstacle_bounds(scene, rows):
    """World bounds in the exact authored pair-column order, when available.

    Bounds only decide adjacency between already-near start pairs. They never
    replace an original collision query or admit a previously distant pair.
    """
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    if hasattr(scene, 'owners') and hasattr(scene, 'scene'):
        return authored_obstacle_bounds(scene.scene,scene.owners[rows])
    if hasattr(scene, 'source'):
        return authored_obstacle_bounds(scene.source,rows)
    if hasattr(scene, 'mesh_groups'):
        chunks=[]
        if getattr(scene,'room',None) is not None:
            room=authored_obstacle_bounds(scene.room,rows)
            if room is None:return None
            chunks.append(room)
        for _,group in scene.mesh_groups:
            if group.geometries:
                value=authored_obstacle_bounds(group,rows)
                if value is None:return None
                chunks.append(value)
        for index,center,axes,half in scene.box_groups:
            pose=scene.body[rows,index,:7]
            c=pose[:,None,:3]+_quat_rotate(pose[:,None,3:7],center[rows])
            r=_quat_rotate(pose[:,None,None,3:7],axes[rows].transpose(-1,-2)).transpose(-1,-2)
            extent=(r.abs()@half[rows,...,None]).squeeze(-1)
            chunks.append(torch.stack((c-extent,c+extent),-2))
        return torch.cat(chunks,1) if chunks else None
    if hasattr(scene,'components'):
        chunks=[authored_obstacle_bounds(v,rows) for v in scene.components]
        return None if any(v is None for v in chunks) else torch.cat(chunks,1)
    if hasattr(scene,'geometries'):
        count=max((g.group_count for g in scene.geometries),default=0)
        if not count:return None
        result=scene.origins.new_full((len(rows),count,2,3),torch.nan)
        for index in torch.unique(scene.scene_indices[rows]).tolist():
            if index<0:continue
            mesh=scene.geometries[index]
            if not mesh.group_count:continue
            low,high=_mesh_contact_group_bounds(mesh)
            take=torch.where(scene.scene_indices[rows]==index)[0];owner=rows[take]
            signs=low.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
            points=(low+high)[:,None]/2+signs[None]*(high-low)[:,None]/2
            points=points[None].expand(len(take),-1,-1,-1)
            if scene.orientations is not None:
                points=_quat_rotate(scene.orientations[owner,None,None],points)
            points=points+scene.origins[owner,None,None]
            result[take,:mesh.group_count]=torch.stack((points.amin(-2),points.amax(-2)),-2)
        return result
    if hasattr(scene,'centers') and hasattr(scene,'half'):
        c=scene.centers[rows];extent=(scene.axes[rows].abs()@scene.half[rows,...,None]).squeeze(-1)
        return torch.stack((c-extent,c+extent),-2)
    return None


def authored_obstacle_bodies(scene, rows):
    """Physical ownership in authored pair order; unknown mesh parts stay distinct."""
    if hasattr(scene,'owners') and hasattr(scene,'scene'):
        return authored_obstacle_bodies(scene.scene,scene.owners[rows])
    if hasattr(scene,'source'):
        return authored_obstacle_bodies(scene.source,rows)
    if hasattr(scene,'mesh_groups'):
        chunks=[];offset=0
        if getattr(scene,'room',None) is not None:
            room=authored_obstacle_bodies(scene.room,rows)
            if room is None:return None
            chunks.append(room);offset=int(room.max())+1 if room.numel() else 0
        for index,group in scene.mesh_groups:
            if group.geometries:
                bounds=authored_obstacle_bounds(group,rows)
                if bounds is None:return None
                chunks.append(torch.full(bounds.shape[:2],offset+index,device=rows.device,dtype=torch.long))
        for index,center,_,_ in scene.box_groups:
            chunks.append(torch.full((len(rows),center.shape[1]),offset+index,device=rows.device,dtype=torch.long))
        return torch.cat(chunks,1) if chunks else None
    if hasattr(scene,'components'):
        chunks=[];offset=0
        for component in scene.components:
            value=authored_obstacle_bodies(component,rows)
            if value is None:return None
            chunks.append(value+offset)
            if value.numel():offset+=int(value.max())+1
        return torch.cat(chunks,1) if chunks else None
    bounds=authored_obstacle_bounds(scene,rows)
    if bounds is None:return None
    return torch.arange(bounds.shape[1],device=rows.device)[None].expand(len(rows),-1)


def regional_contact_departure(gaps, initial_corners, part_bodies, active, dt, *,
                               sample_times_s=None, endpoint_clearance_m=0.):
    """The same region departure for authored scalar per-part/per-obstacle gaps.

    Used by analytic silhouette checks which already retain physical obstacle
    identities, rather than collapsing all convex parts to one minimum gap.
    """
    from gr00t.rl.robot_control.path_acceptance import contact_departure_mask
    n,length,parts,obstacles=gaps.shape
    allowed=gaps[:,0] <= INITIAL_CONTACT_NEIGHBORHOOD_M
    regions=InitialContactRegions(allowed,initial_corners,part_bodies)
    allowed=regions.allowed.reshape_as(allowed)
    owner=torch.arange(n,device=gaps.device)[:,None].expand(-1,length).reshape(-1)
    separated=regions.clear(owner,
        gaps.reshape(n*length,parts,obstacles) > INITIAL_CONTACT_NEIGHBORHOOD_M+CONTACT_SEPARATION_TOLERANCE_M)
    separated=separated.reshape(n,length,parts*obstacles).permute(0,2,1)
    signed=torch.where(separated,1.,-1.).flatten(0,1)
    mask=active[:,None].expand(n,parts*obstacles,length).flatten(0,1)
    clock=None if sample_times_s is None else sample_times_s[:,None].expand(n,parts*obstacles,length).flatten(0,1)
    history=contact_departure_mask(signed,mask,dt,
        allow_escape=allowed.flatten(),sample_times_s=clock).reshape(n,parts*obstacles,length).permute(0,2,1)
    nominal=gaps.reshape(n,length,-1)
    okay=(nominal>0)|(history&allowed.flatten(1)[:,None])
    okay &= torch.isfinite(nominal)
    valid=(okay.all(-1)|~active).all(-1)
    last=torch.arange(length,device=gaps.device)[None].expand_as(active).masked_fill(~active,-1).amax(-1)
    end=nominal[torch.arange(n,device=gaps.device),last.clamp_min(0)]
    return valid & ((last<0)|(end>=endpoint_clearance_m).all(-1))
