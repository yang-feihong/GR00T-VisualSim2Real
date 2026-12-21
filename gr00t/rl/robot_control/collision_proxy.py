"""Height-layered geometric distance fields for joint trajectory proposals.

Only selected trajectories are submitted to the caller's original route checker.
No exact-mesh predicate is called from the gradient iterations.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import cv2
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def geometry_chunks(scene, owner=0, bounds=None, to_numpy=True):
    """Yield world triangles/boxes once; all iteration-time queries use the SDF."""
    if hasattr(scene,'owners') and hasattr(scene,'scene'):
        yield from geometry_chunks(scene.scene,int(scene.owners[owner]),bounds,to_numpy);return
    if hasattr(scene,'geometry_source'):
        yield from geometry_chunks(scene.geometry_source,owner,bounds,to_numpy);return
    if hasattr(scene,'mesh_groups'):
        if scene.room is not None:yield from geometry_chunks(scene.room,owner,bounds,to_numpy)
        for _,group in scene.mesh_groups:yield from geometry_chunks(group,owner,bounds,to_numpy)
        for index,c,a,h in scene.box_groups:
            obstacle=scene._world_box(index,c,a,h)
            yield from geometry_chunks(obstacle,owner,bounds,to_numpy)
        return
    if hasattr(scene,'components'):
        for part in scene.components:yield from geometry_chunks(part,owner,bounds,to_numpy)
        return
    if hasattr(scene,'geometries'):
        idx=int(scene.scene_indices[owner])
        if idx<0:return
        mesh=scene.geometries[idx]
        for component in (mesh.components if hasattr(mesh,'components') else (mesh,)):
            if bounds is None:
                chunks=(component.points[ids.long()] for ids in component.indices.reshape(-1,3).split(32768))
            else:
                from gr00t.rl.robot_control.proxy_bvh import local_triangle_chunks
                world=component.points.new_tensor([[x,y,z] for x in (bounds[0][0],bounds[1][0]) for y in (bounds[0][1],bounds[1][1]) for z in (bounds[0][2],bounds[1][2])])
                local=world-scene.origins[owner]
                if scene.orientations is not None:
                    inv=scene.orientations[owner].clone();inv[1:]*=-1
                    local=_quat_rotate(inv,local)
                chunks=local_triangle_chunks(component,local.amin(0),local.amax(0))
            for chunk in chunks:
                tri=chunk.double()
                if scene.orientations is not None:tri=_quat_rotate(scene.orientations[owner],tri)
                tri=tri+scene.origins[owner]
                yield 'triangles',tri.detach().cpu().numpy() if to_numpy else tri
        return
    if hasattr(scene,'centers'):
        signs=scene.centers.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        keep=scene.half[owner].amin(-1)>0
        c=scene.centers[owner,keep];a=scene.axes[owner,keep];h=scene.half[owner,keep]
        p=c[:,None]+torch.einsum('bij,bkj->bki',a,signs[None]*h[:,None])
        yield 'boxes',p.detach().cpu().numpy();return
    raise TypeError('Unsupported proxy geometry '+type(scene).__name__)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class LayeredProxy:
    def __init__(self,checker,rows,start,goals,*,cell=.04,border=2.,bands=None,align_grid=False):
        assert len(rows)==1, 'Build one passive scene map at a time; all solves batch environments.'
        row=int(rows[0]);device=start.device
        self.anchor=start[0,:2].detach().double();bounds=torch.cat((start[:,:2],goals[:,:2]),0)-self.anchor
        low=bounds.amin(0).cpu().numpy()-border;high=bounds.amax(0).cpu().numpy()+border
        if align_grid:
            # Start-anchored lattice: goal reordering must not move the raster
            # relative to every existing route. Only the finite window changes.
            low=np.floor(low/cell)*cell;high=np.ceil(high/cell)*cell
        size=np.ceil((high-low)/cell).astype(int)+1;self.low=start.new_tensor(low).float();self.size=start.new_tensor(size-1).float();self.cell=cell
        corners=checker.corners[row].detach().cpu().numpy().copy();height=float(checker.height[row]);corners[...,2]+=height
        # Relative to actual robot ground, not a global z=0 assumption.
        ground=float(checker.proxy_ground_z[row]);self.bands=([(ground+a,ground+b) for a,b in bands] if bands is not None else [(ground+.05,ground+.25),(ground+.25,ground+.50),(ground+.50,ground+.80),(ground+.80,ground+1.25)])
        images=np.zeros((len(self.bands),size[1],size[0]),dtype=np.uint8);anchor=self.anchor.cpu().numpy()
        raw=geometry_chunks(checker.obstacles,row,(np.r_[low+anchor,self.bands[0][0]],np.r_[high+anchor,self.bands[-1][1]]),False)
        from gr00t.rl.robot_control.proxy_bvh import raster_triangles
        device_images=torch.zeros(images.shape,device=device,dtype=torch.int32)
        for kind,values in raw:
            if kind=='triangles':
                local=values.clone();local[...,:2]-=self.anchor
                raster_triangles(local,device_images,low,cell,self.bands)
                continue
            # Clip to finite XY region first. Obstacles outside it cannot contribute.
            xy=values[...,:2]-anchor
            active=(xy.max(1)>=low).all(-1)&(xy.min(1)<=high).all(-1)
            values=values[active]
            for layer,(z0,z1) in enumerate(self.bands):
                selected=values[(values[...,2].max(1)>=z0)&(values[...,2].min(1)<=z1)]
                pts=np.rint((selected[...,:2]-anchor-low)/cell).astype(np.int32)
                for poly in pts:
                    cv2.fillConvexPoly(images[layer],cv2.convexHull(poly).reshape(-1,2),1)
        images|=device_images.cpu().numpy().astype(np.uint8)
        # EDT is a proxy only. Include discretization allowance in optimization.
        fields=np.stack([np.full(im.shape,border,dtype=np.float32)if align_grid and not im.any()
                         else (distance_transform_edt(1-im)-distance_transform_edt(im))*cell for im in images]).astype(np.float32)
        self.fields=torch.from_numpy(fields[:,None]).to(device)
        points=[]
        for z0,z1 in self.bands:
            samples=[]
            for box in corners[(corners[...,2].max(1)>=z0)&(corners[...,2].min(1)<=z1)]:
                # Fill each local collider projection, not only its vertices.
                lo=box[:,:2].min(0);hi=box[:,:2].max(0)
                xs=np.linspace(lo[0],hi[0],max(2,int(np.ceil((hi[0]-lo[0])/.10))+1));ys=np.linspace(lo[1],hi[1],max(2,int(np.ceil((hi[1]-lo[1])/.10))+1))
                xx,yy=np.meshgrid(xs,ys);samples.extend(np.stack((xx.ravel(),yy.ravel()),-1))
            pts=np.unique(np.round(np.asarray(samples).reshape(-1,2)/.015),axis=0)*.015 if samples else np.zeros((1,2))
            points.append(pts)
        width=max(map(len,points));p=np.zeros((len(points),width,2),dtype=np.float32);mask=np.zeros(p.shape[:2],dtype=bool)
        for i,v in enumerate(points):p[i,:len(v)]=v;mask[i,:len(v)]=True
        self.points=torch.from_numpy(p).to(device);self.mask=torch.from_numpy(mask).to(device)


class ProxyBatch:
    """Pack prepared scene maps; every gradient iteration spans all environments."""
    def __init__(self,proxies):
        self.count=len(proxies);self.layers=len(proxies[0].bands)
        h=max(p.fields.shape[-2] for p in proxies);w=max(p.fields.shape[-1] for p in proxies);width=max(p.points.shape[1] for p in proxies)
        device=proxies[0].fields.device
        self.fields=torch.zeros(self.count,self.layers,1,h,w,device=device)
        self.bands=torch.tensor([p.bands for p in proxies],device=device,dtype=torch.float32)
        self.points=torch.zeros(self.count,self.layers,width,2,device=device)
        self.mask=torch.zeros(self.count,self.layers,width,device=device,dtype=torch.bool)
        for i,p in enumerate(proxies):
            self.fields[i]=F.pad(p.fields,(0,w-p.fields.shape[-1],0,h-p.fields.shape[-2]),mode="replicate")
            self.points[i,:,:p.points.shape[1]]=p.points;self.mask[i,:,:p.mask.shape[1]]=p.mask
        self.fields=self.fields.flatten(0,1)
        self.low=torch.stack([p.low for p in proxies]);self.scale=torch.stack([p.size*p.cell for p in proxies])
        self.padded_scale=self.scale.new_tensor([w-1,h-1])[None]*torch.tensor([p.cell for p in proxies],device=device)[:,None]
        self.anchor=torch.stack([p.anchor for p in proxies])

    def gaps(self,poses):
        # [environment,hypothesis,time,pose] -> ONE grid_sample across environments.
        e,s,t,_=poses.shape;p=poses.flatten(1,2);yaw=p[...,2];c,si=yaw.cos(),yaw.sin();x,y=self.points.unbind(-1)
        xx=c[:,None,:,None]*x[:,:,None]-si[:,None,:,None]*y[:,:,None]+p[:,None,:,None,0]
        yy=si[:,None,:,None]*x[:,:,None]+c[:,None,:,None]*y[:,:,None]+p[:,None,:,None,1]
        location=torch.stack((xx,yy),-1)-self.low[:,None,None,None]
        grid=2*location/self.padded_scale[:,None,None,None]-1
        grid=grid.flatten(0,1)
        distance=F.grid_sample(self.fields,grid,align_corners=True,padding_mode='border')[:,0].reshape(e,self.layers,s,t,-1)
        outside=(-location).clamp_min(0).sum(-1)+(location-self.scale[:,None,None,None]).clamp_min(0).sum(-1)
        return distance-outside.reshape(e,self.layers,s,t,-1)


    def volume_gaps(self, points):
        """Query every point with bounded temporary and autograd workspaces."""
        use_checkpoint=getattr(self,"checkpoint_volume_queries",True)
        if use_checkpoint:
            from torch.utils.checkpoint import checkpoint

        e,h,t,p,_=points.shape
        flat=points.reshape(e,1,1,-1,3)
        # Point queries are independent. Retain their order and height-layer
        # reduction, but recompute each small workspace during backward rather
        # than retaining all layer grids for every trajectory hypothesis.
        width=max(1,getattr(self,"volume_workspace_elements",262144)//(e*self.layers))
        chunks=[]
        for part in flat.split(width,dim=3):
            if use_checkpoint and torch.is_grad_enabled() and part.requires_grad:
                value=checkpoint(self._volume_gaps,part,use_reentrant=False)
            else:
                value=self._volume_gaps(part)
            chunks.append(value)
        return torch.cat(chunks,dim=3).reshape(e,h,t,p)

    def _volume_gaps(self, points):
        """One bounded [environment,hypothesis,time,point,xyz] query."""
        e,h,t,p,_=points.shape
        location=points[...,:2]-self.low[:,None,None,None]
        grid=2*location/self.padded_scale[:,None,None,None]-1
        grid=grid[:,None].expand(-1,self.layers,-1,-1,-1,-1).reshape(e*self.layers,h*t,p,2)
        sampled=F.grid_sample(self.fields,grid,align_corners=True,padding_mode='border')[:,0]
        sampled=sampled.reshape(e,self.layers,h,t,p)
        z=points[:,None,...,2]
        lo=self.bands[:,:,0,None,None,None];hi=self.bands[:,:,1,None,None,None]
        vertical=(lo-z).clamp_min(0)+(z-hi).clamp_min(0)
        distance=torch.where(vertical>0,torch.sqrt(sampled.clamp_min(0).square()+vertical.square()+1e-12),sampled)
        return distance.amin(1)
