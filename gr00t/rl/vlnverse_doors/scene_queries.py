"""GPU static-room clearance queries; per-environment source grids stay on device."""
import math
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from gr00t.rl.vlnverse_doors.catalog import CollisionGrid


class RoomClearance:
    def __init__(self,records,env_origins,device):
        self.records=records
        from pathlib import Path
        from gr00t.rl.vlnverse_doors.room_geometry import room_triangles
        grids=[]
        shared={}
        for record in records:
            source=Path(record['collision_grid'])
            if record.get('low_obstacles_included') or 'source_usd' not in record:
                grid=CollisionGrid.load(source)
            else:
                destination=source.with_name(source.stem+'_ground015_v1.npz')
                key=str(destination)
                if key in shared:
                    grid=shared[key]
                elif destination.is_file():
                    grid=CollisionGrid.load(destination)
                else:
                    grid=CollisionGrid.load(source)
                    grid.paint(room_triangles(record),lower_z=.015,upper_z=.08)
                    grid.save(destination)
                shared[key]=grid
                record['body_only_collision_grid']=str(source)
                record['collision_grid']=str(destination)
                record['low_obstacles_included']=True
            grids.append(grid)
        self.grids=grids
        shape=np.max([g.occupied.shape for g in grids],axis=0)
        distances=np.zeros((len(grids),*shape),np.float32)
        for row,g in enumerate(grids):
            distance=distance_transform_edt(1-g.occupied)*g.resolution
            distances[row,:distance.shape[0],:distance.shape[1]]=distance
        self.distance=torch.tensor(distances,device=device)
        self.lower=torch.tensor(np.stack([g.lower for g in grids]),device=device,dtype=torch.float32)
        self.resolution=torch.tensor([g.resolution for g in grids],device=device,dtype=torch.float32)
        self.origins=env_origins.to(device)
        self.shape=torch.tensor([g.occupied.shape[::-1] for g in grids],device=device)

    def clearance(self,rows,points_xy):
        rows=rows.long()
        # rows and points have matching leading dimensions; extra point axes are broadcast.
        extra=(1,)*(points_xy.ndim-2)
        shift=(self.origins[rows,:2]+self.lower[rows]).reshape(len(rows),*extra,2)
        res=self.resolution[rows].reshape(len(rows),*extra,1)
        pixels=torch.round((points_xy-shift)/res).long()
        sizes=self.shape[rows].reshape(len(rows),*extra,2)
        valid=((pixels>=0)&(pixels<sizes)).all(-1)
        x=pixels[...,0].clamp(0,self.distance.shape[2]-1)
        y=pixels[...,1].clamp(0,self.distance.shape[1]-1)
        owner=rows.reshape(len(rows),*extra).expand_as(x)
        return torch.where(valid,self.distance[owner,y,x],0.)

    def fit_traversal(self,fsm):
        rows=torch.arange(fsm.num_envs,device=fsm.device)
        forward=fsm.door_forward[:,:2]
        tangent=torch.stack([-forward[:,1],forward[:,0]],-1)
        desired=((fsm.through_command_xy-fsm.initial_door_root[:,:2])*forward).sum(-1)
        lateral=((fsm.through_command_xy-fsm.initial_door_root[:,:2])*tangent).sum(-1)
        # Include the exact original endpoint: an unobstructed route must not
        # be shortened just because the query grid rounds its depth down.
        depth=.50+(desired[:,None]-.50)*torch.linspace(0,1,96,device=fsm.device)[None]
        centers=fsm.initial_door_root[:,None,:2]+depth[:,:,None]*forward[:,None]+lateral[:,None,None]*tangent[:,None]
        geometry=getattr(getattr(fsm,'env',None),'_door_robot_reset_geometry',None)
        if geometry is not None:
            joints=fsm.env.robot.data.joint_pos.clone()
            joints[:,fsm.env.arm_joint_ids]=fsm.middle_arm_joint_target
            body_center,body_axes=geometry.local_boxes(joints)
            signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],device=fsm.device,dtype=body_center.dtype)
            corners=body_center[:,:,None]+torch.einsum('rbij,bkj->rbki',body_axes,signs[None]*geometry.half[:,None])
            lower=corners[...,:2].amin((1,2));upper=corners[...,:2].amax((1,2))
            # A neutral FK snapshot omits the forward foot swing and braking
            # runout seen in the low-level gait. Keep those before the wall.
            lower[:,0]-=.05
            upper[:,0]+=.15
            # Feet swing laterally beyond the frozen neutral FK footprint.
            lower[:,1]-=.08
            upper[:,1]+=.08
            u,v=torch.meshgrid(torch.linspace(0,1,32,device=fsm.device),torch.linspace(0,1,24,device=fsm.device),indexing='ij')
            unit=torch.stack([u.flatten(),v.flatten()],-1)
            offsets=lower[:,None]+unit[None]*(upper-lower)[:,None]
        else:
            offsets=torch.tensor([[x,y] for x in (-.40,-.15,.10,.35,.60,.75) for y in (-.35,0.,.35)],device=fsm.device)[None].expand(fsm.num_envs,-1,-1)
        points=centers[:,:,None]+offsets[:,None,:,0:1]*forward[:,None,None]+offsets[:,None,:,1:2]*tangent[:,None,None]
        clear=(self.clearance(rows,points)>=.025).all(-1)
        # Never skip a blocked interval to select a farther island.
        prefix=clear.to(torch.int32).cumprod(-1).bool()
        eligible=prefix&(depth<=desired[:,None]+1e-5)
        best=torch.where(eligible,depth,0.).amax(-1)
        available=best>=.50
        # A blocked final crossing is a traversal-stage result, not an asset
        # initialization error. Preserve the requested line/endpoint until that
        # stage for unavailable rows; never invent another lateral route.
        fsm.room_traversal_available=available
        best=torch.where(available,best,desired)
        from gr00t.rl.auto_open.control import THROUGH_TAIL_TARGET_DISTANCE, THROUGH_TAIL_RELEASE_DISTANCE
        shortening=(desired-best).clamp_min(0.)
        fsm.through_command_xy=fsm.through_command_xy-shortening[:,None]*forward
        fsm.through_tail_target_distance=THROUGH_TAIL_TARGET_DISTANCE-shortening
        fsm.through_tail_release_distance=THROUGH_TAIL_RELEASE_DISTANCE-shortening
        fsm.room_traversal_depth=best
        fsm.room_original_traversal_depth=desired

    def _room_geometries(self):
        if not hasattr(self, '_geometry_groups'):
            from gr00t.rl.vlnverse_doors.room_geometry import RoomGeometry, room_triangles
            groups={}
            for row,record in enumerate(self.records):
                key=(record['source_usd'],record['source_prim'])
                if key not in groups:
                    groups[key]=[RoomGeometry(room_triangles(record),self.origins.device),[]]
                groups[key][1].append(row)
            self._geometry_groups=list(groups.values())
        return self._geometry_groups

