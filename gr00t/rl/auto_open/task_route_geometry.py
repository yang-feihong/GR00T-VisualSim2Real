"""Task-local convex proposals; original CAD certification admits final outputs."""
import torch
from gr00t.rl.robot_control.insertion_math import quat_rotate, quat_conjugate
from gr00t.rl.robot_control.convex_proxy import outer_parts, support_directions
from gr00t.rl.robot_control.convex_mesh_collision import scene_mesh_pairs
from gr00t.rl.auto_open.gripper_route_geometry import GripperRouteGeometry


def reduced_hand_geometry(original):
    spec,vertices=outer_parts(original.original_parts)
    low=vertices.amin(2);high=vertices.amax(2)
    axes=torch.eye(3,device=low.device,dtype=low.dtype).expand(len(low),len(spec.parts),3,3)
    result=GripperRouteGeometry(None,original.rows,(low+high)/2,axes,(high-low)/2)
    result.original_parts=tuple(vertices[:,i,:size] for i,size in enumerate(spec.vertex_sizes))
    result.mesh_spec=spec
    result.mesh_coefficients=spec.coefficients_for_parts(result.original_parts)
    result.depth_local=original.depth_local
    return result


def scene_bounds(scene,rows):
    """One OBB per authored collider, including heterogeneous mesh assets."""
    centers=[];axes=[];halves=[]
    for index,c,a,h in scene.box_groups:
        obstacle=scene._world_box(index,c,a,h)
        centers.append(obstacle.centers[rows]);axes.append(obstacle.axes[rows]);halves.append(h[rows])
    for index,group in scene.mesh_groups:
        if not group.geometries:continue
        # Static CAD bounds are shared by asset. No per-environment planning loop.
        if not hasattr(group,'_task_bounds'):
            bounds=[]
            for mesh in group.geometries:
                tri=mesh.points[mesh.indices.reshape(-1,3).long()].double()
                labels=mesh.face_groups
                items=[]
                for part in range(max(1,mesh.group_count)):
                    value=tri if not mesh.group_count else tri[labels==part]
                    if len(value):items.append(torch.stack((value.amin((0,1)),value.amax((0,1)))))
                bounds.append(torch.stack(items))
            width=max(len(v)for v in bounds)
            padded=rows.new_zeros((len(bounds),width,2,3),dtype=torch.float64)
            for i,value in enumerate(bounds):padded[i,:len(value)]=value
            group._task_bounds=padded
        ids=group.scene_indices[rows]
        value=group._task_bounds[ids.clamp_min(0)]
        low,high=value.unbind(2);body=scene.body[rows,index,:7].double()
        centers.append(body[:,None,:3]+quat_rotate(body[:,None,3:7],(low+high)/2))
        eye=torch.eye(3,device=body.device,dtype=body.dtype).expand(len(rows),low.shape[1],3,3)
        axes.append(quat_rotate(body[:,None,None,3:7],eye.transpose(-1,-2)).transpose(-1,-2))
        halves.append((high-low)/2*(ids>=0)[:,None,None])
    if not centers:raise ValueError('Task route requires door collision geometry')
    return torch.cat(centers,1),torch.cat(axes,1),torch.cat(halves,1)


class TaskRouteGeometry:
    supports_query_mask=True
    def __init__(self,spec,vertices,bounds,scene,rows,panel_index):
        self.spec,self.vertices=spec,vertices
        self.oc,self.oa,self.oh=bounds
        self.scene,self.rows,self.panel_index=scene,rows,panel_index
        self.centers=(vertices.amin(2)+vertices.amax(2))/2

    def select(self,owners):
        return type(self)(self.spec,self.vertices[owners],
            (self.oc[owners],self.oa[owners],self.oh[owners]),self.scene,self.rows[owners],self.panel_index)

    def gripper_clearance(self,geometry,positions,orientations,maximum_distance_m,query_mask=None):
        return geometry.clearance(positions,orientations,maximum_distance_m,query_mask)

    def clearance(self,p,q,maximum_distance,query_mask=None):
        from gr00t.rl.robot_control.planning_budget import check_planning_budget
        check_planning_budget()
        result=p.new_full(p.shape[:-1],maximum_distance)
        mask=torch.ones_like(result,dtype=torch.bool) if query_mask is None else query_mask
        owner,sample=torch.where(mask)
        for begin in range(0,len(owner),128):
            oi,ss=owner[begin:begin+128],sample[begin:begin+128]
            vertices=p[oi,ss,None,None]+quat_rotate(q[oi,ss,None,None],self.vertices[oi])
            gap=self.spec.signed_box_gaps(vertices,self.oc[oi],self.oa[oi],self.oh[oi],maximum_distance)
            gap=gap.masked_fill((self.oh[oi].amin(-1)<=0)[:,None],torch.inf)
            result[oi,ss]=gap.amin((1,2)).clamp_max(maximum_distance)
            pairs,strict=scene_mesh_pairs(self.scene,self.rows[oi],vertices,self.spec,.003-1e-7,
                panel_only=True,panel_index=self.panel_index,affine_topology=True)
            clear=strict.all(-1)&pairs.flatten(1).all(-1)
            result[oi,ss]=result[oi,ss].masked_fill(~clear,-torch.inf)
        return result


def insertion_search_geometry(original,scene,endq,panel_index):
    parts=original.original_parts
    if len(parts)!=51:
        raise ValueError('Insertion proxy requires the authored 26 fixed / 24 moving / wrist topology')
    groups=[torch.cat(parts[:23],1),parts[23],parts[24],parts[25],parts[26],
            torch.cat(parts[27:50],1),parts[50]]
    bounds=scene_bounds(scene,original.rows)
    # A common support frame across the batch conservatively encloses every
    # owner, including repeated and sparse scene indices.
    endpoint_axes=quat_rotate(quat_conjugate(endq)[:,None,None],bounds[1].transpose(-1,-2)).reshape(-1,3)
    dirs=torch.cat((support_directions(endq),endpoint_axes,-endpoint_axes),0).unique(dim=0)
    spec,vertices=outer_parts(groups,dirs)
    return TaskRouteGeometry(spec,vertices,bounds,scene,original.rows,panel_index)
