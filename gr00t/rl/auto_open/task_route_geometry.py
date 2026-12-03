"""Task-local convex hand hulls scored against the door's authored shapes."""
import torch
from gr00t.rl.robot_control.insertion_math import quat_rotate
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


class _ExactSlots:
    """Name the door-owned slots one obstacle walk must visit.

    Every rigid slot plus the static frame participates, whatever shape
    authored it: CAD meshes and analytic primitives alike carry the panel,
    handle and frame. Room geometry is outside this task-local scoring pass.
    """
    room=None

    def __init__(self,scene,slots,boxes):
        self.mesh_groups=slots
        self.box_groups=boxes
        # Analytic slots keep body-local bounds; the shared walk needs the
        # measured body poses to place them in the world.
        self.body=scene.body


class TaskRouteGeometry:
    supports_query_mask=True
    def __init__(self,spec,vertices,scene,rows,panel_index):
        self.spec,self.vertices=spec,vertices
        self.scene,self.rows,self.panel_index=scene,rows,panel_index
        # Score against the door's own authored shapes: panel, handle and
        # frame, whether triangulated or analytic. Room walls are not part of
        # this task-local scoring pass.
        self.obstacles=_ExactSlots(scene,[(index,group) for index,group in scene.mesh_groups
            if group.geometries],list(scene.box_groups))
        self.centers=(vertices.amin(2)+vertices.amax(2))/2

    def select(self,owners):
        return type(self)(self.spec,self.vertices[owners],
            self.scene,self.rows[owners],self.panel_index)

    def gripper_clearance(self,geometry,positions,orientations,maximum_distance_m,query_mask=None):
        return geometry.clearance(positions,orientations,maximum_distance_m,query_mask)

    def clearance(self,p,q,maximum_distance,query_mask=None):
        result=p.new_full(p.shape[:-1],maximum_distance)
        mask=torch.ones_like(result,dtype=torch.bool) if query_mask is None else query_mask
        owner,sample=torch.where(mask)
        for begin in range(0,len(owner),128):
            oi,ss=owner[begin:begin+128],sample[begin:begin+128]
            vertices=p[oi,ss,None,None]+quat_rotate(q[oi,ss,None,None],self.vertices[oi])
            pairs,strict=scene_mesh_pairs(self.obstacles,self.rows[oi],vertices,self.spec,.003-1e-7,
                affine_topology=True)
            clear=strict.all(-1)&pairs.flatten(1).all(-1)
            result[oi,ss]=result[oi,ss].masked_fill(~clear,-torch.inf)
        return result


def insertion_search_geometry(original,scene,endq,panel_index):
    parts=original.original_parts
    if len(parts)!=51:
        raise ValueError('Insertion proxy requires the authored 26 fixed / 24 moving / wrist topology')
    groups=[torch.cat(parts[:23],1),parts[23],parts[24],parts[25],parts[26],
            torch.cat(parts[27:50],1),parts[50]]
    # The shared hull keeps the fixed 26-direction support frame; exact scene
    # triangle queries need no obstacle-derived axes.
    spec,vertices=outer_parts(groups,support_directions(endq))
    return TaskRouteGeometry(spec,vertices,scene,original.rows,panel_index)
