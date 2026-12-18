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
    spec.contact_part_bodies = original.mesh_spec.contact_part_bodies
    if hasattr(original, 'measured_pose'):
        result.measured_pose = original.measured_pose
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
        self.contact_state=getattr(scene,"contact_state",None)


class TaskRouteGeometry:
    supports_query_mask=True
    def __init__(self,spec,vertices,scene,rows,panel_index,measured_pose=None):
        self.measured_pose = measured_pose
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
            self.scene,self.rows[owners],self.panel_index,
            None if self.measured_pose is None else tuple(v[owners] for v in self.measured_pose))

    def gripper_clearance(self,geometry,positions,orientations,maximum_distance_m,query_mask=None):
        return geometry.clearance(positions,orientations,maximum_distance_m,query_mask)

    @property
    def contact_part_bodies(self):
        return getattr(self.spec, 'contact_part_bodies', None)

    def contact_obstacle_bounds(self, rows):
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bounds
        return authored_obstacle_bounds(self.obstacles, rows)

    def contact_obstacle_bodies(self, rows):
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bodies
        return authored_obstacle_bodies(self.obstacles, rows)

    def contact_start_corners(self, rows):
        if self.measured_pose is None:
            return None
        # Histories use scene row ids; geometry owners can be a selected batch.
        lookup = torch.full((int(self.rows.max())+1,), -1, device=self.rows.device, dtype=torch.long)
        lookup[self.rows] = torch.arange(len(self.rows), device=self.rows.device)
        owner = lookup[rows]
        p,q = (v[owner] for v in self.measured_pose)
        return p[:,None,None]+quat_rotate(q[:,None,None],self.vertices[owner])

    def clear_pairs(self,rows,vertices,margin):
        """Preserve authored identities for the exact task hull query."""
        return scene_mesh_pairs(self.obstacles,rows,vertices,self.spec,margin,
                                affine_topology=True)

    def contact_clear(self,p,q,lengths,dt):
        """Certify real-start departure; binary -inf gaps cannot encode grace."""
        from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
        def world(owner,sample):
            return p[owner,sample,None,None]+quat_rotate(q[owner,sample,None,None],self.vertices[owner])
        owners=torch.arange(len(p),device=p.device)
        margin=.003-1e-7
        history=SceneContactDeparture(self,self.rows,world(owners,torch.zeros_like(owners)),
                                      margin,p.shape[1])
        owner,sample=torch.where(torch.arange(p.shape[1],device=p.device)[None]<lengths[:,None])
        for begin in range(0,len(owner),128):
            oi,ss=owner[begin:begin+128],sample[begin:begin+128]
            history.observe(oi,ss,world(oi,ss),margin,dt)
        return history.finish(lengths,dt)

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
    if len(parts)!=49:
        raise ValueError('Insertion proxy requires the authored 25 fixed / 24 moving gripper topology')
    groups=[torch.cat(parts[:23],1),parts[23],parts[24],parts[25],
            torch.cat(parts[26:49],1)]
    # The shared hull keeps the fixed 26-direction support frame; exact scene
    # triangle queries need no obstacle-derived axes.
    spec,vertices=outer_parts(groups,support_directions(endq))
    spec.contact_part_bodies=vertices.new_tensor([0,0,0,1,1],dtype=torch.long)
    return TaskRouteGeometry(spec,vertices,scene,original.rows,panel_index,
                             getattr(original,'measured_pose',None))
