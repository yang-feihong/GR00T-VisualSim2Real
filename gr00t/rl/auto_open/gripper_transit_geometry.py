"""Original gripper collision meshes at the commanded aperture during passive EE transit."""
import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.precision import planning_precision


class GripperTransitGeometry:
    """The same immutable original convex parts used by joint grasp planning.

    A single aperture column is a static roadmap query. Multiple columns are
    the exact aperture schedule of an already timed command trajectory.
    """
    supports_query_mask = True
    # Vertex reconstruction remains bounded by OriginalMeshScene's workspace.
    # Larger pose batches amortize the unchanged original-mesh query launches.
    query_batch_size = 512

    def __init__(self, scene, rows, model, apertures):
        from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
        self.scene, self.rows, self.model = OriginalMeshScene(scene,model.original_mesh_spec), rows, model
        width = apertures.shape[-1] if apertures.ndim > 1 else 1
        self.apertures = apertures.double().reshape(len(rows), width)

    def select(self, rows):
        return type(self)(self.scene, self.rows[rows], self.model, self.apertures[rows])


    def gripper_clearance(self, geometry, positions, orientations, *, maximum_distance_m,
                          query_mask=None):
        return geometry.clearance(positions, orientations, maximum_distance_m, query_mask)

    def world_corners(self, p, q, angles):
        """Original-mesh carrier construction shared by distance and pair checks."""
        model = self.model
        signs = p.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        low, high = model.fixed_box_corners.amin(-2), model.fixed_box_corners.amax(-2)
        fixed = (low+high)[None,:,None]/2 + signs[None,None]*(high-low)[None,:,None]/2
        low, high = model.moving_box_corners.amin(-2), model.moving_box_corners.amax(-2)
        moving = (low+high)[None,:,None]/2 + signs[None,None]*(high-low)[None,:,None]/2
        moving = rotate(model.moving_pose(angles)[:,None,None], moving) + model.pivot
        local = torch.cat((fixed.expand(len(p),-1,-1,-1), moving), 1)
        return p[:,None,None] + rotate(q[:,None,None], local)

    def initial_contact_screen(self, p, q, allow_escape, initial_pose, *, margin=.003, query_mask=None):
        """Proposal screen only; dense departure history remains authoritative."""
        from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
        start, start_q, start_a = initial_pose
        departure = SceneContactDeparture(self.scene,self.rows,
            self.world_corners(start,start_q,start_a),margin,1,allow_escape=allow_escape)
        result = torch.ones(p.shape[:2],device=p.device,dtype=torch.bool)
        active = torch.ones_like(result) if query_mask is None else query_mask
        owner, sample = torch.where(active)
        for begin in range(0,len(owner),self.query_batch_size):
            oi, si = owner[begin:begin+self.query_batch_size],sample[begin:begin+self.query_batch_size]
            angles = self.apertures[oi,0 if self.apertures.shape[1]==1 else si]
            world = self.world_corners(p[oi,si],q[oi,si],angles)
            result[oi,si] = departure.screen(oi,world,margin,torch.zeros_like(oi))
        return result

    def departure_clear(self, p, q, lengths, dt, allow_escape, *, margin=.003, sample_times_s=None, ignored_prefix=None):
        """Pair-specific real-start allowance; no new collision or recontact."""
        from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
        departure = SceneContactDeparture(self.scene,self.rows,
            self.world_corners(p[:,0],q[:,0],self.apertures[:,0]),margin,p.shape[1],allow_escape=allow_escape)
        active = torch.arange(p.shape[1],device=p.device)[None] < lengths[:,None]
        ignored = torch.zeros_like(active)
        if ignored_prefix is not None:
            ignored=active & (torch.arange(p.shape[1],device=p.device)[None]<=ignored_prefix[:,None])
            # Ignored samples neither reject nor manufacture separation.
            # Original start ownership and the absolute grace clock survive.
            departure.observed[ignored]=True
            departure.pairs[ignored]=False
            departure.separations[ignored]=False
            active &= ~ignored
        owner, sample = torch.where(active)
        for begin in range(0,len(owner),self.query_batch_size):
            oi, si = owner[begin:begin+self.query_batch_size],sample[begin:begin+self.query_batch_size]
            angles = self.apertures[oi,0 if self.apertures.shape[1]==1 else si]
            world = self.world_corners(p[oi,si],q[oi,si],angles)
            departure.observe(oi,si,world,margin,dt,
                sample_times_s=None if sample_times_s is None else sample_times_s[oi,si])
        accepted = departure.sample_acceptance(lengths,dt,sample_times_s=sample_times_s)
        return (accepted | ignored).all(-1)

    @planning_precision
    def clear_at_margin(self, positions, orientations, margin, query_mask=None):
        """Exact original-mesh predicate without twelve distance bisections."""
        active = torch.ones(positions.shape[:2],device=positions.device,dtype=torch.bool) if query_mask is None else query_mask
        owner,sample=torch.where(active)
        result=torch.ones_like(active)
        for begin in range(0,len(owner),self.query_batch_size):
            oi,si=owner[begin:begin+self.query_batch_size],sample[begin:begin+self.query_batch_size]
            angle=self.apertures[oi,0 if self.apertures.shape[1]==1 else si]
            corners=self.world_corners(positions[oi,si],orientations[oi,si],angle)
            result[oi,si]=self.scene.clear(self.rows[oi],corners,corners.new_full((len(oi),1),margin)).all(-1)
        return result

    @planning_precision
    def clearance(self, positions, orientations, maximum_distance, query_mask):
        active = (torch.ones(positions.shape[:-1], device=positions.device, dtype=torch.bool)
                  if query_mask is None else query_mask)
        owner, sample = torch.where(active)
        result = positions.new_full(positions.shape[:-1], maximum_distance)
        model = self.model
        fixed_low, fixed_high = model.fixed_box_corners.amin(-2), model.fixed_box_corners.amax(-2)
        moving_low, moving_high = model.moving_box_corners.amin(-2), model.moving_box_corners.amax(-2)
        fixed_half = (fixed_high-fixed_low)/2
        moving_half = (moving_high-moving_low)/2
        for begin in range(0, len(owner), self.query_batch_size):
            oi, si = owner[begin:begin+self.query_batch_size], sample[begin:begin+self.query_batch_size]
            angle = self.apertures[oi, 0 if self.apertures.shape[1] == 1 else si]
            p, q = positions[oi, si], orientations[oi, si]
            world = self.world_corners(p,q,angle)
            upper = p.new_full((len(oi),), maximum_distance)
            part_clear = self.scene.clear(self.rows[oi], world, upper[:,None])
            pending = torch.where(~part_clear.all(-1))[0]
            if len(pending):
                # Each part already clear at the largest inflation remains
                # clear at every smaller bisection margin for this same pose.
                # Cache that exact result; every unresolved original part still
                # uses the identical mesh query and all twelve iterations.
                parts = torch.where((~part_clear[pending]).any(0))[0]
                scene = self.scene.select_parts(parts)
                pending_world = world[pending][:, parts]
                query = scene.clearance_query(self.rows[oi[pending]],pending_world,maximum_distance)
                def free(inflation):
                    return query(inflation[:,None]).all(-1)
                radius = torch.maximum(fixed_half.amax(), moving_half.amax())
                low = -radius.expand(len(pending)).clone()
                high = upper[pending]
                shrink_free = free(low)
                for _ in range(12):
                    mid = (low+high)/2
                    clear = free(mid)
                    low = torch.where(clear, mid, low)
                    high = torch.where(clear, high, mid)
                upper[pending] = torch.where(shrink_free, low, -torch.inf)
            result[oi, si] = upper
        return result

    @planning_precision
    def positive_clearance(self, positions, orientations, maximum_distance, query_mask):
        """Volume-cover proximity for soft ranking; never a hard certificate."""
        if positions.is_cuda:
            from gr00t.rl.auto_open.gripper_soft_clearance import supports_soft_cover, soft_clearance
            if supports_soft_cover(self.scene.scene):
                return soft_clearance(self,positions,orientations,maximum_distance,query_mask)
        return self.clearance(positions,orientations,maximum_distance,query_mask).clamp_min(0)
