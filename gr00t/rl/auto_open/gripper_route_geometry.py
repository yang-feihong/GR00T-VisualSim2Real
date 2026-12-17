"""Shared original-hand mesh geometry for the passive EE roadmap."""

import torch

from gr00t.rl.robot_control.precision import planning_precision, planning_tensor

from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class GripperRouteGeometry:
    """Frozen original hand meshes with eight-corner pose carriers for the roadmap.

    Clearance is the signed margin queried against the original convex mesh,
    capped at the requested distance. Negative margins measure inherited
    geometric overlap, rather than reporting a physical
    contact force. No robot/door state or simulation actor is changed.
    """
    supports_query_mask = True

    def __init__(self, obstacles, rows, centers, axes, halves):
        self.obstacles, self.rows = obstacles, rows
        self.centers, self.axes, self.halves = planning_tensor((centers, axes, halves))


    def select(self, rows):
        result=type(self)(self.obstacles, self.rows[rows], self.centers[rows],self.axes[rows], self.halves[rows])
        for name in ('depth_local','original_parts','mesh_spec','mesh_coefficients','measured_pose'):
            if hasattr(self,name):
                value=getattr(self,name)
                setattr(result,name,tuple(v[rows] for v in value) if name in ('original_parts','measured_pose') else value if name=='mesh_spec' else value[rows])
        return result

    def gripper_clearance(self, geometry, positions, orientations, *, maximum_distance_m,
                          query_mask=None):
        # The roadmap passes its selected geometry explicitly through this adapter.
        return geometry.clearance(positions, orientations, maximum_distance_m, query_mask)

    def departure_clear(self,p,q,lengths,dt,allow_escape,*,margin=0.):
        """Use the same original scene with pair history when distance saturates."""
        from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
        signs=p.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
        def world(owner,sample):
            center=p[owner,sample,None]+_quat_rotate(q[owner,sample,None],self.centers[owner])
            axes=_quat_rotate(q[owner,sample,None,None],self.axes[owner])
            return center[:,:,None]+torch.einsum('njac,njka->njkc',axes,
                signs[None,None]*self.halves[owner,:,None])
        owners=torch.arange(len(p),device=p.device)
        history=SceneContactDeparture(self.obstacles,self.rows,world(owners,torch.zeros_like(owners)),
                                      p.new_full((3,),margin),p.shape[1],allow_escape=allow_escape)
        owner,sample=torch.where(torch.arange(p.shape[1],device=p.device)[None]<lengths[:,None])
        for begin in range(0,len(owner),512):
            oi,ss=owner[begin:begin+512],sample[begin:begin+512]
            history.observe(oi,ss,world(oi,ss),p.new_full((3,),margin),dt)
        return history.finish(lengths,dt)

    @planning_precision
    def clearance(self, positions, orientations, maximum_distance, query_mask):
        active = (torch.ones(positions.shape[:-1], device=positions.device, dtype=torch.bool)
                  if query_mask is None else query_mask)
        owner, sample = torch.where(active)
        result = positions.new_full(positions.shape[:-1], maximum_distance)
        if not len(owner):
            return result
        p, q = positions[owner, sample], orientations[owner, sample]
        center = p[:, None] + _quat_rotate(q[:, None], self.centers[owner])
        axes = _quat_rotate(q[:, None, None], self.axes[owner])
        half = self.halves[owner]
        signs = p.new_tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

        corners = center[:, :, None] + torch.einsum(
            'njac,njka->njkc', axes, signs[None, None] * half[:, :, None])
        upper = p.new_full((len(owner),), maximum_distance)
        part_clear = self.obstacles.clear(self.rows[owner], corners, upper[:,None])
        # Most transit samples need a single query. Only near-obstacle samples
        # need signed box inflation to apply the existing contact-escape rule.
        pending = torch.where(~part_clear.all(-1))[0]
        if len(pending):
            obstacles = self.obstacles
            if hasattr(obstacles, 'select_parts'):
                # Reuse exact largest-margin results for this same pose.
                parts = torch.where((~part_clear[pending]).any(0))[0]
                obstacles = obstacles.select_parts(parts)
                pending_corners = corners[pending[:, None], parts[None]]
            else:
                pending_corners = corners if len(pending)==len(owner) else corners[pending]
            # Retain only unresolved samples/parts during the twelve queries.
            del corners
            query = (obstacles.clearance_query(self.rows[owner[pending]],pending_corners,maximum_distance)
                     if hasattr(obstacles,'clearance_query') else
                     lambda margin: obstacles.clear(self.rows[owner[pending]],pending_corners,margin))
            def free(inflation):
                return query(inflation[:,None]).all(-1)
            low = -half[pending].amax(dim=(-1, -2))
            high = upper[pending]
            shrink_free = free(low)
            for _ in range(12):
                mid = (low + high) / 2
                clear = free(mid)
                low = torch.where(clear, mid, low)
                high = torch.where(clear, high, mid)
            upper[pending] = torch.where(shrink_free, low, -torch.inf)
        result[owner, sample] = upper.to(result.dtype)
        return result
