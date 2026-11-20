"""Opening pregrasp geometry adapter over the shared passive EE roadmap."""

import torch

from gr00t.rl.robot_control.precision import planning_precision, planning_tensor

from gr00t.rl.robot_control.motion_planning import plan_ee_path
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class PregraspRouteGeometry:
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

    @classmethod
    @planning_precision
    def from_state(cls, obstacles, state, rows, geometry):
        start = state['ee_pos'][rows]
        inverse = state['ee_orn'][rows].clone()
        inverse[:, 1:] *= -1
        centers, axes, halves = [], [], []
        basis = torch.eye(3, device=start.device, dtype=start.dtype)
        from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
        parts=[]
        for name in ('fixed','moving'):
            body=state['robot_body_state_w'][rows,geometry[name+'_body_idx'],:7]
            for points in geometry[name+'_convex_parts']:
                world=body[:,None,:3]+_quat_rotate(body[:,None,3:7],points[None])
                parts.append(_quat_rotate(inverse[:,None],world-start[:,None]))
        low=torch.stack([p.amin(1) for p in parts],1);high=torch.stack([p.amax(1) for p in parts],1)
        if '_pregrasp_original_spec' not in geometry:
            geometry['_pregrasp_original_spec']=ConvexParts(parts)
        spec=geometry['_pregrasp_original_spec']
        coefficients=spec.coefficients_for_parts(parts)
        result=cls(OriginalMeshScene(obstacles,spec,coefficients,rows),rows,(low+high)/2,
                   basis[None,None].expand(len(rows),len(parts),3,3),(high-low)/2)
        result.original_parts=tuple(parts);result.mesh_spec=spec;result.mesh_coefficients=coefficients
        return result

    def select(self, rows):
        result=type(self)(self.obstacles, self.rows[rows], self.centers[rows],self.axes[rows], self.halves[rows])
        for name in ('depth_local','original_parts','mesh_spec','mesh_coefficients'):
            if hasattr(self,name):
                value=getattr(self,name)
                setattr(result,name,tuple(v[rows] for v in value) if name=='original_parts' else value if name=='mesh_spec' else value[rows])
        return result

    def gripper_clearance(self, geometry, positions, orientations, *, maximum_distance_m,
                          query_mask=None):
        # The roadmap passes its selected geometry explicitly through this adapter.
        return geometry.clearance(positions, orientations, maximum_distance_m, query_mask)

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

        def free(indices, inflation):
            extent = half[indices]
            corners = center[indices, :, None] + torch.einsum(
                'njac,njka->njkc', axes[indices], signs[None, None] * extent[:, :, None])
            return self.obstacles.clear(self.rows[owner[indices]], corners, inflation[:,None]).all(-1)

        indices = torch.arange(len(owner), device=p.device)
        upper = p.new_full((len(owner),), maximum_distance)
        safe = free(indices, upper)
        # Most transit samples need a single query. Only near-obstacle samples
        # need signed box inflation to apply the existing contact-escape rule.
        pending = indices[~safe]
        if len(pending):
            low = -half[pending].amax(dim=(-1, -2))
            high = upper[pending]
            shrink_free = free(pending, low)
            for _ in range(12):
                mid = (low + high) / 2
                clear = free(pending, mid)
                low = torch.where(clear, mid, low)
                high = torch.where(clear, high, mid)
            upper[pending] = torch.where(shrink_free, low, -torch.inf)
        result[owner, sample] = upper.to(result.dtype)
        return result


@planning_precision
def plan_pregrasp_route(obstacles, state, rows, geometry, end, end_q, joint_ids, limits, *, dt=.02):
    """Keep the selected target and base fixed; search only the EE transit route."""
    scene = PregraspRouteGeometry.from_state(obstacles, state, rows, geometry)
    local = {key: state[key][rows] for key in ('ee_pos', 'ee_orn', 'root_states')}
    local['arm_joint_positions'] = state['dof_pos'][rows][:, joint_ids]
    return plan_ee_path(local, end, end_q, limits, scene, scene, dt=dt)


def sampled_pregrasp_route_clear(obstacles, state, rows, geometry, positions, orientations, lengths, *, dt=.02,
                                 measured_start=False):
    """Check the actual resampled references, including their rotation interpolation."""
    from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear
    scene = PregraspRouteGeometry.from_state(obstacles, state, rows, geometry)
    if measured_start:
        # Publication can replace reference zero. Its contact must never become
        # a new inherited contact: seed history from the same measured state
        # used by the original search, at the same t=0 as reference zero.
        from gr00t.rl.robot_control.path_acceptance import contact_departure
        positions = torch.cat((state['ee_pos'][rows, None].to(positions), positions), 1)
        orientations = torch.cat((state['ee_orn'][rows, None].to(orientations), orientations), 1)
        active = torch.arange(positions.shape[1],device=rows.device)[None] < lengths[:,None]+1
        gap = scene.gripper_clearance(scene,positions,orientations,maximum_distance_m=.0061)
        times = (torch.arange(positions.shape[1],device=rows.device,dtype=gap.dtype)-1).clamp_min(0)[None]*dt
        return contact_departure(gap,active,dt,sample_times_s=times,endpoint_clearance_m=.006)
    return sampled_ee_contact_clear(scene, scene, positions, orientations, lengths, dt)


class ReleasedHandleRouteGeometry:
    """Frozen open gripper against scene bounds and exact selected-lever CAD.

    The handle inside the jaw pocket must not collide with its enclosing OBB.
    Other scene objects remain checked by the unchanged geometry adapter.
    """
    supports_query_mask = True

    def __init__(self, base, lever, model, angles):
        self.base, self.lever, self.model, self.angles = base, lever, model, angles
        self.rows = base.rows

    def select(self, rows):
        return type(self)(self.base.select(rows), self.lever, self.model, self.angles[rows])

    def gripper_clearance(self, geometry, positions, orientations, *, maximum_distance_m, query_mask=None):
        return geometry.clearance(positions, orientations, maximum_distance_m, query_mask)

    @planning_precision
    def clearance(self, positions, orientations, maximum_distance, query_mask):
        result = self.base.clearance(positions, orientations, maximum_distance, query_mask)
        active = (torch.ones(positions.shape[:-1],device=positions.device,dtype=torch.bool)
                  if query_mask is None else query_mask)
        owner, sample = torch.where(active)
        if len(owner):
            fg, mg, _, _ = self.lever.gaps(self.rows[owner], self.model,
                positions[owner,sample], orientations[owner,sample], self.angles[owner],
                maximum_distance=maximum_distance)
            result[owner,sample] = torch.minimum(result[owner,sample],torch.minimum(fg,mg))
        return result
