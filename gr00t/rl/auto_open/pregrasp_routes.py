"""Opening pregrasp geometry adapter over the shared passive EE roadmap."""

import torch

from gr00t.rl.robot_control.precision import planning_precision, planning_tensor

from gr00t.rl.robot_control.motion_planning import plan_ee_path
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class PregraspRouteGeometry:
    """Frozen jaw OBBs in EE coordinates and shared scene obstacle queries.

    Clearance is the signed uniform inflation of the two jaw boxes that remains
    free, capped at the requested distance. Negative inflation measures inherited
    overlap conservatively with these boxes, rather than reporting a physical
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
        for name in ('fixed', 'moving'):
            body = state['robot_body_state_w'][rows, geometry[name + '_body_idx'], :7]
            points = geometry[name + '_points']
            low, high = points.amin(0), points.amax(0)
            world_center = body[:, :3] + _quat_rotate(body[:, 3:7], (low + high)[None] / 2)
            centers.append(_quat_rotate(inverse, world_center - start))
            world_axes = _quat_rotate(body[:, None, 3:7], basis[None])
            axes.append(_quat_rotate(inverse[:, None], world_axes))
            halves.append(((high - low) / 2).clamp_min(1e-6).expand(len(rows), -1))
        return cls(obstacles, rows, torch.stack(centers, 1), torch.stack(axes, 1),
                   torch.stack(halves, 1))

    def select(self, rows):
        return type(self)(self.obstacles, self.rows[rows], self.centers[rows],
                          self.axes[rows], self.halves[rows])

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
            extent = (half[indices] + inflation[:, None, None]).clamp_min(1e-7)
            corners = center[indices, :, None] + torch.einsum(
                'njac,njka->njkc', axes[indices], signs[None, None] * extent[:, :, None])
            return self.obstacles.clear(self.rows[owner[indices]], corners, p.new_zeros(3)).all(-1)

        indices = torch.arange(len(owner), device=p.device)
        upper = p.new_full((len(owner),), maximum_distance)
        safe = free(indices, upper)
        # Most transit samples need a single query. Only near-obstacle samples
        # need signed box inflation to apply the existing contact-escape rule.
        pending = indices[~safe]
        if len(pending):
            low = -half[pending].amin(dim=(-1, -2))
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
def plan_pregrasp_route(obstacles, state, rows, geometry, end, end_q, joint_ids, limits):
    """Keep the selected target and base fixed; search only the EE transit route."""
    scene = PregraspRouteGeometry.from_state(obstacles, state, rows, geometry)
    local = {key: state[key][rows] for key in ('ee_pos', 'ee_orn', 'root_states')}
    local['arm_joint_positions'] = state['dof_pos'][rows][:, joint_ids]
    return plan_ee_path(local, end, end_q, limits, scene, scene)


def sampled_pregrasp_route_clear(obstacles, state, rows, geometry, positions, orientations, lengths):
    """Check the actual resampled references, including their rotation interpolation."""
    from gr00t.rl.robot_control.path_acceptance import lower_bound_path
    scene = PregraspRouteGeometry.from_state(obstacles, state, rows, geometry)
    active = torch.arange(positions.shape[1], device=positions.device)[None] < lengths[:, None]
    gap = scene.clearance(positions, orientations, .0061, active)
    return lower_bound_path(gap, .006, positions, active, orientations=orientations, distance_m=.03)
