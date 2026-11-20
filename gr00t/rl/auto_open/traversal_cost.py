"""Door-frame half-ray clearance cost for the quadruped, including all legs.

This is a soft route preference. Certification still uses the original full
robot collision checker, floor support, passage side, and real-start clock.
"""
import numpy as np
import torch
from scipy.spatial import ConvexHull

from gr00t.rl.robot_control.base_trajectory import wrapped_angle
from gr00t.rl.robot_control.pose_collision import route_is_clear
from gr00t.rl.robot_control.precision import command_tensor, planning_precision


def frame_ray_origins(center, hinge, forward):
    """Inner jamb projections on the crossing plane, in the actual world frame."""
    normal = forward[:, :2]
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
    relative = hinge[:, :2] - center[:, :2]
    mid = center[:, :2]
    width = (relative * tangent).sum(-1).abs()
    return mid[:, None] + width[:, None, None] * tangent[:, None] * center.new_tensor([-1., 1.])[None, :, None]


def quadruped_collider_mask(model):
    """Exclude the mounted arm, never the thighs, calves, or feet."""
    return torch.tensor([
        model.names[i] == 'base_link' or model.names[i].startswith(('FL_', 'FR_', 'RL_', 'RR_'))
        for i in model.body_indices.tolist()], device=model.half.device, dtype=torch.bool)


class FrameRayCost:
    safe_distance = .30
    weight = 40.
    yaw_weight = .1
    yaw_radius = .5
    resolution = .01

    @planning_precision
    def __init__(self, corners, mask, frame_points, forward, start):
        # One small host transfer per planning batch; no hull construction in
        # the route/collision loop. Pad with repeated vertices, not a new bound.
        clouds = corners[:, mask, :, :2].flatten(1, 2).detach().cpu().numpy()
        polygons = [cloud[ConvexHull(cloud).vertices] for cloud in clouds]
        count = max(map(len, polygons))
        padded = np.stack([np.concatenate((p, np.repeat(p[-1:], count-len(p), axis=0))) for p in polygons])
        self.hull = start.new_tensor(padded)
        self.points = frame_points.to(start)
        direction = forward[:, :2].to(start)
        side = ((start[:, :2]-self.points.mean(1))*direction).sum(-1)
        self.direction = direction * torch.where(side >= 0., 1., -1.)[:, None]

    def distance(self, owners, poses):
        """Exact polygon/half-ray distance, including intersections and end caps."""
        c, s = poses[:, 2].cos(), poses[:, 2].sin()
        rot = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
        polygon = self.hull[owners] @ rot.transpose(-1, -2) + poses[:, None, :2]
        edge = polygon.roll(-1, 1)-polygon
        rel = self.points[owners, :, None]-polygon[:, None]
        u = ((rel*edge[:, None]).sum(-1)/edge.square().sum(-1)[:, None].clamp_min(1e-24)).clamp(0, 1)
        nearest = polygon[:, None]+u[..., None]*edge[:, None]
        distance = (self.points[owners, :, None]-nearest).norm(dim=-1).amin(-1)
        relative = -rel
        direction = self.direction[owners]
        perpendicular = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        along = (relative*direction[:, None, None]).sum(-1)
        across = (relative*perpendicular[:, None, None]).sum(-1)
        distance = torch.minimum(distance, (across.square()+along.clamp_max(0).square()).sqrt().amin(-1))
        end_across, end_along = across.roll(-1, -1), along.roll(-1, -1)
        denominator = end_across-across
        transverse = denominator.abs() > 1e-12
        t = -across/torch.where(transverse, denominator, torch.ones_like(denominator))
        hit = transverse & (t >= 0) & (t <= 1) & (along+t*(end_along-along) >= 0)
        parallel = (across.abs() < 1e-12) & (end_across.abs() < 1e-12) & (torch.maximum(along, end_along) >= 0)
        cross = edge[:, None, :, 0]*rel[..., 1]-edge[:, None, :, 1]*rel[..., 0]
        inside = (cross >= -1e-12).all(-1)
        distance = distance.masked_fill(hit.any(-1) | parallel.any(-1) | inside, 0.)
        return distance.amin(-1)

    @planning_precision
    def score(self, owners, start, routes):
        vertices = torch.cat((start[:, None], routes), 1)
        length = start.new_zeros(len(start)); yaw = length.clone(); risk = length.clone()
        minimum = self.distance(owners, start)
        for k in range(routes.shape[1]):
            delta = vertices[:, k+1]-vertices[:, k]
            delta[:, 2] = wrapped_angle(delta[:, 2])
            xy, angle = delta[:, :2].norm(dim=-1), delta[:, 2].abs()
            travel = xy+self.yaw_radius*angle
            length += xy; yaw += angle
            if not bool((travel > 0).any()):
                continue
            steps = (travel/self.resolution).ceil().long().clamp_min(1)
            indices = torch.arange(int(steps.max())+1, device=start.device)
            t = (indices[None]/steps[:, None]).clamp_max(1)
            poses = vertices[:, k, None]+t[..., None]*delta[:, None]
            owner = owners[:, None].expand(poses.shape[:2]).reshape(-1)
            flat = poses.reshape(-1, 3)
            parts = [self.distance(owner[b:b+8192], flat[b:b+8192]) for b in range(0, len(flat), 8192)]
            distances = torch.cat(parts).reshape(poses.shape[:2])
            minimum = torch.minimum(minimum, distances.amin(-1))
            values = (self.safe_distance-distances).clamp_min(0).square()
            integral = .5*(values[:, :-1]+values[:, 1:])*(indices[:-1][None] < steps[:, None])
            risk += integral.sum(-1)*travel/steps
        return length+self.yaw_weight*yaw+self.weight*risk, dict(
            length_m=length, yaw_travel_rad=yaw, ray_risk_integral=risk,
            min_quadruped_ray_distance_m=minimum)


def _compact(start, routes):
    vertices = torch.cat((start[:, None], routes), 1)
    delta = vertices[:, 1:]-vertices[:, :-1]
    delta[..., 2] = wrapped_angle(delta[..., 2])
    keep = delta.abs().amax(-1) > 1e-8
    size = keep.sum(-1).clamp_min(1)
    order = (~keep).long().argsort(dim=-1, stable=True)
    compact = routes.gather(1, order[..., None].expand(-1, -1, 3))[:, :int(size.max())].clone()
    hold = torch.arange(compact.shape[1], device=start.device)[None] >= size[:, None]
    compact[hold] = routes[:, -1:, :].expand_as(compact)[hold]
    return compact


@planning_precision
def improve_traversal_routes(checker, rows, start, routes, cost):
    """Bounded batched optimization, accepting only certified lower-cost routes.

    First compare the current route with simple motion orderings. Then refine
    internal poses and remove unnecessary bends. Never move the chosen endpoint
    or weaken collision rules. Work is bounded, unlike the offline grid sweep.
    """
    owners = torch.arange(len(rows), device=start.device)
    route = _compact(start, routes)
    # Insert an editable midpoint even when the baseline is one direct edge.
    if route.shape[1] == 1:
        d = route[:, 0]-start; d[:, 2] = wrapped_angle(d[:, 2])
        route = torch.stack((start+.5*d, route[:, 0]), 1)
    # Very long tree-search routes retain their certified baseline. They may
    # still be compared to simple candidates, but avoid a large mutation bank.
    width = max(route.shape[1], 3)
    route = torch.cat((route, route[:, -1:].expand(-1, width-route.shape[1], -1)), 1)
    goal = route[:, -1].clone()
    baseline, _ = cost.score(owners, start, route)
    candidates = [route]
    for variant in range(5):
        q = goal[:, None].expand(-1, width, -1).clone()
        if variant == 1:  # translate first
            q[:, 0, 2] = start[:, 2]
        elif variant == 2:  # turn first
            q[:, 0, :2] = start[:, :2]
        elif variant >= 3:  # fixed-yaw axis orderings
            q[:, 0] = start
            q[:, 0, variant-3] = goal[:, variant-3]
            q[:, 1, 2] = start[:, 2]
        candidates.append(q)

    def select(proposals, current, current_score):
        bank = torch.stack(proposals, 1)
        owner = owners[:, None].expand(bank.shape[:2]).reshape(-1)
        scores, _ = cost.score(owner, start[:, None].expand(-1, len(proposals), -1).reshape(-1, 3),
                               bank.flatten(0, 1))
        scores = scores.reshape(len(rows), -1)
        order = scores.argsort(-1)
        improved = torch.zeros(len(rows), device=start.device, dtype=torch.bool)
        for rank in range(len(proposals)):
            choice = order[:, rank]
            pending = torch.where(~improved & (scores[owners, choice] < current_score-1e-8))[0]
            if not len(pending):
                break
            selected = bank[pending, choice[pending]]
            # Certify exactly the precision installed in BasePoseTrajectory.
            selected = command_tensor(selected).to(start)
            published, _ = cost.score(pending, start[pending], selected)
            ok = (published < current_score[pending]-1e-8)
            eligible = torch.where(ok)[0]
            if len(eligible):
                ok[eligible] &= route_is_clear(checker, rows[pending[eligible]], start[pending[eligible]], selected[eligible])
            accepted = pending[ok]
            current[accepted] = selected[ok]
            current_score[accepted] = published[ok]
            improved[accepted] = True
        return improved

    select(candidates, route, baseline)
    if route.shape[1] <= 8:
        for step in (.06, .03, .015, .0075):
            for _ in range(8):
                proposals = []
                for k in range(route.shape[1]-1):
                    # Do not move duplicate held endpoint padding.
                    editable = (route[:, k]-goal).abs().amax(-1) > 1e-8
                    for axis in range(3):
                        for sign in (-1, 1):
                            q = route.clone()
                            q[:, k, axis] += editable*sign*step*(1.5 if axis == 2 else 1.)
                            proposals.append(q)
                    q = route.clone(); q[:, k:-1] = route[:, k+1:]; proposals.append(q)
                if not select(proposals, route, baseline).any():
                    break
    output = routes.clone()
    output[:] = goal[:, None]
    output[:, :route.shape[1]] = route
    final, detail = cost.score(owners, start, route)
    detail['ray_path_cost'] = final
    return output, detail
