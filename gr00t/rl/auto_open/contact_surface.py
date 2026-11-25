"""Classify release contacts using the actual collision-mesh surface."""

import torch

from gr00t.rl.auto_open.geometry import _quat_rotate_points_torch
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_dot,
)


def separating_rear_contact(
    points_world, body_pose_world, triangles_body, shaft_axis_world, retreat_direction_world
):
    """Allow only axial rear faces that move away from the handle on retreat.

    At a shared mesh edge, every equally near face must allow separation.
    Upper/lower clamping faces and front-facing hooks remain blocking.
    """
    if triangles_body.numel() == 0:
        return torch.zeros(len(points_world), dtype=torch.bool, device=points_world.device)
    conjugate = body_pose_world[:, 3:7].clone()
    conjugate[:, 1:] *= -1
    point = _quat_rotate_points_torch(
        conjugate, (points_world - body_pose_world[:, :3])[:, None, :]
    )
    shaft = _quat_rotate_points_torch(conjugate, shaft_axis_world[:, None, :])
    retreat = _quat_rotate_points_torch(conjugate, retreat_direction_world[:, None, :])
    a, b, c = triangles_body.unbind(dim=1)
    ab, ac = b - a, c - a
    normal = torch.cross(ab, ac, dim=-1)
    normal_sq = fixed_dot(normal, normal).clamp_min(1e-20)
    ap = point - a[None, :, :]
    signed = fixed_dot(ap, normal[None, :, :])
    projected = ap - (signed / normal_sq)[..., None] * normal
    d00, d01, d11 = fixed_dot(ab, ab), fixed_dot(ab, ac), fixed_dot(ac, ac)
    d20, d21 = fixed_dot(projected, ab), fixed_dot(projected, ac)
    denominator = (d00 * d11 - d01 * d01).clamp_min(1e-20)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    distance_sq = torch.where(inside, signed.square() / normal_sq, torch.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        fraction = (fixed_dot(point - start, edge) / fixed_dot(edge, edge).clamp_min(1e-20)).clamp(
            0, 1
        )
        delta = point - (start + fraction[..., None] * edge)
        distance_sq = torch.minimum(distance_sq, fixed_dot(delta, delta))
    distance = torch.sqrt(distance_sq.clamp_min(0))
    nearest = distance.amin(dim=1, keepdim=True)
    near = distance <= nearest + 1e-6
    normal = normal / torch.sqrt(normal_sq)[:, None]
    axial = fixed_dot(normal, shaft)
    transverse_sq = (1 - axial.square()).clamp_min(0)
    rear_face = (axial > 0) & (axial.square() > transverse_sq)
    separates = fixed_dot(normal, retreat) < 0
    allowed = torch.all(~near | (rear_face & separates), dim=1)
    return allowed & torch.isfinite(points_world).all(dim=-1)


def audit_separating_rear_contacts(state, contacts_by_env, rows, body_indices,
                                 triangles, door_normal, *, return_blocking=False):
    """Classify the canonical audit's contact points, independent of sensors.

    The audit covers every physics substep; a last-substep sensor can report
    no contact while that interval still contains one. Use the same original
    surface predicate on every audited representative point. Acceptance still
    owns contact continuity, separation, penetration and allowed-stage rules.
    """
    count = len(state['ee_orn'])
    device = state['ee_orn'].device
    observed = torch.zeros((count, 2), device=device, dtype=torch.bool)
    rejected = torch.zeros((count, 2), device=device, dtype=torch.long)
    enabled = set(rows.detach().cpu().tolist())
    owners, fingers, points = [], [], []
    for owner, contacts in contacts_by_env.items():
        if owner not in enabled:
            continue
        for contact in contacts:
            get = contact.get if isinstance(contact, dict) else lambda key, default=None: getattr(contact, key, default)
            leaves = {str(get(key, '')).rsplit('/', 1)[-1] for key in ('body_a_path', 'body_b_path')}
            if 'door_handle' not in leaves or not any(float(get(key, 0.)) != 0. for key in
                    ('max_contact_force', 'max_normal_impulse', 'max_penetration_depth')):
                continue
            for finger, name in enumerate(('link06', 'gripperMover')):
                if name in leaves:
                    owners.append(owner)
                    fingers.append(finger)
                    points.append(get('contact_point_world', (float('nan'),)*3))
    if not owners:
        return (observed, observed.clone()) if return_blocking else observed
    owners = torch.tensor(owners, device=device, dtype=torch.long)
    fingers = torch.tensor(fingers, device=device, dtype=torch.long)
    points = torch.tensor(points, device=device, dtype=state['ee_orn'].dtype)
    for finger, body in enumerate(body_indices):
        selected = torch.where(fingers == finger)[0]
        if not len(selected):
            continue
        owner = owners[selected]
        shaft = _quat_rotate_points_torch(state['ee_orn'][owner],
            points.new_tensor([1., 0., 0.])[None, None].expand(len(owner), 1, 3))[:, 0]
        rear = separating_rear_contact(points[selected], state['robot_body_state_w'][owner, body, :7],
            triangles[finger], shaft, .1*door_normal[owner])
        observed[owner, finger] = True
        rejected[:, finger].scatter_add_(0, owner, (~rear).long())
    separating = observed & (rejected == 0)
    return (separating, rejected > 0) if return_blocking else separating
