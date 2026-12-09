"""Held payload initial conditions; room/start sampling and admission remain shared."""
import copy
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from gr00t.rl.pick.prepare import NoValidInitialScene


@lru_cache(maxsize=1)
def _open_hand_parts():
    from scipy.spatial import ConvexHull
    from gr00t.rl.pick.collision import moving_jaw_in_wrist
    from gr00t.rl.robot_control.geometry import read_gripper_colliders
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors

    result = []
    for name, geometry in read_gripper_colliders(scopes=(
            'fixed_contact_surfaces', 'moving_contact_surfaces', 'tcp')).items():
        for part in geometry.convex_parts_body:
            points = torch.as_tensor(part, dtype=torch.float64)
            if name != 'tcp':
                if name == 'moving_contact_surfaces':
                    points = moving_jaw_in_wrist(points)
                offsets = _arm_offset_tensors(points.dtype, points.device)
                points = (points - offsets[7] - offsets[8]) @ points.new_tensor(
                    [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
            points = points.numpy()
            result.append(points[ConvexHull(points).vertices])
    return result


@lru_cache(maxsize=512)
def _object_parts(usd_path):
    from scipy.spatial import ConvexHull
    path = Path(usd_path).with_name('collision_parts.npz')
    if path.exists():
        with np.load(path) as data:
            parts = [data[key].copy() for key in sorted(data.files) if key.endswith('_vertices')]
    elif Path(usd_path).is_file():
        # Randomized compound assets have baked collider meshes but no parts
        # archive. Read their actual parts instead of filling cavities with a
        # convex hull of the entire object.
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = Usd.Stage.Open(str(usd_path))
        root = stage.GetDefaultPrim()
        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(root).GetInverse()
        parts = []
        for prim in stage.Traverse():
            if (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
                    and prim.GetAttribute('physics:collisionEnabled').Get() is not False):
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
                parts.append(points @ matrix[:3, :3] + matrix[3, :3])
        if not parts:
            raise ValueError(f'No convex object colliders in {usd_path}')
    else:
        parts = [np.load(path.with_name('collision_support.npy'))]
    return [p[ConvexHull(p).vertices].astype(np.float64) for p in parts]


@lru_cache(maxsize=512)
def _grasp_material_anchor(usd_path):
    """Offer solid material near the volume centre, including hollow shapes."""
    from scipy.spatial import ConvexHull
    from gr00t.rl.pick.reference_placement import _volume_center
    parts = _object_parts(usd_path)
    centers = np.array([_volume_center(p.shape, np.ascontiguousarray(p).tobytes()) for p in parts])
    weights = np.array([ConvexHull(p).volume for p in parts])
    center = np.average(centers, axis=0, weights=weights)
    return centers[np.linalg.norm(centers - center, axis=-1).argmin()]


def open_hand_clearance(asset, poses):
    """Reject insertion into solid jaw geometry using the shared convex certificate.

    Keep authored convex parts separate, including the U-shaped object's cavity.
    This checks insertion only; it does not choose or constrain the final grasp.
    """
    from gr00t.rl.robot_control.convex_margin import convex_margin_certificate
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate

    pos = torch.tensor([p['position'] for p in poses], dtype=torch.float64)
    quat = torch.tensor([p['quaternion_wxyz'] for p in poses], dtype=torch.float64)
    valid = np.ones(len(poses), dtype=bool)
    for part in _object_parts(asset['usd_path']):
        world = (_quat_rotate(quat[:, None].expand(-1, len(part), -1),
                 torch.tensor(part)[None].expand(len(poses), -1, -1)) + pos[:, None]).numpy()
        lower, upper = world.min(1), world.max(1)
        left, right, owners = [], [], []
        for hand in _open_hand_parts():
            hits = valid & (upper + .001 >= hand.min(0)).all(-1) & (
                lower - .001 <= hand.max(0)).all(-1)
            for row in np.flatnonzero(hits):
                left.append(world[row]); right.append(hand); owners.append(row)
        if not left:
            continue
        a = torch.tensor(np.stack(left))
        b = a.new_zeros(len(right), max(map(len, right)), 3)
        for row, hand in enumerate(right):
            b[row, :len(hand)] = torch.tensor(hand)
            b[row, len(hand):] = b[row, 0]

        def support(rows, direction):
            aa, bb = a[rows], b[rows]
            index = torch.arange(len(rows))
            return aa[index, (aa * direction[:, None]).sum(-1).argmax(-1)] - bb[
                index, (bb * direction[:, None]).sum(-1).argmin(-1)]

        clear, _ = convex_margin_certificate(support, a.mean(1) - b.mean(1), .001,
                                             max_iterations=64)
        valid[np.asarray(owners)[~clear.numpy()]] = False
    return valid


@lru_cache(maxsize=512)
def _object_halfspaces(usd_path):
    from scipy.spatial import ConvexHull
    return [ConvexHull(part).equations for part in _object_parts(usd_path)]


def _material_distance(usd_path, points):
    """Signed convex-part bounds; negative points are in actual solid material."""
    # Symmetry probes can contain thousands of vertices. Bound the temporary
    # point-by-plane matrix without changing the halfspace reduction.
    if len(points) > 32:
        return np.concatenate([_material_distance(usd_path, points[i:i+32])
                               for i in range(0, len(points), 32)])
    return np.minimum.reduce([
        (points @ planes[:, :3].T + planes[:, 3]).max(-1)
        for planes in _object_halfspaces(usd_path)])


@lru_cache(maxsize=512)
def _presentation_geometry(usd_path):
    """Intrinsic axes and equivalent entry directions, derived from the collider.

    Test proper signed-axis rotations on actual part surfaces and interiors.
    A bottle's unequal ends remain distinct; symmetric directions share a
    sampling group rather than getting more weight through duplicate frames.
    """
    from itertools import permutations, product
    from scipy.spatial import ConvexHull
    from gr00t.rl.pick.grasp_quality import grasp_support_from_hull
    parts = _object_parts(usd_path)
    cloud = np.concatenate(parts)
    # Use volume moments, not vertex density: a finely tessellated bottle cap
    # must not tilt the apparent long axis or invent different radial grasps.
    tetrahedra = np.concatenate([np.concatenate((
        part[ConvexHull(part).simplices],
        np.broadcast_to(part.mean(0), (len(ConvexHull(part).simplices), 1, 3))), axis=1)
        for part in parts])
    edges = tetrahedra[:, :3] - tetrahedra[:, 3:]
    weights = np.abs(np.linalg.det(edges))
    weights /= weights.sum()
    mean = np.einsum('n,nvi->i', weights, tetrahedra)/4
    sums = tetrahedra.sum(1)
    moment = np.einsum('n,nvi,nvj->ij', weights, tetrahedra, tetrahedra)
    moment += np.einsum('n,ni,nj->ij', weights, sums, sums)
    _, axes = np.linalg.eigh(moment/20 - np.outer(mean, mean))
    center = (cloud.min(0) + cloud.max(0)) / 2
    probes = cloud if len(parts) == 1 else np.concatenate([grasp_support_from_hull(
        torch.tensor(part), torch.tensor(ConvexHull(part).simplices.copy())).numpy()
        for part in parts] + [np.array([p.mean(0) for p in parts])])
    parent = list(range(6))
    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            local = np.eye(3)[:, order] * np.array(signs)
            if np.linalg.det(local) < 0:
                continue
            rotation = axes @ local @ axes.T
            if (np.max(_material_distance(usd_path, (probes-center) @ rotation.T+center)) > .001
                    or np.max(_material_distance(usd_path, (probes-center) @ rotation+center)) > .001):
                continue
            for axis in range(3):
                for sign in (-1, 1):
                    vector = local[:, axis] * sign
                    target = int(np.argmax(np.abs(vector)))
                    first, second = find(2*axis+(sign<0)), find(2*target+(vector[target]<0))
                    parent[max(first, second)] = min(first, second)
    return cloud, axes, tuple(int(find(i)) for i in range(6))


def sample_object_in_hand(seed, attempt=0, asset=None, device='cpu', direction=None):
    """Choose an entry family, a material section, and a continuous presentation.

    The six signed shape axes describe how material enters the mouth. Other
    axes supply opposing sides and transverse sections. Equivalent directions
    share probability; quality ranking only operates within a chosen section.
    Closing, support and acceptance remain the shared physical protocol.
    """
    if asset is None:
        raise ValueError('Held initialization requires the object geometry')
    from scipy.spatial.transform import Rotation
    from gr00t.rl.pick.grasp_quality import convex_grasp_quality, load_grasp_support
    from gr00t.rl.pick.grip_region import contact_vertices
    from gr00t.rl.pick.planning import grasp_aperture_angle
    from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
    from gr00t.rl.pick.pocket import gripper_pocket_geometry

    cloud, axes, groups = _presentation_geometry(asset['usd_path'])
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(attempt), 0x48454C44]))
    reference = _grasp_material_anchor(asset['usd_path'])
    spans = np.ptp(cloud @ axes, axis=0)
    presented, references, descriptions = [], [], []
    for entry_axis in range(3):
        for entry_sign in (1, -1):
            if direction is not None and 2*entry_axis+(entry_sign<0) != int(direction):
                continue
            entry = entry_sign * axes[:, entry_axis]
            for closing_axis in range(3):
                if closing_axis == entry_axis:
                    continue
                for closing_sign in (1, -1):
                    closing = closing_sign * axes[:, closing_axis]
                    across = np.cross(closing, entry)
                    basis = np.stack((entry, across, closing), axis=1)
                    aperture = float(grasp_aperture_angle([
                        spans[closing_axis], spans[closing_axis], np.ptp(cloud @ across)]))
                    nominal = Rotation.from_euler('y', -aperture/2) * Rotation.from_matrix(basis.T)
                    extent = (cloud-reference) @ across
                    lower, upper = float(extent.min()), float(extent.max())
                    # Stratify the actual transverse material extent. This is
                    # where a person's hand may choose another part of the same
                    # object; it is not a fixed centre-of-mass grasp anchor.
                    for section in range(3):
                        coordinate = lower + (section+rng.random())/3 * (upper-lower)
                        # The shared depth search bounds its reference point
                        # to the pads. Reference the entering end so a long
                        # object's centre may remain outside the fingers while
                        # its end is gripped; using the volume centre silently
                        # excluded these otherwise reasonable presentations.
                        anchor = (reference + coordinate * across
                                  + entry * ((cloud-reference) @ entry).min())
                        turn = Rotation.from_rotvec(rng.uniform(-.12, .12, 3))
                        presented.append(turn * nominal)
                        references.append(anchor)
                        descriptions.append(dict(entry_axis=entry_axis, entry_sign=entry_sign,
                            direction_id=2*entry_axis+(entry_sign<0),
                            direction_group=groups[2*entry_axis+(entry_sign<0)],
                            closing_axis=closing_axis, closing_sign=closing_sign,
                            transverse_section=section, transverse_coordinate_m=coordinate))
    quaternions = np.array([r.as_quat()[[3, 0, 1, 2]] for r in presented])
    q = torch.tensor(quaternions, device=device, dtype=torch.float32)
    support = load_grasp_support(asset['usd_path'], device)[None] - q.new_tensor(np.array(references))[:, None]
    hand = q.new_tensor([[[1, 0, 0, 0]]]).expand(len(q), -1, -1)
    minimum_contact_depth = .006
    pocket = gripper_pocket_geometry(str(q.device), q.dtype)
    depth_range = (max(np.ptp(r.apply(cloud), axis=0)[0] for r in presented)
                   + float(pocket['front_x'] - pocket['finger_contact_min_x']))
    # A fixed 17 samples can skip an entire admissible end-grip interval for
    # long objects. Resolve depth by the required contact margin, keeping the
    # full interval and continuous stratified randomness for every direction.
    depth_steps = max(17, int(np.ceil(depth_range/(minimum_contact_depth/2))))
    fractions = q.new_tensor((np.arange(depth_steps)+rng.random(depth_steps))/depth_steps)
    contact = convex_grasp_quality(hand, q, support,
        support_mask=torch.ones(support.shape[:2], device=device, dtype=torch.bool),
        depth_fractions=fractions, return_depth_candidates=True)
    # An empty surface profile has infinite clearance and default zero contact
    # coordinates. It is clear of the hand, but cannot describe a pinch.
    useful = (contact['contact_pair_available'][:, 0]
              & (contact['open_jaw_clearance_m'] >= .0015)[:, 0]
              & (contact['contact_depth_margin_m'] >= minimum_contact_depth)[:, 0]
              & (contact['width_clearance_m'] >= .0015)[:, 0])
    pad_center = contact_vertices(str(q.device), q.dtype)[0].mean(0)
    poses, scores, proposal_ids = [], [], []
    for offer, desc in enumerate(descriptions):
        for depth in torch.where(useful[offer])[0].tolist():
            center = contact['center_local'][offer, 0, depth]
            midpoint = (contact['fixed_contact_local'][offer, 0, depth]
                        + contact['moving_contact_local'][offer, 0, depth])/2
            # The pinch midpoint is a rigid-body reference, not another
            # contact surface. It can lie in a cavity when real opposing walls
            # are gripped. Actual surface samples and full-part jaw clearance
            # determine contact geometry; loaded holding is checked in physics.
            pinch_center = references[offer] + presented[offer].inv().apply((midpoint-center).cpu().numpy())
            position = (center - center.new_tensor(presented[offer].apply(references[offer]))
                        + GRASP_CLEARANCE_M * contact['fixed_contact_normal_local'][offer, 0, depth])
            normalized = (pinch_center @ axes - (cloud @ axes).min(0))/spans.clip(min=1e-9)
            poses.append(dict(position=position.cpu().tolist(), quaternion_wxyz=quaternions[offer].tolist(),
                presentation_adjustment=offer, grasp_anchor_in_object=pinch_center.tolist(),
                contact_anchor_in_ee=midpoint.cpu().tolist(), contact_center_error_m=0.,
                material_coordinates_normalized=normalized.tolist(),
                depth_fraction=float(fractions[depth]), **desc))
            margin = float(contact['antipodal_margin'][offer, 0, depth])
            # Inside the shared friction cone, prefer seating on the pad over
            # gaining surplus margin at a shallow fingertip contact. This ranks
            # depths only; every entry family and material section stays live.
            scores.append((max(-margin, 0.),
                           float((contact['fixed_contact_local'][offer, 0, depth]-pad_center).norm()),
                           -margin))
            proposal_ids.append(offer)
    if not poses:
        raise NoValidInitialScene('no_supported_in_hand_presentation', {'asset': asset['name']})
    clear = open_hand_clearance(asset, poses)
    live = np.flatnonzero(clear).tolist()
    available = sorted({poses[i]['direction_id'] for i in live})
    families = sorted({groups[d] for d in available})
    if direction is not None:
        live = [i for i in live if poses[i]['direction_id'] == int(direction)]
    elif live:
        family = int(rng.choice(families))
        selected_direction = int(rng.choice([d for d in available if groups[d] == family]))
        live = [i for i in live if poses[i]['direction_id'] == selected_direction]
    if not live:
        raise NoValidInitialScene('no_supported_requested_direction',
            {'asset': asset['name'], 'direction': direction, 'admitted_directions': available})
    # Randomly choose a section/frame FIRST. Never compare its quality against
    # another entry family or section and quietly collapse back to the centre.
    proposal = int(rng.choice(sorted({proposal_ids[i] for i in live})))
    selected = min((i for i in live if proposal_ids[i] == proposal), key=lambda i: scores[i])
    return dict(poses[selected], open_hand_clearance_verified=True,
        admitted_directions=available, admitted_direction_groups=families,
        geometry_direction_groups=list(groups), initialization_method='geometry_entry_sections_v4_contact_availability')


def held_assets(seeds, scenes_root, asset_name=None):
    """Use the same admitted library and variant randomization as external picking."""
    from gr00t.rl.pick.asset_library import episode_asset_pool, materialize_variant, target_asset_eligible
    from gr00t.rl.pick.transfer_inputs import target_identity

    root = Path(scenes_root) / 'pick_assets'
    assets, poses = {}, {}
    for seed in seeds:
        pool = episode_asset_pool(seed, root=root, names=[asset_name] if asset_name else None)
        eligible = [asset for asset in pool if target_asset_eligible(asset)]
        if not eligible:
            raise NoValidInitialScene('no_admitted_held_asset', {'asset': asset_name})
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5049434B]))
        asset = materialize_variant(eligible[int(rng.integers(len(eligible)))], seed, root=root)
        assets[seed] = asset
        poses[seed] = dict(target=target_identity(asset), object_in_ee=sample_object_in_hand(seed, asset=asset),
                           gripper_joint=-float(np.pi / 3), initialization='random_in_hand_v1')
    return assets, poses


class InHandSupport:
    """Offer in a yielding hand; transfer weight and restraint to the fingers."""
    def __init__(self, episodes, device, dt=.02, *, max_linear_speed=.005, max_angular_speed=2.,
                 closing_speed_scale=.25, hold_radius=.015):
        self.dt = float(dt)
        self.max_linear_speed = float(max_linear_speed)
        self.max_angular_speed = float(max_angular_speed)
        if not (0 < self.max_linear_speed < float('inf') and
                0 < self.max_angular_speed < float('inf')):
            raise ValueError('In-hand speed limits must be finite and positive')
        self._solver_limits = {}
        self._solver_limit_targets = {}
        self.closing_speed_scale = float(closing_speed_scale)
        if not (0 < self.closing_speed_scale <= 1):
            raise ValueError('In-hand closing speed scale must be in (0, 1]')
        self.hold_radius = float(hold_radius)
        if not (0 < self.hold_radius < float('inf')):
            raise ValueError('In-hand free-motion radius must be finite and positive')
        self.positions = torch.tensor([e['held_pose']['object_in_ee']['position'] for e in episodes], device=device)
        self.orientations = torch.tensor([e['held_pose']['object_in_ee']['quaternion_wxyz'] for e in episodes], device=device)
        self.rows = torch.arange(len(episodes), device=device)
        self.released = torch.zeros(len(episodes), device=device, dtype=torch.bool)
        self.age = torch.zeros(len(episodes), device=device, dtype=torch.long)
        self.contact_steps = torch.zeros_like(self.age)
        self.unloaded_steps = torch.zeros_like(self.age)
        self.inserted = torch.zeros_like(self.released)
        self.support_fraction = torch.ones(len(episodes), device=device)
        poses = [e['held_pose']['object_in_ee'] for e in episodes]
        self.anchors = self.positions.new_tensor([p.get('grasp_anchor_in_object', [0, 0, 0]) for p in poses])
        self.contact_positions = self.positions.new_tensor([p.get('contact_anchor_in_ee', p['position']) for p in poses])
        self.touched = torch.zeros_like(self.released)
        self.handoff_restarts = torch.zeros_like(self.age)
        self.applied_force_w = torch.zeros_like(self.positions)
        self.gravity_force_w = torch.zeros_like(self.positions)
        self.containment_force_w = torch.zeros_like(self.positions)
        self.hand_anchor_w = torch.zeros_like(self.positions)
        self.hand_velocity_w = torch.zeros_like(self.positions)
        self.mass = self.positions.new_zeros(len(episodes))
        self.com_in_object = torch.zeros_like(self.positions)
        self.applied_torque_w = torch.zeros_like(self.positions)
        from gr00t.rl.robot_control.acceptance import BILATERAL_CONTACT_FORCE_N
        self.grip_force_threshold = self.positions.new_full((len(episodes),), BILATERAL_CONTACT_FORCE_N)

    def clear(self, rows, episodes):
        if not len(rows):
            return
        self.released[rows] = False
        self.inserted[rows] = False
        self.support_fraction[rows] = 1
        self.touched[rows] = False
        self.handoff_restarts[rows] = 0
        self.applied_force_w[rows] = 0
        self.gravity_force_w[rows] = 0
        self.containment_force_w[rows] = 0
        self.applied_torque_w[rows] = 0
        self.age[rows] = self.contact_steps[rows] = 0
        self.unloaded_steps[rows] = 0
        from gr00t.rl.robot_control.acceptance import BILATERAL_CONTACT_FORCE_N
        self.grip_force_threshold[rows] = BILATERAL_CONTACT_FORCE_N
        self.positions[rows] = self.positions.new_tensor([episodes[i]['held_pose']['object_in_ee']['position'] for i in rows.tolist()])
        self.orientations[rows] = self.orientations.new_tensor([episodes[i]['held_pose']['object_in_ee']['quaternion_wxyz'] for i in rows.tolist()])
        poses = [episodes[i]['held_pose']['object_in_ee'] for i in rows.tolist()]
        self.anchors[rows] = self.anchors.new_tensor([p.get('grasp_anchor_in_object', [0, 0, 0]) for p in poses])
        self.contact_positions[rows] = self.contact_positions.new_tensor([p.get('contact_anchor_in_ee', p['position']) for p in poses])

    def place(self, actor, state, active):
        from gr00t.rl.robot_control.motion_math import _quat_multiply, _quat_conjugate
        from gr00t.rl.robot_control.planning_geometry import _quat_rotate
        new = active & ~self.inserted
        rows = self.rows[new]
        object_state = state['object_state'].clone()
        if len(rows):
            pose = object_state[rows].clone()
            pose[:, :3] = state['ee_pos'][rows] + _quat_rotate(state['ee_orn'][rows], self.positions[rows])
            pose[:, 3:7] = _quat_multiply(state['ee_orn'][rows], self.orientations[rows])
            pose[:, 7:] = 0
            actor.write_root_state_to_sim(pose, env_ids=rows)
            object_state[rows] = pose
            self.inserted[rows] = True
        forces = object_state.new_zeros(len(self.rows), 1, 3)
        mass = actor.root_physx_view.get_masses().to(forces.device).reshape(len(self.rows), -1).sum(-1)
        self.mass = mass
        self.com_in_object = actor.root_physx_view.get_coms().to(forces.device)[:, :3]
        # Hold where the object was actually offered, including its sampled
        # clearance. The ideal future pinch midpoint is not the person's hand.
        hand_local = self.positions + _quat_rotate(self.orientations, self.anchors)
        hand_anchor = state['ee_pos'] + _quat_rotate(state['ee_orn'], hand_local)
        self.hand_velocity_w = torch.where(new[:, None], 0.,
            (hand_anchor - self.hand_anchor_w) / self.dt)
        self.hand_anchor_w = hand_anchor
        # Support weight and allow local adjustment. A yielding hand also
        # prevents the offered material point from drifting out of reach.
        remaining = ((18 - self.contact_steps).to(forces.dtype) / 15).clamp(0, 1)
        self.support_fraction = remaining * (active & ~self.released)
        forces[:, 0, 2] = 9.81 * mass * self.support_fraction
        self.gravity_force_w = forces[:, 0].clone()
        self.applied_torque_w.zero_()
        # The SDK composer's global transform is cached: use the actual current
        # orientation so gravity compensation stays vertical as the object turns.
        self.apply(actor, object_state=object_state)

    def apply(self, actor, orientation=None, object_state=None):
        """Recompute the yielding hand and refresh its force each physics step."""
        from gr00t.rl.robot_control.motion_math import _quat_conjugate
        from gr00t.rl.robot_control.planning_geometry import _quat_rotate
        if object_state is None:
            object_state = actor.data.root_state_w
        if orientation is None:
            orientation = object_state[:, 3:7]
        offset = _quat_rotate(orientation, self.anchors)
        error = object_state[:, :3] + offset - self.hand_anchor_w
        distance = error.norm(dim=-1)
        normal = error / distance.clamp_min(1e-9)[:, None]
        outside = (distance - self.hold_radius).clamp_min(0)
        lever = _quat_rotate(orientation, self.anchors - self.com_in_object)
        velocity = object_state[:, 7:10] + torch.cross(object_state[:, 10:13], lever, dim=-1)
        radial_speed = ((velocity - self.hand_velocity_w) * normal).sum(-1)
        # No force inside the free region. Outside it, smoothly introduce
        # radial spring/damping, capped at one object's weight. Its moment is
        # from holding this point, never from a remembered object orientation.
        stiffness = 9.81 / self.hold_radius
        activation = (outside / self.hold_radius).clamp(0, 1)
        acceleration = (stiffness * outside + 2 * math.sqrt(stiffness) * activation * radial_speed).clamp(-9.81, 9.81)
        acceleration = torch.where(outside > 0, acceleration, 0.)
        self.containment_force_w = -normal * (self.mass * self.support_fraction * acceleration)[:, None]
        self.applied_force_w = self.gravity_force_w + self.containment_force_w
        self.applied_torque_w = torch.cross(lever, self.containment_force_w, dim=-1)
        local = _quat_rotate(_quat_conjugate(orientation)[:, None], self.applied_force_w[:, None])
        torque = _quat_rotate(_quat_conjugate(orientation)[:, None], self.applied_torque_w[:, None])
        actor.set_external_force_and_torque(local, torque, is_global=False)

    def limit_motion(self, actor):
        """Use native body limits as well as clipping existing excessive speed.

        Do not limit the solver's escape from existing penetration. Native
        limits do not guarantee a hard bound on post-contact pose corrections.
        """
        # No velocity edits or native caps during the fully unassisted test.
        active = self.inserted & ~self.released & (self.support_fraction > 0)
        wanted = set(self.rows[active].tolist())
        for row in self._solver_limits.keys() - wanted:
            self._restore_solver_limit(row)
        if not wanted:
            return
        missing = wanted - self._solver_limits.keys()
        attributes = self._motion_limit_attributes(actor) if missing else None
        radii = (self.anchors - self.com_in_object).norm(dim=-1).tolist()
        hand_speeds = self.hand_velocity_w.norm(dim=-1).tolist()
        for row in wanted:
            if row in missing:
                self._solver_limits[row] = tuple((attr, attr.Get()) for attr in attributes[row])
            # PhysX's linear cap is at COM. Give it the envelope required for
            # free rotation about the held point; our exact cap is at that point.
            target = (self.max_linear_speed + self.max_angular_speed * radii[row] + hand_speeds[row],
                      math.degrees(self.max_angular_speed))
            if self._solver_limit_targets.get(row) != target:
                for (attr, _), value in zip(self._solver_limits[row], target):
                    attr.Set(value)
                self._solver_limit_targets[row] = target
        velocity = actor.data.root_vel_w
        from gr00t.rl.robot_control.planning_geometry import _quat_rotate
        lever = _quat_rotate(actor.data.root_quat_w, self.anchors - self.com_in_object)
        point_velocity = velocity[:, :3] + torch.cross(velocity[:, 3:], lever, dim=-1) - self.hand_velocity_w
        linear = point_velocity.norm(dim=-1)
        angular = velocity[:, 3:].norm(dim=-1)
        rows = self.rows[active & ((linear > self.max_linear_speed) |
                                   (angular > self.max_angular_speed))]
        if not len(rows):
            return
        limited = velocity[rows].clone()
        limited[:, 3:] *= (self.max_angular_speed / angular[rows].clamp_min(1e-12)).clamp_max(1)[:, None]
        point = point_velocity[rows] * (self.max_linear_speed / linear[rows].clamp_min(1e-12)).clamp_max(1)[:, None]
        limited[:, :3] = (self.hand_velocity_w[rows] + point
                          - torch.cross(limited[:, 3:], lever[rows], dim=-1))
        actor.write_root_velocity_to_sim(limited, env_ids=rows)

    @staticmethod
    def _motion_limit_attributes(actor):
        from pxr import PhysxSchema
        # DirectRLEnv may simulate an in-memory stage while the UI context
        # points elsewhere. Resolve paths in the stage that owns this actor.
        stage = actor.stage
        result = []
        for path in actor.root_physx_view.prim_paths:
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path))
            result.append((api.GetMaxLinearVelocityAttr(), api.GetMaxAngularVelocityAttr()))
        return result

    def _restore_solver_limit(self, row):
        for attr, value in self._solver_limits.pop(row):
            attr.Set(value)
        self._solver_limit_targets.pop(row, None)

    def restore_motion_limits(self):
        """Leave the object's normal physics properties intact after handoff."""
        for row in list(self._solver_limits):
            self._restore_solver_limit(row)

    def observe(self, state, active):
        self.age[active & ~self.released] += 1
        bilateral = (state['object_finger_forces'].norm(dim=-1) >= 1.).all(-1)
        self.touched |= active & (state['object_finger_forces'].norm(dim=-1) > 0).any(-1)
        settled = state.get('object_stable', bilateral)
        interrupted = active & ~self.released & (self.contact_steps > 3) & ~bilateral
        self.handoff_restarts += interrupted.long()
        # Touch is not a secure pinch. If the fingers lose their hold while
        # accepting the weight, ask the EXISTING contact-aware actuator to
        # close a little further instead of endlessly trying the same weak grip.
        from gr00t.rl.robot_control.acceptance import BILATERAL_CONTACT_FORCE_N
        self.grip_force_threshold = (self.grip_force_threshold
            + interrupted * BILATERAL_CONTACT_FORCE_N).clamp_max(8.)
        # Pause weight transfer while the grasp adjusts. Restoring all support
        # on every small movement repeatedly unloads the fingers and shakes the
        # object. Actual contact loss still restores the supporting hand.
        self.contact_steps = torch.where(active & bilateral,
            self.contact_steps + settled.long(), 0)
        # Timeout belongs to the shared admission/retry schedule; never let go
        # of an ungripped object merely because a timer expired.
        # Try the grasp under its full weight before the hand commits to leaving.
        # Otherwise the final partly-supported frame can falsely trigger release
        # just as the object starts to slip under the newly transferred load.
        unloaded = active & bilateral & settled & (self.support_fraction == 0)
        self.unloaded_steps = torch.where(unloaded, self.unloaded_steps + 1, 0)
        self.released |= active & (self.unloaded_steps >= 15)

    def gripper_options(self):
        """One actuator configuration for production admission and its probe."""
        return dict(contact_force_threshold=self.grip_force_threshold[:, None],
            closing_speed_scale=torch.where(self.released, 1., self.closing_speed_scale)[:, None])

    def step(self, env, advance):
        """Apply handoff feedback through the shared actuator's existing hook."""
        previous = env.gripper_control_options
        previous_support = getattr(env, '_pick_initial_hand_support', None)
        env._pick_initial_hand_support = self
        env.gripper_control_options = {**previous, **self.gripper_options()}
        try:
            return advance()
        finally:
            self.restore_motion_limits()
            env.gripper_control_options = previous
            env._pick_initial_hand_support = previous_support


def initialize_held_episode(episode, template):
    """Change only the payload initial condition, retaining sampled room/start/station."""
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    from gr00t.rl.pick.task_config import FRONT_PRESET
    from gr00t.rl.pick.distractors import target_semantics
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate

    pose = copy.deepcopy(template)
    joints = torch.tensor([FRONT_PRESET], dtype=torch.float64)
    position, rotation, _ = b2z1_gripper_pose_and_jacobian(
        joints.new_zeros(1, 3), joints.new_tensor([[0, 0, 0, 1]]), joints)
    orientation = _matrix_to_quaternion_wxyz(rotation)
    relative = pose['object_in_ee']
    local = position + _quat_rotate(orientation, joints.new_tensor([relative['position']]))
    quat = _quat_multiply(orientation, joints.new_tensor([relative['quaternion_wxyz']]))
    pose['arm_joints'] = list(FRONT_PRESET)
    pose['object_in_base'] = dict(position=local[0].tolist(), quaternion_wxyz=quat[0].tolist())
    yaw = episode['base_yaw']
    x, y, z = local[0].tolist()
    bx, by = episode['base_xy']
    episode.update(held_pose=pose, initial_arm_joints=list(FRONT_PRESET),
        object_position=[bx + np.cos(yaw)*x - np.sin(yaw)*y, by + np.sin(yaw)*x + np.cos(yaw)*y, .55 + z],
        support_type='gripper', support_kind='gripper')
    episode.pop('support_semantic', None)
    episode['target_semantics'] = target_semantics(episode)
