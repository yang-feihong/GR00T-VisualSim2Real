"""Physical retention: loaded jaw contact and no loaded contact with the original support."""

import torch

HOLD_FRAMES = 50  # One second at the shared 50 Hz control rate.


def contact_pair_penetration(separations, counts, starts):
    """Deepest overlap per pair, including zero-impulse points; ignore unused buffer."""
    lengths = counts.long().flatten()
    owners = torch.repeat_interleave(torch.arange(lengths.numel(), device=counts.device), lengths)
    offsets = torch.arange(owners.numel(), device=counts.device) - torch.repeat_interleave(
        lengths.cumsum(0) - lengths, lengths)
    indices = starts.long().flatten()[owners] + offsets
    depth = (-separations.flatten()[indices]).clamp_min(0)
    result = separations.new_zeros(lengths.numel())
    result.scatter_reduce_(0, owners, depth, reduce='amax', include_self=True)
    return result.reshape(counts.shape)


def loaded_contact_pairs(normal_forces, counts, starts):
    """Count loaded points per filter without cancelling opposing normals.

    Speculative points with zero normal impulse do not count as physical
    contact. Every nonzero impulse counts, without a force threshold or memory.
    """
    loaded = (normal_forces.reshape(-1).abs() > 0).to(torch.int64)
    prefix = torch.cat((loaded.new_zeros(1), loaded.cumsum(0)))
    starts, counts = starts.long(), counts.long()
    return prefix[starts + counts] - prefix[starts]


def retention_conditions(state):
    grip = state['object_gripper_contact']
    clear = ~state['object_support_contact']
    return {
        'object_gripper_contact': (grip, grip.float(), '==', 1),
        'object_support_contact_absent': (clear, (~clear).float(), '==', 0),
    }


def support_contact_filters(stage, episodes, device):
    """Resolve original support once; runtime queries only jaws and that support.

    Basket colliders belong to base_link. External supports are identified by
    the same downward support ray used for scene admission, at the descriptor
    position. Include all colliders of that furniture instance and overlapping
    floor actors, since imported floors can coincide with /World/ground.
    """
    from collections import defaultdict
    from pathlib import Path
    from pxr import Sdf, Usd, UsdPhysics
    from gr00t.rl.scene.scene_geometry import (
        read_scene_triangles, static_scene_geometry, support_instance_path,
    )
    from gr00t.rl.scene.support_surfaces import support_geometry, support_rays

    filters, groups = {}, defaultdict(list)
    for row, episode in enumerate(episodes):
        root = f'/World/envs/env_{row}'
        filters[row] = [root+'/Robot/link06', root+'/Robot/gripperMover']
        if episode.get('task_type') == 'pick_basket':
            filters[row].append(root+'/Robot/base_link')
        else:
            groups[episode['scene_usd_path']].append(row)
    for source, rows in groups.items():
        points, faces, _, ids, paths = read_scene_triangles(
            Path(source), Path(episodes[rows[0]]['geometry_cache_root']),
            return_prim_paths=True,
            scene_provider=episodes[rows[0]].get('scene_provider', 'vlnverse'))
        geometry = support_geometry(static_scene_geometry(points, faces, device=device, support_ids=ids))
        supports_by_row = {row: (episodes[row]['external_support']
                           if episodes[row].get('task_type') == 'place_external' else episodes[row]) for row in rows}
        positions = torch.tensor([supports_by_row[row]['object_position'] for row in rows],
                                 device=device, dtype=torch.float64)
        ends = positions.clone()
        ends[:, 2] = -0.2
        support_rays(geometry, positions, ends)
        hits = geometry.last_hit_support_ids.tolist()
        source_stage = Usd.Stage.Open(str(source))
        source_root = source_stage.GetDefaultPrim().GetPath()
        for row, hit in zip(rows, hits):
            root = f'/World/envs/env_{row}/VlnverseScene'
            supports = set()
            if hit >= 0:
                relative = str(Sdf.Path(str(paths[hit])).MakeRelativePath(source_root))
                prim = stage.GetPrimAtPath(root+'/'+relative)
                if not prim:
                    raise RuntimeError('Original support is absent from loaded scene: '+root+'/'+relative)
                instance = stage.GetPrimAtPath(support_instance_path(prim))
                for shape in Usd.PrimRange(instance, Usd.TraverseInstanceProxies()):
                    if not shape.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    if shape.GetAttribute('physics:collisionEnabled').Get() is False:
                        continue
                    actor = shape
                    while actor and actor.IsValid():
                        if (actor.HasAPI(UsdPhysics.RigidBodyAPI) and
                                UsdPhysics.RigidBodyAPI(actor).GetRigidBodyEnabledAttr().Get() is not False):
                            break
                        actor = actor.GetParent()
                    supports.add(str(actor.GetPath() if actor and actor.IsValid() else shape.GetPath()))
            if supports_by_row[row]['support_type'] == 'floor':
                ground = stage.GetPrimAtPath('/World/ground')
                if ground:
                    supports.update(str(p.GetPath()) for p in Usd.PrimRange(ground)
                                    if p.HasAPI(UsdPhysics.CollisionAPI))
            if not supports:
                raise RuntimeError(f'No original support contact filter for row {row}')
            filters[row].extend(sorted(supports))
    return filters


def make_target_contact_sensor(stage, episodes=None, *, filters=None, device="cuda:0"):
    """Create all pair views during sensor initialization, before simulation ticks."""
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from gr00t.rl.data_collection.contact_audit import _create_contact_views
    import re
    if filters is None:
        filters = support_contact_filters(stage, episodes, device)

    class TargetContactSensor(ContactSensor):
        def _initialize_impl(self):
            super()._initialize_impl()
            patterns = list(self.body_physx_view.prim_paths)
            by_sensor = [filters[int(re.search(r'/env_(\d+)/', p).group(1))] for p in patterns]
            self.retention_views = _create_contact_views(self._physics_sim_view, patterns, by_sensor, 256)
            self.retention_rows, self.retention_jaws = [], []
            for view, paths, groups in self.retention_views:
                self.retention_rows.append(torch.tensor(
                    [int(re.search(r'/env_(\d+)/', p).group(1)) for p in paths],
                    device=self.device,dtype=torch.long))
                masks = [[p.endswith(('/Robot/link06','/Robot/gripperMover')) for p in group] for group in groups]
                if any(sum(mask) != 2 for mask in masks):
                    raise RuntimeError('Target contact filters must include both jaws')
                self.retention_jaws.append(torch.tensor(masks,device=self.device,dtype=torch.bool))
            if sum(view.sensor_count for view,_,_ in self.retention_views) != len(patterns):
                raise RuntimeError('Target contact view omitted sensor bodies')

    return TargetContactSensor(ContactSensorCfg(
        prim_path='/World/envs/env_.*/PickObject',
        update_period=0.,history_length=0,
        filter_prim_paths_expr=['/World/envs/env_.*/Robot/link06','/World/envs/env_.*/Robot/gripperMover'],
        track_contact_points=True,max_contact_data_count_per_prim=256))


class TargetContactMonitor:
    """GPU-only per-point contact reduction, independently for every environment."""

    def __init__(self, sensor, physics_dt):
        self.sensor = sensor
        self.physics_dt = float(physics_dt)

    def read(self):
        data = self.sensor.data
        grip=torch.zeros(data.net_forces_w.shape[0],device=data.net_forces_w.device,dtype=torch.bool)
        support=torch.zeros_like(grip)
        penetration = data.net_forces_w.new_zeros(len(grip))
        for (view, _, _), rows, jaws in zip(self.sensor.retention_views,
                self.sensor.retention_rows,self.sensor.retention_jaws):
            forces, _, _, separations, counts, starts = view.get_contact_data(dt=self.physics_dt)
            loaded = loaded_contact_pairs(forces, counts, starts) > 0
            grip[rows]=(loaded & jaws).any(-1)
            support[rows]=(loaded & ~jaws).any(-1)
            depths = contact_pair_penetration(separations, counts, starts)
            penetration[rows] = depths.masked_fill(~jaws, 0).amax(-1)
        return {'object_gripper_contact':grip,'object_support_contact':support,
                'object_gripper_penetration_m':penetration}
