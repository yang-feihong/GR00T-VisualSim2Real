"""Build clean wide supports and fixed native variants; GPU-batched workspace selection."""
import json
import math
import hashlib
from pathlib import Path
import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from gr00t.rl.pick import asset_library as lib
from gr00t.rl.pick.grasp_rules import asset_rule_support, placement_profile

def prepare_job(job_path):
    job = json.loads(Path(job_path).read_text())
    root = Path(job['container_output'])
    out = root / 'inputs'
    out.mkdir(parents=True, exist_ok=True)
    scenes = root.parent / 'scenes'
    scenes.mkdir(exist_ok=True)
    catalog = job['assets']
    census = job['poses']
    variants = []
    for c in job['cases']:
        a = catalog[c['asset']]
        params = {'schema': 'controlled_native_stable_pose_v1', 'scale_xyz': [1.0, 1.0, 1.0], 'canonical_rotation': census[c['asset']]['rotations'][c['stable_pose']], 'texture_rgb_multiplier': [1.0, 1.0, 1.0], 'roughness': 0.6, 'asset_admission_policy': 'two_dimensions_in_grasp_width_range'}
        if census[c['asset']].get('settled_catalog_id'):
            from gr00t.rl.pick.settled_poses.catalog import classes_for_asset, ANGLE_DEG, PROTOCOL
            entry=classes_for_asset(a)
            if entry['catalog_id']!=census[c['asset']]['settled_catalog_id']:
                raise ValueError('Asset resting-pose review changed after experiment planning')
            selected=entry['classes'][c['stable_pose']]
            params['settled_pose']={'policy':PROTOCOL,'class_id':selected['class_id'],
                                    'class_count':len(entry['classes']),'up_native':selected['up_native'],
                                    'angle_tolerance_deg':ANGLE_DEG,'catalog_id':entry['catalog_id']}
        variants.append(lib.materialize_variant(a, c['seed'], root=root.parent / 'assets', parameters=params))
    points, mask = asset_rule_support(variants, 'cuda:0')
    n = len(variants)
    q = points.new_zeros(n, 4)
    yaw = points.new_tensor([c['yaw_deg'] for c in job['cases']]) * math.pi / 180
    q[:, 0] = (yaw / 2).cos()
    q[:, 3] = (yaw / 2).sin()
    height = points[:, :, 2].masked_fill(~mask, -torch.inf).amax(-1) - points[:, :, 2].masked_fill(~mask, torch.inf).amin(-1)
    position = points.new_zeros(n, 3)
    position[:, 2] = height / 2 + points.new_tensor([c['height'] for c in job['cases']])
    profile = placement_profile(points, mask, position, q, points.new_zeros(n))
    top = profile['object_top_above_ground_m'] <= 0.72
    axis = profile['top_long_axis_world_xy']
    phi = torch.atan2(axis[:, 1], axis[:, 0])
    phi = torch.where(profile['direction_sensitive'], phi, 0.0)
    phi = torch.where(phi < -math.pi / 4, phi + math.pi, phi)
    phi = torch.where(phi >= 3 * math.pi / 4, phi - math.pi, phi)
    phi = torch.where(top, 0.0, phi)
    xy = torch.stack((0.28 + torch.where(top, 0.37, 0.62) * phi.cos(), torch.where(top, 0.37, 0.62) * phi.sin()), -1)
    initial = points.new_tensor([-1.57, 1.57, -1.3, 1.1, 0, 0]).expand(n, -1).clone()
    initial[:, 0] += phi
    host = {k: v.detach().cpu().tolist() for k, v in dict(top=top, phi=phi, xy=xy, initial=initial, height=height, direction_sensitive=profile['direction_sensitive']).items()}

    def box(stage, path, lo, hi, angle=0.0, center=(0.0, 0.0)):
        mesh = UsdGeom.Mesh.Define(stage, path)
        p = np.array([[x, y, z] for z in [lo[2], hi[2]] for y in [lo[1], hi[1]] for x in [lo[0], hi[0]]])
        p[:, :2] = p[:, :2] @ np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]) + center
        faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        mesh.CreatePointsAttr(p.tolist())
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(sum(faces, []))
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.55, 0.55)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    def scene(h, xy, angle):
        import fcntl
        identity = hashlib.sha256(json.dumps([h, xy, angle, 'fixture-v2']).encode()).hexdigest()[:20]
        path = scenes / f'fixture_{identity}.usda'
        with path.with_suffix('.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                stage = Usd.Stage.CreateNew(str(path))
                UsdGeom.SetStageMetersPerUnit(stage, 1)
                UsdGeom.SetStageUpAxis(stage, 'Z')
                stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Root').GetPrim())
                box(stage, '/Root/floor_0/mesh', [-3, -3, -0.1], [3, 3, 0])
                box(stage, '/Root/table_0/mesh', [-0.12, -0.6, h - 0.02], [0.9, 0.6, h], angle, xy)
                stage.GetRootLayer().Save()
        return str(path)
    manifest = {}
    audit = []
    for i, (c, a) in enumerate(zip(job['cases'], variants)):
        h = c['height']
        xy = host['xy'][i]
        angle = host['phi'][i]
        pos = [*xy, h + host['height'][i] / 2 + 0.003]
        arm = host['initial'][i]
        mode = 'top' if host['top'][i] else 'side'
        control = {**c, 'fixture_mode': mode, 'fixture_azimuth_rad': angle, 'fixture_object_xy_m': xy, 'fixture_version': 2, 'native_scale': True, 'no_distractors': True, 'no_room_obstacles': True, 'research_endpoint': 'neutral_middle_with_wrist_roll_and_hold', 'pilot': not job.get('formal_plan_subset', False)}
        e = {'seed': c['seed'], 'scene_id': 'controlled_clean_support', 'scene_usd_path': scene(h, xy, angle), 'geometry_cache_root': str(root.parent / 'geometry_cache'), 'asset': a, 'object_position': pos, 'object_yaw': math.radians(c['yaw_deg']), 'support_z': h, 'support_kind': 'table', 'support_type': 'table', 'base_xy': [0.0, 0.0], 'base_yaw': 0.0, 'station_xy': [0.0, 0.0], 'station_yaw': 0.0, 'arm_preset': arm, 'initial_arm_joints': arm, 'arm_joint_noise_rad': 0.0, 'distractors': [], 'pick_operation': 'pick_place', 'task_type': 'pick_external', 'external_support': {'object_position': pos, 'object_yaw': math.radians(c['yaw_deg']), 'support_z': h, 'support_kind': 'table', 'support_type': 'table'}, 'controlled_stability': control}
        from gr00t.rl.pick.transfer_preparation import external_support_descriptor
        e['external_support'] = external_support_descriptor(e)
        path = out / f"seed_{c['seed']}.json"
        path.write_text(json.dumps(e))
        manifest[str(c['seed'])] = str(path)
        audit.append({**control, 'native_mass_kg': catalog[c['asset']]['mass_kg'], 'variant_mass_kg': a['mass_kg'], 'canonical_rotation': a['randomization']['canonical_rotation'], 'initial_arm_joints': arm, 'object_position': pos})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out / 'audit.json').write_text(json.dumps(audit, indent=2))
    print('CONTROLLED_FIXTURE_V2_PREPARED', n, 'top', sum(host['top']), 'side', n - sum(host['top']), flush=True)
if __name__ == '__main__':
    import sys
    prepare_job(sys.argv[1])
