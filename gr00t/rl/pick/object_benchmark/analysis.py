"""Independent CPU audit/scoring of actual records produced by the current controller."""

from gr00t.rl.pick.dataset import scene_descriptor_path
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
from gr00t.rl.utils.b2z1_asset import ROBOT_URDF
from gr00t.rl.pick.object_benchmark.protocol import HOLD_SECONDS, frames_for_seconds

def has_control_frames(run):
    """Empty shared episodes represent rejected setups, not recorded control states."""
    from gr00t.rl.pick.dataset import episode_dataset_root
    run = Path(run)
    manifest = episode_dataset_root(run) / 'episodes/episode_000000/manifest.json'
    if manifest.exists():
        frames = json.loads(manifest.read_text())['frames']
        if not isinstance(frames, int) or frames < 0:
            raise ValueError(f'Invalid recorded frame count: {manifest}')
        return frames > 0
    return (run / 'control_record.pt').exists()


def extract_job(job_path, outfile=None):
    job = json.loads(Path(job_path).read_text())
    root = Path(job['container_output'])
    outpath = Path(outfile) if outfile is not None else root / 'controlled_analysis.json'
    limits = read_arm_joint_limits(ROBOT_URDF, margin_rad=0).copy()
    rows = []

    def invrotate(q, v):
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        xyz = -q[..., 1:]
        t = 2 * np.cross(xyz, v)
        return v + q[..., :1] * t + np.cross(xyz, t)

    def has_edge(trans, a, b):
        return any((t['from'] == a and t['to'] == b for t in trans))

    def finite(x):
        return float(x) if np.isfinite(x) else None
    for case in job['cases']:
        p = root / 'logs/rank0-control' / f"seed_{case['seed']}"
        sf = p / 'summary.json'
        assert sf.exists(), str(sf)
        s = json.loads(sf.read_text())
        assert s['seed'] == case['seed']
        assert not s.get('full_workflow_success')
        e = json.loads(scene_descriptor_path(p).read_text())
        assert e['asset'].get('source_instance_id', e['asset']['name']) == case['asset']
        assert not e.get('distractors')
        assert e['asset']['randomization']['scale_xyz'] == [1.0, 1.0, 1.0]
        assert e['asset']['mass_kg'] > 0
        trans = s.get('transitions', [])
        planning = s.get('planning', {})
        r = {**case, 'job': job['id'], 'summary_path': str(sf), 'summary_sha256': hashlib.sha256(sf.read_bytes()).hexdigest(), 'initial_accepted': bool(s.get('initial_accepted')), 'success': bool(s.get('success')), 'failed_stage': s.get('failed_stage'), 'failure': s.get('failure'), 'grasp_pass': has_edge(trans, 'GRASP_OBJECT', 'LIFT_OBJECT'), 'lift_pass': has_edge(trans, 'LIFT_OBJECT', 'TRANSFER_PRESET'), 'hold_pass': has_edge(trans, 'LIFT_OBJECT', 'TRANSFER_PRESET'), 'carry_pass': bool(s.get('success')), 'transitions': trans, 'fixture': e.get('controlled_stability', {}), 'object_position': e['object_position'], 'initial_arm_joints': e['initial_arm_joints'], 'actual_mode': planning.get('grasp', {}).get('mode'), 'workflow_retries': s.get('workflow_retries', 0), 'source_mass_kg': e['asset']['mass_kg']}
        assert r['workflow_retries'] == 0, (case['seed'], 'Drop retry invalidates initial-condition control')
        path_checks = {k: v for k, v in planning.items() if k in ['trajectory_reachability.pregrasp', 'trajectory_reachability.axial_extension']}
        margins = [v.get('minimum_joint_margin_rad', -1) for v in path_checks.values()]
        r['minimum_planned_precapture_margin_rad'] = min(margins) if margins else None
        r['precapture_path_checks'] = path_checks
        for phase in ['MOVE_TO_GRASP', 'AXIAL_INSERT', 'GRASP_OBJECT', 'LIFT_OBJECT', 'TRANSFER_PRESET']:
            r[phase] = {'frames': 0, 'executed': False}
        rec = p / 'control_record.pt'
        from gr00t.rl.pick.dataset import episode_dataset_root, load_control_record
        if has_control_frames(p):
            c = load_control_record(p)
            stages = np.array(c['stages'])
            post = c['post']
            n = len(stages)
            assert n == len(c['sim_times'])
            dt = float(np.median(np.diff(c['sim_times']))) if n > 1 else 0.02
            assert dt > 0
            hold_frames = frames_for_seconds(HOLD_SECONDS, dt)
            ids = c['arm_joint_ids']
            joints = post['dof_pos'][:, ids].numpy()
            margin = np.minimum(joints - limits[:, 0], limits[:, 1] - joints).min(1)
            positions = post['object_state'][:, :3].numpy().astype(float)
            quats = post['object_state'][:, 3:7].numpy().astype(float)
            ee = post['ee_pos'].numpy().astype(float)
            eq = post['ee_orn'].numpy().astype(float)
            force = post['object_finger_forces'].reshape(-1, 2, 3).norm(dim=-1).numpy()
            g0 = invrotate(quats[0], np.array([0.0, 0.0, 1.0]))
            r['settled_pose_tilt_from_requested_deg'] = float(np.arccos(np.clip(g0[2], -1, 1)) * 180 / np.pi)
            r['retention_protocol'] = c.get('controlled_retention_protocol', 'drift_only_calibration')
            r['retention_diagnostics'] = c.get('retention_diagnostics', {})
            r['initial_target_finger_force_n'] = force[0].tolist()
            r['initial_target_contact_free'] = bool((force[0] < 1).all())
            points = np.load(e['asset']['collision_support_path']).astype(float)
            support_z = float(e['support_z'])
            for phase in ['MOVE_TO_GRASP', 'AXIAL_INSERT', 'GRASP_OBJECT', 'LIFT_OBJECT', 'TRANSFER_PRESET']:
                active = np.where(stages == phase)[0]
                v = r[phase]
                v.update(frames=len(active), executed=bool(len(active)), duration_s=len(active) * dt)
                if not len(active):
                    continue
                v['min_actual_joint_margin_rad'] = finite(margin[active].min())
                v['last_force_norm_n'] = force[active[-1]].tolist()
                v['last10_bilateral_force_fraction'] = float((force[active[-10:]] >= 1).all(1).mean())
                v['minimum_object_z_m'] = float(positions[active, 2].min())
                if phase == 'LIFT_OBJECT':
                    clear = []
                    for first in range(0, len(active), 128):
                        ix = active[first:first + 128]
                        normal = invrotate(quats[ix], np.broadcast_to(np.array([0.0, 0.0, 1.0]), (len(ix), 3)))
                        bottom = positions[ix, 2] + (normal @ points.T).min(1)
                        clear.extend((bottom - support_z).tolist())
                    v['max_clearance_above_support_m'] = max(clear)
                    v['end_clearance_above_support_m'] = clear[-1]
                if phase in ('LIFT_OBJECT', 'TRANSFER_PRESET'):
                    q0 = c['pre']['ee_orn'][int(active[0])].numpy().astype(float)
                    g = np.array([0.0, 0.0, -1.0])
                    localg = invrotate(eq[active], np.broadcast_to(g, (len(active), 3)))
                    g0 = invrotate(q0, g)
                    angles = np.arccos(np.clip(localg @ g0, -1, 1)) * 180 / np.pi
                    v.update(max_gravity_change_deg=float(angles.max()), end_gravity_change_deg=float(angles[-1]))
                    tail = active[-min(hold_frames, len(active)):]
                    normal = invrotate(quats[tail], np.broadcast_to(np.array([0.0, 0.0, 1.0]), (len(tail), 3)))
                    bottom = positions[tail, 2] + (normal @ points.T).min(1)
                    v['last2s_min_clearance_above_support_m'] = float((bottom - support_z).min())
                    v['hold_gate'] = s.get('acceptance_diagnostics', {}).get(phase, {}).get('controlled_two_second_hold', {})
            lift = np.where(stages == 'LIFT_OBJECT')[0]
            loss = s.get('failure') == 'object_lost_from_gripper'
            r['operational_loss'] = loss
            r['confirmed_separation_and_fall'] = False
            if len(lift):
                start = int(lift[0])
                relative = invrotate(eq[start:], positions[start:] - ee[start:])
                reference = invrotate(c['pre']['ee_orn'][start].numpy().astype(float), c['pre']['object_state'][start, :3].numpy().astype(float) - c['pre']['ee_pos'][start].numpy().astype(float))
                drift = np.linalg.norm(relative - reference, axis=1)
                dist = np.linalg.norm(positions[start:] - ee[start:], axis=1)
                fall = float(positions[max(start, n - hold_frames):, 2].max() - positions[-1, 2])
                absent = bool((force[-min(5, n):] < 1).all())
                r['loss_evidence'] = {'final_relative_drift_m': float(drift[-1]), 'final_distance_growth_m': float(dist[-1] - dist[0]), 'recent_world_fall_m': fall, 'both_jaw_forces_absent_last5': absent}
                r['confirmed_separation_and_fall'] = bool(loss and absent and (dist[-1] - dist[0] > 0.03) and (fall > 0.015))
            tail = c.get('terminal_observation', {})
            r['post_terminal_observation_frames'] = tail.get('frames', 0)
            if tail.get('frames', 0):
                t = tail['post']
                tf = t['object_finger_forces'].reshape(-1, 2, 3).norm(dim=-1).numpy()
                op = t['object_state'][:, :3].numpy().astype(float)
                ep = t['ee_pos'].numpy().astype(float)
                r['terminal_observation'] = {'frames': len(tf), 'last_force_norm_n': tf[-1].tolist(), 'both_jaw_forces_absent_last5': bool((tf[-min(5, len(tf)):] < 1).all()), 'object_z_drop_after_terminal_m': float(positions[-1, 2] - op[-1, 2]), 'final_object_ee_distance_m': float(np.linalg.norm(op[-1] - ep[-1])), 'object_ee_distance_growth_from_terminal_m': float(np.linalg.norm(op[-1] - ep[-1]) - np.linalg.norm(positions[-1] - ee[-1]))}
                evidence = r['terminal_observation']
                r['confirmed_separation_and_fall'] = bool(r['operational_loss'] and evidence['both_jaw_forces_absent_last5'] and (evidence['object_z_drop_after_terminal_m'] > 0.015 or r.get('loss_evidence', {}).get('recent_world_fall_m', 0) > 0.015) and (evidence['final_object_ee_distance_m'] > np.linalg.norm(positions[max(0, int(lift[0]) if len(lift) else 0)] - ee[max(0, int(lift[0]) if len(lift) else 0)]) + 0.03))
        else:
            r.update(initial_target_contact_free=None, operational_loss=s.get('failure') == 'object_lost_from_gripper', confirmed_separation_and_fall=False)
        r['comfortable_capture_setup'] = bool(r['initial_accepted'] and r.get('initial_target_contact_free') and (r['minimum_planned_precapture_margin_rad'] is not None) and (r['minimum_planned_precapture_margin_rad'] >= 0.15) and r['GRASP_OBJECT']['executed'])
        r['carry_stress_qualified'] = bool(r['TRANSFER_PRESET'].get('max_gravity_change_deg', 0) >= 20)
        r['physical_endpoint_verified'] = bool(r['success'] and all((r[k].get('hold_gate', {}).get('value', 0) >= hold_frames for k in ['LIFT_OBJECT', 'TRANSFER_PRESET'])) and all((r[k].get('last2s_min_clearance_above_support_m', -1) > 0.005 for k in ['LIFT_OBJECT', 'TRANSFER_PRESET'])) and r['carry_stress_qualified'])
        if r['success']:
            assert r['physical_endpoint_verified'], (r['seed'], 'Reported success lacks complete free-hold and tilt evidence', r)
        r['ever_freely_lifted'] = r['LIFT_OBJECT'].get('max_clearance_above_support_m', -1) > 0.005 or r['hold_pass']
        if r['success']:
            r['observed_outcome'] = 'complete_free_hold_and_transfer'
        elif not r['initial_accepted']:
            r['observed_outcome'] = 'initialization_or_setup'
        elif r['failure'] in ['no_reachable_collision_free_pregrasp_route_after_position_search', 'precomputed_arm_trajectory_unreachable', 'no_reachable_collision_free_preset_transfer']:
            r['observed_outcome'] = 'planning_or_reachability'
        elif r['operational_loss'] and (not r['ever_freely_lifted']):
            r['observed_outcome'] = 'not_lifted_free_of_support'
        elif r['confirmed_separation_and_fall']:
            r['observed_outcome'] = 'confirmed_separation_after_free_lift'
        elif r['operational_loss']:
            r['observed_outcome'] = 'loss_guard_triggered_without_confirmed_fall'
        elif r['failed_stage'] == 'GRASP_OBJECT':
            r['observed_outcome'] = 'grasp_contact_not_established'
        else:
            r['observed_outcome'] = 'motion_or_acceptance_incomplete'
        rows.append(r)
    assert len(rows) == len(job['cases'])
    out = {'job': job['id'], 'requested': len(rows), 'rows': rows, 'metric_scope': 'Controlled grip/lift/hold/carry; scene and planning failures are not intrinsic object loss', 'sha256_job': hashlib.sha256(Path(job_path).read_bytes()).hexdigest(), 'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    temp = outpath.with_suffix('.tmp')
    temp.write_text(json.dumps(out, indent=2))
    temp.replace(outpath)
    print('EXTRACTED', job['id'], len(rows), 'endpoints', sum((r['success'] for r in rows)), 'comfortable_capture_samples', sum((r['comfortable_capture_setup'] for r in rows)), 'operational_losses', sum((r['operational_loss'] for r in rows)), 'confirmed_falls', sum((r['confirmed_separation_and_fall'] for r in rows)), flush=True)
    return out
if __name__ == '__main__':
    import sys
    extract_job(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
