"""Read-only regrouping of archived angle fields by actual free-jamb clearance."""
import argparse
import json
from pathlib import Path
import sqlite3
import numpy as np
from .conditions import clearance_conditions


def clearance_evidence(record, config):
    """Conservative bracket reuse: earlier successes, later failures.

    Missing boundary evidence stays unknown. In particular an earlier-angle
    failure must NEVER reject a later requested start angle.
    """
    field, known = record['angle_has_yaw'], record['angle_evaluated']
    angles = np.asarray(record['angles_deg'])
    positive = np.ones((len(field), config['starts']), bool)
    negative = np.zeros_like(positive)
    for si, thresholds in enumerate(config['condition_start_angles_deg']):
        for wi, target in enumerate(thresholds):
            before = np.searchsorted(angles, target+1e-9, side='right')-1
            after = np.searchsorted(angles, target-1e-9, side='left')
            yes = ((field[:, wi, ..., before:] & known[:, wi, ..., before:]).all(-1).any(axis=(1,2))
                   if before >= 0 else np.zeros(len(field), bool))
            no = ((~field[:, wi, ..., after:] & known[:, wi, ..., after:]).any(-1).all(axis=(1,2))
                  if after < len(angles) else np.zeros(len(field), bool))
            positive[:, si] &= yes
            negative[:, si] |= no
    negative |= (~record['body_clear_by_width'].all(1))[:, None]
    observed = record['point_evaluated'][:, None]
    positive &= observed
    negative &= observed
    if (positive & negative).any():
        raise ValueError('Conflicting clearance evidence')
    return positive, negative


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    c = json.loads((args.run_dir/'config.json').read_text())
    c.update(clearance_conditions(c['widths'], c['frame']))
    uri = (args.run_dir/'queue.sqlite').resolve().as_uri()+'?mode=ro'
    db = sqlite3.connect(uri, uri=True)
    tasks = db.execute("SELECT side,begin,count,result FROM tasks WHERE state='done'").fetchall()
    db.close()
    seen = np.zeros((2, c['starts'], c['points']), np.int16)
    good = np.zeros_like(seen)
    for side, begin, count, path in tasks:
        with np.load(path, allow_pickle=False) as z:
            record = {k:z[k] for k in ('angle_has_yaw','angle_evaluated','angles_deg',
                'body_clear_by_width','point_evaluated','widths_m','fingerprint')}
        if str(record['fingerprint']) != c['fingerprint'] or not np.array_equal(record['widths_m'], c['widths']):
            raise ValueError('Archived field source/domain mismatch')
        yes, no = clearance_evidence(record, c)
        seen[side, :, begin:begin+count] += (yes|no).T
        good[side, :, begin:begin+count] += yes.T
    passed = (good >= c['required']).all(0)
    rejected = (good+c['references']-seen < c['required']).any(0)
    unknown = ~(passed|rejected)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {k:c[k] for k in ('condition_type','condition_clearance_m',
                               'measurement_height_m','condition_start_angles_deg')}
    summary.update(source_fingerprint=c['fingerprint'], reused_completed_tasks=len(tasks),
        boundary_rule='earlier success / later failure; missing boundary stays unknown',
        counts=[dict(clearance_m=g, passed=int(a.sum()), rejected=int(b.sum()), unknown=int(d.sum()))
                for g,a,b,d in zip(c['condition_clearance_m'], passed, rejected, unknown)])
    np.savez_compressed(args.output/'clearance_aggregate.npz', passed=passed, rejected=rejected,
        unknown=unknown, seen=seen, good=good, condition_clearance_m=c['condition_clearance_m'])
    (args.output/'clearance_aggregate.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
