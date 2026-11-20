"""Verify accepted leaf certificates and assemble the two-sided intersection."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from .queue import Queue
from .conditions import condition_valid, accepted_result_fingerprints


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--builder-dir',type=Path,required=True)
    args=p.parse_args()
    import numpy as np
    from gr00t.rl.auto_open.gap_stance_exists import validate_certificates
    config=json.loads((args.run_dir/'config.json').read_text());queue=Queue(args.run_dir/'queue.sqlite',config)
    sys.path.insert(0,str(args.builder_dir));base=importlib.import_module('build_width_depth').base
    if base.fingerprint()[0]!=config['fingerprint']:raise ValueError('Source changed before finalization')
    status=queue.status()
    if any(status['tasks'].get(k,0)for k in ('running','pending','failed'))or status['points_decided']!=config['points']:
        raise ValueError('Incomplete queue/population; refusing partial table')
    verified={};files=[]
    for task,path in queue.db.execute("SELECT id,result FROM tasks WHERE state='done'"):
        raw=Path(path).read_bytes()
        with np.load(path,allow_pickle=False)as z:d={k:z[k].copy()for k in z.files}
        if str(d['fingerprint']) not in accepted_result_fingerprints(config):raise ValueError('Unapproved result source')
        validate_certificates(d)
        valid=condition_valid(d,config)
        if not np.array_equal(valid,d['valid']):raise ValueError('Invalid recorded start views')
        for i in np.flatnonzero(d['point_evaluated']):
            key=(int(d['side']),int(d['reference']),int(d['point_offset'])+int(i))
            if key in verified:raise ValueError('Duplicate accepted observation')
            verified[key]=sum(int(v)<<s for s,v in enumerate(valid[i]))
        files.append(dict(task=task,path=path,source_fingerprint=str(d['fingerprint']),sha256=hashlib.sha256(raw).hexdigest()))
    saved={(s,r,p):b for s,r,p,b in queue.db.execute('SELECT side,ref,point,bits FROM observations')}
    if saved!=verified:raise ValueError('Queue/archived observation mismatch')
    done,qualified=queue.decided();assert all(done)
    points=np.stack(np.meshgrid(config['x'],config['y'],config['yaw'],indexing='ij'),-1).reshape(-1,3)
    temporary=args.run_dir/'joint_intersection.tmp.npz'
    condition_meta = ({k:config[k] for k in ('condition_type','condition_clearance_m',
        'measurement_height_m','condition_start_angles_deg','width_policy','typical_width_m')} if 'condition_clearance_m' in config
        else dict(start_angles_deg=config['start_angles_deg']))
    np.savez_compressed(temporary,points=points,**condition_meta,
        qualified=np.asarray(qualified,dtype=bool).T,source_fingerprint=config['fingerprint'])
    temporary.replace(args.run_dir/'joint_intersection.npz')
    summary=dict(state='complete',**status,fingerprint=config['fingerprint'],
                 observed_reference_points=len(verified),files=files,
                 compatible_result_fingerprints=config.get('compatible_result_fingerprints', []),
                 published_table_modified=False)
    (args.run_dir/'result_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items()if k!='files'}))


if __name__=='__main__':main()
