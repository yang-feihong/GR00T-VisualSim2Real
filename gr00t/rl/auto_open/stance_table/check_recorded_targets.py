"""Compare portable reset targets with existing recorded controller constants."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from gr00t.rl.auto_open.geometry import _matrix_to_quat_np
from gr00t.rl.robot_control.geometry import _quat_mul_np
from .input_storage import read_input


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snapshots',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();cases=json.loads(read_input('cases.json'));records=[]
    for path in args.snapshots:
        saved=torch.load(path,map_location='cpu',weights_only=False)
        cache=saved['constants'];geometry=cache['geometry'];motion=saved['motion']
        for row,seed in enumerate(saved['seeds']):
            center=cache['grasp_center_pos'][row].numpy();normal=geometry['door_normal'][row].numpy()
            basis=np.column_stack([normal,np.cross([0.,0.,1.],normal),[0.,0.,1.]])
            measured=np.array([center[2],geometry['handle_radius'][row],geometry['handle_half_length'][row]],float)
            choices=[(i,c) for i,c in enumerate(cases) if c['motion']==motion and
                     np.max(abs(measured-np.array([c['handle_height'],c['radius'],c['half_length']])))<2e-5]
            if not choices:
                records.append(dict(snapshot=str(path),motion=motion,seed=seed,matched=False));continue
            quat=_quat_mul_np(_matrix_to_quat_np(basis.T),cache['horizontal_orientation'][row].numpy())
            offset=(cache['center_standoff'][row].numpy()-center)@basis
            errors=[]
            for i,c in choices:
                q=np.array(c['cache']['horizontal_orientation'])
                delta=np.array(c['cache']['center_standoff'])-np.array(c['cache']['grasp_center_pos'])
                pe=float(np.max(abs(delta-offset)));qe=max(0.,1-abs(float(np.dot(q,quat))))
                errors.append((max(pe,qe),i,pe,qe))
            _,i,pe,qe=min(errors)
            records.append(dict(snapshot=str(path),motion=motion,seed=seed,matched=True,case=i,
                                position_error_m=pe,quaternion_dot_error=qe))
    summary=dict(total=len(records),matched=sum(r['matched'] for r in records),
                 matching='motion, handle height/radius/half-length; compare canonical target offsets and quaternion',
                 max_position_error_m=max(r.get('position_error_m',0) for r in records),
                 max_quaternion_dot_error=max(r.get('quaternion_dot_error',0) for r in records),records=records)
    args.output.write_text(json.dumps(summary,indent=2)+'\n')
    print({k:v for k,v in summary.items() if k!='records'})
    if summary['matched']!=summary['total'] or summary['max_position_error_m']>.0005 or summary['max_quaternion_dot_error']>1e-5:
        raise ValueError('Recorded reset target reconstruction disagrees with maintained inputs')


if __name__=='__main__':main()
