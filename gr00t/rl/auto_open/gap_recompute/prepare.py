"""Create a source-locked 32-worker run configuration without launching GPUs."""
import argparse
import importlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--builder-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--tail-chunk',type=int,default=8)
    args=p.parse_args()
    if not 0<args.tail_chunk<=args.chunk or args.workers<1:p.error('Invalid worker/chunk count')
    sys.path.insert(0,str(args.builder_dir));builder=importlib.import_module('build_width_depth')
    base=builder.base;axes=builder.stance_axes();fp,hashes=base.fingerprint()
    refs=json.loads((base.HERE/'references.json').read_text())
    from gr00t.rl.auto_open.gap_clearance import TYPICAL_DOOR_WIDTH_M, WIDTH_POLICY
    config=dict(fingerprint=fp,workers=args.workers,chunk=args.chunk,tail_chunk=args.tail_chunk,
        lease_s=120,tail_after_s=30,max_attempts=3,points=len(axes[0])*len(axes[1])*len(axes[2]),
        references=len(refs),required=24,
        x=axes[0].tolist(),y=axes[1].tolist(),yaw=axes[2].tolist(),
        heights=[base.CONFIG.height_nominal_m+h for h in base.CONFIG.height_offsets_m],
        widths=[TYPICAL_DOOR_WIDTH_M], typical_width_m=TYPICAL_DOOR_WIDTH_M,
        width_policy=WIDTH_POLICY, depths=list(base.CONFIG.insertion_lengths_m),
        frame=dict(center_x_m=-.02,depth_m=.10,opening_height_m=1.75))
    from .conditions import clearance_conditions
    config.update(clearance_conditions(config['widths'], config['frame']))
    config['starts'] = len(config['condition_clearance_m'])
    config['start_angles_deg'] = [angles[0] for angles in config['condition_start_angles_deg']]
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'config.json'
    if path.exists()and json.loads(path.read_text())!=config:raise ValueError('Use a new run directory')
    path.write_text(json.dumps(config,indent=2))
    (args.output/'source_lock.json').write_text(json.dumps(dict(fingerprint=fp,hashes=hashes),indent=2))
    print(json.dumps(dict(config=str(path),points=config['points'],workers=args.workers,fingerprint=fp)))


if __name__=='__main__':main()
