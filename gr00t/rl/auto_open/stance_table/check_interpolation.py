"""Fresh IK checks at eligible interpolated tuples between height knots."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .input_storage import read_input
from .build import RESULTS, CONFIG, geometry_families, joint_limits, load_model, evaluate
from .validation import validate_bundle
from .result_storage import read_result, publish_results


def queries(table,motion,samples):
    x,y,a=np.meshgrid(*(table[k] for k in ('x','y','yaw')),indexing='ij')
    grid=np.column_stack([x.ravel(),y.ravel(),a.ravel()]);rows=[]
    for hi in range(len(table['heights'])-1):
        height=(table['heights'][hi]+table['heights'][hi+1])/2
        estimated=(table['rates'][hi,motion]+table['rates'][hi+1,motion])/2
        ids=np.flatnonzero(estimated.ravel()>=.95-1e-7)
        if not len(ids):continue
        ids=ids[np.unique(np.round(np.linspace(0,len(ids)-1,min(samples,len(ids)))).astype(int))]
        rows.extend([dict(height=float(height),grid_index=int(i),xyz=grid[i].tolist(),
                          estimated_rate=float(estimated.ravel()[i])) for i in ids])
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--part',type=int,default=0);ap.add_argument('--parts',type=int,default=1)
    ap.add_argument('--samples',type=int,default=8);ap.add_argument('--assemble',action='store_true')
    args=ap.parse_args();torch.set_num_threads(1)
    manifest=validate_bundle()
    with np.load(Path(__file__).resolve().parent.parent/'stance_distribution.npz') as f:
        table={k:f[k].copy() for k in f.files}
    cases=json.loads(read_input('cases.json'));out=RESULTS/'interpolation';out.mkdir(parents=True,exist_ok=True)
    if args.assemble:
        records=[]
        for mode,motion in enumerate(CONFIG['motions']):
            points=queries(table,mode,args.samples)
            passed=np.zeros(len(points),dtype=int);population=0
            for ci,c in enumerate(cases):
                if c['motion']!=motion:continue
                shard=json.loads(read_result(f'interpolation/case_{ci:02d}.json'))
                if shard['fingerprint']!=manifest['fingerprint'] or shard['samples']!=args.samples:
                    raise ValueError('Interpolation provenance mismatch')
                passed+=np.array(shard['passed'],dtype=int);population+=1
            records.extend([dict(motion=motion,**q,passed=int(n),population=population,actual_rate=float(n/population))
                            for q,n in zip(points,passed)])
        result=dict(fingerprint=manifest['fingerprint'],points=len(records),
                    total_door_queries=sum(r['population'] for r in records),
                    passed_door_queries=sum(r['passed'] for r in records),
                    qualified_points=sum(r['actual_rate']>=.95-1e-7 for r in records),records=records)
        (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        publish_results()
        print({k:v for k,v in result.items() if k!='records'});return
    model=load_model();limits=joint_limits()
    for ci in list(range(len(cases)))[args.part::args.parts]:
        c=cases[ci];points=queries(table,CONFIG['motions'].index(c['motion']),args.samples)
        if points:
            families=geometry_families(c,model)
            _,passed,_=evaluate(c,np.array([p['height'] for p in points]),
                                np.array([p['xyz'] for p in points]),families,limits)
            passed=passed.tolist()
        else:passed=[]
        (out/f'case_{ci:02d}.json').write_text(json.dumps(dict(fingerprint=manifest['fingerprint'],
            samples=args.samples,case=ci,passed=passed))+'\n')
        print(json.dumps(dict(case=ci,passed=sum(passed),count=len(points))),flush=True)


if __name__=='__main__':main()
