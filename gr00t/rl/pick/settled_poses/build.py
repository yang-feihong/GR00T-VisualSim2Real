"""Plan parallel physical settling probes and publish compact per-object resting classes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from gr00t.rl.pick.settled_poses.catalog import PROTOCOL,ANGLE_DEG,REGISTRY,cover_directions,physical_classes


def plan(output,names,batch_size=768):
    from scipy.spatial.transform import Rotation
    from gr00t.rl.pick.asset_library import installed_assets
    from gr00t.rl.pick.object_benchmark.protocol import measure_pose_catalog
    from gr00t.rl.pick.object_benchmark.cli import write_json
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists():raise ValueError('Plan already exists; preserve it')
    if batch_size<=0:raise ValueError('Batch size must be positive')
    assets={a['name']:a for a in installed_assets() if names==['all'] or a['name'] in names}
    if names!=['all'] and set(names)!=set(assets):raise ValueError('Unknown asset IDs')
    cases=[];catalog={}
    # Geometric candidates are only proposals; the published classes come from physics endpoints.
    for name,asset in assets.items():
        pose=measure_pose_catalog(asset);indices=cover_directions(pose['rotations'],pose['probabilities'])
        points=np.load(Path(asset['usd_path']).with_name('collision_support.npy'))
        catalog[name]={'source_fingerprint':pose['source_fingerprint'],'raw_candidates':len(pose['rotations']),'covered_directions':len(indices)}
        for index in indices:
            for perturb,(x,y) in enumerate([(8,0),(-8,0),(0,8),(0,-8)]):
                rotation=Rotation.from_euler('z',perturb*90,degrees=True).as_matrix()@Rotation.from_euler('xy',[x,y],degrees=True).as_matrix()@np.array(pose['rotations'][index]);q=Rotation.from_matrix(rotation).as_quat()
                cases.append({'asset':name,'candidate_index':index,'jitter':perturb,'height':float(.015-np.min(points@rotation[2])),'quaternion_wxyz':q[[3,0,1,2]].tolist()})
        print('PLAN_ASSET',name,len(pose['rotations']),'directions',len(indices),flush=True)
    jobs=[]
    for offset in range(0,len(cases),batch_size):
        part=cases[offset:offset+batch_size];path=output/f'job_{len(jobs):03d}.json';write_json(path,{'protocol':PROTOCOL,'assets':{c['asset']:assets[c['asset']] for c in part},'cases':part});jobs.append(str(path))
    write_json(output/'plan.json',{'protocol':PROTOCOL,'assets':assets,'catalog':catalog,'jobs':jobs,'trials':len(cases),'direction_cover_deg':ANGLE_DEG,'perturbation_deg':8,'release_gap_m':.015})
    print('PLANNED',len(assets),'assets',len(cases),'trials',len(jobs),'batches',flush=True)


def publish(plan_path):
    from gr00t.rl.pick.object_benchmark.cli import write_json
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text());by_asset={n:[] for n in plan['assets']}
    from gr00t.rl.pick.object_benchmark.protocol import source_fingerprint
    if plan['protocol']!=PROTOCOL:raise ValueError('Unsupported review protocol')
    for name,asset in plan['assets'].items():
        if source_fingerprint(asset)!=plan['catalog'][name]['source_fingerprint']:
            raise ValueError(f'{name}: source changed since review plan')
    for job_path in plan['jobs']:
        job_path=Path(job_path);job=json.loads(job_path.read_text());result=json.loads(job_path.with_suffix('.result.json').read_text())
        if result.get('protocol')!=PROTOCOL or result.get('seconds',0)<12 or result.get('dt')!=.005 or result.get('gpu_patch_capacity',0)<2**22:
            raise ValueError('Physics result used incompatible review conditions')
        if result.get('assets')!=job['assets']:raise ValueError('Physics source asset mismatch')
        if len(result['rows'])!=len(job['cases']):raise ValueError('Incomplete physics batch')
        for c,r in zip(job['cases'],result['rows']):
            if any(c[k]!=r[k] for k in c):raise ValueError('Physics result does not match planned input')
            by_asset[r['asset']].append(r)
    if sum(map(len,by_asset.values()))!=plan['trials']:raise ValueError('Incomplete review plan')
    registry=json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {'protocol':PROTOCOL,'angular_resolution_deg':ANGLE_DEG,'assets':{}}
    for name,rows in by_asset.items():
        groups=physical_classes(rows)
        if not groups:raise ValueError(f'{name}: no measured stable endpoint; inspect, do not fall back to raw faces')
        entry={**plan['catalog'][name],'source_asset':name,'measurement_complete':True,'angular_resolution_deg':ANGLE_DEG,'classes':groups,'physics_trials':len(rows),'stable_trials':sum(r['stable'] for r in rows),'reference_plan':str(plan_path).split('/GR00T-VisualSim2Real/')[-1]}
        entry['catalog_id']=hashlib.sha256(json.dumps(entry,sort_keys=True).encode()).hexdigest()[:20]
        registry['assets'][name]=entry
        print('PHYSICAL_CLASSES',name,len(groups),'stable',entry['stable_trials'],'/',len(rows),flush=True)
    registry['physics']={'dt_s':.005,'settle_seconds':12.,'quiet_window_seconds':1.,'max_position_span_m':.002,'max_gravity_span_deg':2.,'max_linear_speed_m_s':.01,'contact_offset_m':.002,'rest_offset_m':0.,'static_friction':.8,'dynamic_friction':.6,'solver_position_iterations':16,'solver_velocity_iterations':2,'proposal_cover_deg':ANGLE_DEG,'proposal_perturbation_deg':8.,'release_gap_m':.015}
    write_json(REGISTRY,registry)
    from gr00t.rl.pick.object_admission import REGISTRY_PATH
    if REGISTRY_PATH.exists():
        benchmark=json.loads(REGISTRY_PATH.read_text())
        benchmark['settled_pose_review']='../settled_pose_v1/registry.json'
        for name,result in benchmark['assets'].items():
            entry=registry['assets'].get(name)
            if entry and entry['source_fingerprint']==result.get('source_fingerprint'):
                result['physical_settled_class_count']=len(entry['classes'])
                result['settled_catalog_id']=entry['catalog_id']
        write_json(REGISTRY_PATH,benchmark)
    import csv
    with REGISTRY.with_name('classes.csv').open('w') as stream:
        fields=['source_asset','physical_settled_class_count','class_id','up_native','rotation','observed_trials','source_fingerprint','catalog_id']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,entry in sorted(registry['assets'].items()):
            for group in entry['classes']:
                writer.writerow({'source_asset':name,'physical_settled_class_count':len(entry['classes']),'class_id':group['class_id'],'up_native':json.dumps(group['up_native']),'rotation':json.dumps(group['rotation']),'observed_trials':group['observed_trials'],'source_fingerprint':entry['source_fingerprint'],'catalog_id':entry['catalog_id']})



def run(plan_path, gpus):
    """One standalone GPU batch per card; serialize jobs, never simulate envs in Python loops."""
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from gr00t.rl.pick.object_benchmark.cli import python_environment
    plan_path=Path(plan_path).resolve();data=json.loads(plan_path.read_text())
    devices=[int(value) for value in gpus.split(',')]
    if not devices or len(set(devices))!=len(devices):raise ValueError('Require unique GPU IDs')
    def worker(slot):
        for index,source in enumerate(data['jobs']):
            if index%len(devices)!=slot:continue
            job=Path(source);output=job.with_suffix('.result.json');log=job.with_suffix('.log')
            if output.exists():
                result=json.loads(output.read_text())
                if result.get('protocol')!=PROTOCOL or result.get('gpu_patch_capacity',0)<2**22:
                    raise ValueError(f'{output}: incompatible result; use a new review directory')
            else:
                env=python_environment();env.update(CUDA_VISIBLE_DEVICES=str(devices[slot]),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                with log.open('w') as stream:
                    subprocess.run([sys.executable,'-m','gr00t.rl.pick.settled_poses.probe','--job',str(job),'--output',str(output),'--device','cuda:0'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            if log.exists() and 'PhysX error:' in log.read_text():
                raise ValueError(f'{log}: physics error invalidates this batch')
            print('REVIEW_BATCH_COMPLETE',index,'GPU',devices[slot],flush=True)
    with ThreadPoolExecutor(len(devices)) as pool:list(pool.map(worker,range(len(devices))))


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    q=s.add_parser('plan');q.add_argument('--output',type=Path,required=True);q.add_argument('--assets',nargs='+',default=['all']);q.add_argument('--batch-size',type=int,default=768)
    q=s.add_parser('run');q.add_argument('--plan',type=Path,required=True);q.add_argument('--gpus',default='0,1,2,3')
    q=s.add_parser('publish');q.add_argument('--plan',type=Path,required=True)
    a=p.parse_args()
    if a.action=='plan':plan(a.output,a.assets,a.batch_size)
    elif a.action=='run':run(a.plan,a.gpus)
    else:publish(a.plan)

if __name__=='__main__':main()
