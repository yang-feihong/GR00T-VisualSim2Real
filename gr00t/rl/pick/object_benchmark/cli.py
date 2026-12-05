"""Plan/run/summarize native object evaluations using the working tree's pick pipeline."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

from gr00t.rl.pick.object_benchmark.protocol import (
    PROTOCOL_ID, HEIGHTS_M, HEADINGS_DEG, reviewed_pose_catalog,
)

ROOT = Path(__file__).resolve().parents[4]
BASELINE = ROOT/'gr00t/rl/config/pick/object_benchmark_v1/registry.json'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def plan_run(names, output, seed_start=260000, batch_size=96):
    from gr00t.rl.pick.asset_library import installed_assets
    output = Path(output).resolve()
    if (output/'plan.json').exists():
        raise ValueError('Plan already exists; run resumes it without changing its inputs')
    if batch_size <= 0 or seed_start < 0 or not names or len(names) != len(set(names)):
        raise ValueError("Require positive batch size, nonnegative seed and unique asset names")
    available = {a['name']:a for a in installed_assets()}
    names = sorted(available if names == ['all'] else names)
    missing = set(names)-set(available)
    if missing:
        raise ValueError(f'Assets missing or outside dimension/resource rules: {sorted(missing)}')
    assets = {name:available[name] for name in names}
    poses = {name:reviewed_pose_catalog(asset) for name,asset in assets.items()}
    cases = []
    for name in names:
        for group,index in enumerate(poses[name]['systematic_representative_indices']):
            for height_group,height in enumerate(HEIGHTS_M):
                for yaw in HEADINGS_DEG:
                    cases.append({'seed':seed_start+len(cases),'asset':name,'height':height,
                                  'height_group':height_group,'stable_pose':index,'pose_group':group,
                                  'yaw_deg':yaw,'carry_roll_deg':30,'fixture_policy_version':2})
    jobs = []
    for offset in range(0,len(cases),batch_size):
        jid=f'batch_{offset//batch_size:03d}'
        part=cases[offset:offset+batch_size]
        job={'id':jid,'protocol_id':PROTOCOL_ID,'container_output':str(output/'batches'/jid),
             'cases':part,'assets':{c['asset']:assets[c['asset']] for c in part},
             'poses':{c['asset']:poses[c['asset']] for c in part},'formal_plan_subset':True}
        path=output/'jobs'/f'{jid}.json';write_json(path,job);jobs.append(str(path))
    plan={'protocol_id':PROTOCOL_ID,'created':time.time(),'assets':assets,'poses':poses,
          'requested':len(cases),'cases':cases,'jobs':jobs,'working_tree_root_at_plan':str(ROOT),
          'orientation_sampling':'all reviewed physical settled classes x four heights x four headings',
          'score':'verified complete endpoint / comfortable actual closure attempts'}
    write_json(output/'plan.json',plan)
    print(f'PLANNED {len(names)} assets, {len(cases)} cases, {len(jobs)} batches',flush=True)
    return plan


def python_environment():
    env=os.environ.copy()
    extra=[str(ROOT),str(ROOT/'gr00t/rl/third_party/visual_wholebody_lowlevel')]
    # Isaac Python supplies Kit; standalone USD preparation also needs the USD library extension.
    isaac=Path(sys.executable).resolve().parents[3]
    usd=sorted((isaac/'extscache').glob('omni.usd.libs-*'))
    if usd:
        extra.append(str(usd[-1]))
        env['LD_LIBRARY_PATH']=str(usd[-1]/'bin')+':'+env.get('LD_LIBRARY_PATH','')
    env['PYTHONPATH']=os.pathsep.join(extra+[env.get('PYTHONPATH','')])
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return env


def execution_provenance():
    files = sorted((ROOT/'gr00t/rl/pick').rglob('*.py'))
    files += [ROOT/'gr00t/rl/scripts/doorman_auto_open.py']
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return {'source_sha256': hashes, 'python':sys.version,
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}


def run_plan(plan_path, gpus, slots=4):
    if slots <= 0 or not gpus or len(gpus) != len(set(gpus)):
        raise ValueError('Require positive slots and unique GPU IDs')
    lease_path=Path(plan_path).resolve().parent/'runner.lock'
    with lease_path.open('w') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_plan(plan_path,gpus,slots)


def _run_plan(plan_path, gpus, slots):
    plan_path=Path(plan_path).resolve();plan=json.loads(plan_path.read_text());pending=queue.Queue()
    for path in plan['jobs']:pending.put(Path(path))
    errors=[]
    def lane(gpu,slot):
        while True:
            try:path=pending.get_nowait()
            except queue.Empty:return
            job=json.loads(path.read_text());out=Path(job['container_output']);state=out/'benchmark_state.json';analysis=out/'controlled_analysis.json'
            try:
                if analysis.exists():
                    result=json.loads(analysis.read_text())
                    if result['sha256_job']!=hashlib.sha256(path.read_bytes()).hexdigest():
                        raise ValueError('Existing results have a different input manifest')
                    if len(result['rows'])==len(job['cases']):
                        if not state.exists() or json.loads(state.read_text()).get('status')!='complete':
                            raise ValueError('Existing analysis lacks completed infrastructure audit; inspect without rerunning')
                        continue
                if list((out/'logs/rank0-control').glob('seed_*/summary.json')):
                    raise ValueError('Partial existing batch: preserve evidence and inspect it; no automatic overwrite')
                out.mkdir(parents=True,exist_ok=True)
                write_json(state,{'status':'running','gpu':gpu,'slot':slot,'started':time.time(),'pid':os.getpid()})
                write_json(out/'execution_provenance.json',execution_provenance())
                env=python_environment();prepare_env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)}
                cache=plan_path.parent/'derived_cache'/f'gpu{gpu}_slot{slot}'
                env['AUTO_OPEN_DERIVED_CACHE_ROOT']=str(cache)
                with (out/'driver.log').open('w') as log:
                    subprocess.run([sys.executable,'-m','gr00t.rl.pick.object_benchmark.prepare',str(path)],env=prepare_env,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
                    command=[sys.executable,'-m','gr00t.rl.batch_workflow','--root',str(out),'--entry',str(Path(__file__).with_name('entry.py')),'--gpu-ids',str(gpu),'--seeds',*[str(c['seed']) for c in job['cases']],'--','--headless','--device','cuda:0','--max_steps','10000','--collection_camera_mode','none','--disable_rgb_cameras','--ee_recording_mode','physical','--task_kind','pick_external','--pick_operation','pick_place','--terminal_stage','SUCCESS','--arm_color_randomization','off','--basket_appearance_randomization','off','--pick_episode_manifest',str(out/'inputs/manifest.json')]
                    subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
                    subprocess.run([sys.executable,'-m','gr00t.rl.pick.object_benchmark.analysis',str(path)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
                console=(out/'logs/rank0.console.log').read_text(errors='replace')
                markers=[m for m in ['Traceback (most recent call last)','CUDA out of memory','Unable to create triangle mesh for:','Unable to create convex mesh for:','triangulation data request failed'] if m in console]
                if markers:raise ValueError('Infrastructure errors: '+str(markers))
                write_json(state,{'status':'complete','gpu':gpu,'slot':slot,'ended':time.time()})
                print('COMPLETE',job['id'],flush=True)
            except Exception as error:
                errors.append({'job':job['id'],'error':str(error)})
                write_json(state,{'status':'needs_inspection','error':str(error),'ended':time.time()})
                print('NEEDS_INSPECTION',job['id'],error,flush=True)
            finally:pending.task_done()
    with ThreadPoolExecutor(max_workers=len(gpus)*slots) as pool:
        futures=[pool.submit(lane,g,s) for g in gpus for s in range(slots)]
        for f in futures:f.result()
    write_json(plan_path.parent/'run_finished.json',{'ended':time.time(),'errors':errors})
    if errors:raise RuntimeError(errors)


def summarize(plan_path, publish=False):
    plan_path=Path(plan_path).resolve();plan=json.loads(plan_path.read_text());rows=[]
    for job_path in plan['jobs']:
        job=json.loads(Path(job_path).read_text());out=Path(job['container_output'])
        state=json.loads((out/'benchmark_state.json').read_text())
        if state['status']!='complete':raise ValueError('Cannot score an incomplete/invalid batch')
        analysis=json.loads((out/'controlled_analysis.json').read_text())
        if analysis['sha256_job']!=hashlib.sha256(Path(job_path).read_bytes()).hexdigest():raise ValueError('Job changed after execution')
        rows+=analysis['rows']
    if {r['seed'] for r in rows}!={c['seed'] for c in plan['cases']} or len(rows)!=plan['requested']:raise ValueError('Missing/duplicate trials')
    scores={}
    for name,asset in plan['assets'].items():
        source=[r for r in rows if r['asset']==name];valid=[r for r in source if r['comfortable_capture_setup']];success=sum(r['physical_endpoint_verified'] for r in valid);count=len(valid);pose=plan['poses'][name]
        scores[name]={'source_asset':name,'protocol_id':plan['protocol_id'],'source_fingerprint':pose['source_fingerprint'],'native_size_m':asset['size_m'],'native_mass_kg':asset['mass_kg'],'selected_pose_count':len(pose['systematic_representative_indices']),'planned_trials':len(source),'completed_trials':len(source),'comfortable_attempts':count,'complete_successes':success,'success_rate':success/count if count else None,'measurement_complete':True,'run_plan':str(plan_path),'outcomes':{key:sum(r['observed_outcome']==key for r in source) for key in sorted({r['observed_outcome'] for r in source})}}
        if pose.get('settled_catalog_id'):
            scores[name].update(settled_catalog_id=pose['settled_catalog_id'],
                                physical_settled_class_count=pose['physical_settled_class_count'])
    result={'protocol_id':plan['protocol_id'],'created':time.time(),'assets':scores}
    write_json(plan_path.parent/'scores.json',result)
    if publish:
        registry=json.loads(BASELINE.read_text()) if BASELINE.exists() else {'schema':'pick_object_admission_v1','assets':{}}
        # Publish compact evidence with the decision; raw physical traces stay in the run directory.
        evidence_id=hashlib.sha256(plan_path.read_bytes()).hexdigest()[:16]
        evidence=BASELINE.parent/f'trials_{evidence_id}.csv'
        fields=['seed','asset','pose_group','stable_pose','height','yaw_deg','comfortable_capture_setup','physical_endpoint_verified','observed_outcome','failed_stage','failure','summary_sha256']
        temp=evidence.with_suffix('.csv.tmp')
        with temp.open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            writer.writerows({k:r.get(k) for k in fields} for r in rows)
        temp.replace(evidence)
        write_json(BASELINE.parent/f'plan_{evidence_id}.json',plan)
        for score in scores.values():score['reference_cases']=evidence.name
        registry['assets'].update(scores);write_json(BASELINE,registry)
        export_admission_table(registry['assets'])
    print('SCORED',len(scores),'assets','published' if publish else '',flush=True)
    return result


def export_admission_table(assets):
    from gr00t.rl.pick.object_admission import target_admission
    from gr00t.rl.pick.settled_poses.catalog import reviewed_entry, MissingSettledPoseCatalog
    target=BASELINE.with_name('admission.csv')
    labels={}
    if target.exists():
        with target.open() as stream:
            labels={row['source_asset']:row.get('object_zh','') for row in csv.DictReader(stream)}
    from gr00t.rl.pick.assets import ASSET_ROOT
    for name in assets:
        metadata_path=ASSET_ROOT/name/'asset.json'
        if not labels.get(name) and metadata_path.is_file():
            labels[name]=json.loads(metadata_path.read_text()).get('object_zh','')
    fields=['source_asset','object_zh','admitted','physical_settled_class_count','selected_pose_count','complete_successes','comfortable_attempts','success_rate','reason']
    temp=target.with_suffix('.csv.tmp')
    with temp.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,r in sorted(assets.items(),key=lambda item:-(item[1].get('success_rate') or 0)):
            review=target_admission({'name':name},registry=assets)
            try:count=len(reviewed_entry(name)['classes'])
            except MissingSettledPoseCatalog:count=0
            writer.writerow({**{k:r[k] for k in fields if k in r},'source_asset':name,
                             'object_zh':labels.get(name,''),'admitted':review['eligible'],
                             'physical_settled_class_count':count,'reason':review['reason']})
    temp.replace(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('plan');p.add_argument('--assets',nargs='+',required=True,help='Installed source names, or all (includes unadmitted objects)');p.add_argument('--output',type=Path,required=True);p.add_argument('--seed-start',type=int,default=260000);p.add_argument('--batch-size',type=int,default=96)
    p=sub.add_parser('run');p.add_argument('--plan',type=Path,required=True);p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--slots-per-gpu',type=int,default=4)
    p=sub.add_parser('summarize');p.add_argument('--plan',type=Path,required=True);p.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.action=='plan':plan_run(args.assets,args.output,args.seed_start,args.batch_size)
    elif args.action=='run':run_plan(args.plan,[int(g) for g in args.gpus.split(',')],args.slots_per_gpu)
    else:summarize(args.plan,args.publish)

if __name__=='__main__':main()
