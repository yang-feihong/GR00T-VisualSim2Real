"""Recheck saved command paths independently of optimizer admission flags."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch

from gr00t.rl.scripts.offline_ee_search import (
    read_case,prepare_batch,robot_model,json_value,prepare_scene,default_scene)
from gr00t.rl.auto_open.route_collision_acceptance import collision_counts,scene_partitions
from gr00t.rl.auto_open.gripper_soft_region import GripperSoftRegion
from gr00t.rl.auto_open.release_constraints import release_departure_sample,release_constraint_counts
from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
from gr00t.rl.auto_open.joint_route_guidance import certify_continuous_ik
from gr00t.rl.auto_open.jaw_transit_acceptance import jaw_transit_counts
from gr00t.rl.robot_control.ee_commands import previous_ee_target


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True)
    ap.add_argument('--paths',required=True);ap.add_argument('--task',choices=['grasp','release'],required=True)
    ap.add_argument('--seeds',type=int,nargs='+',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--seed-policy',choices=['original','command','saved'],default='original')
    args=ap.parse_args();torch.set_num_threads(2);device='cuda:0';root=Path(args.root)
    cases=json.loads((root/f'{args.task}_cases.json').read_text())
    cases=[c for c in cases if c['seed'] in args.seeds]
    if len(cases)>48:raise ValueError('At most 48 environments per GPU')
    items=[read_case(c,args.task) for c in cases]
    state,env,scene,lever=prepare_batch(items,prepare_scene(default_scene()),device)
    model=robot_model(device);paths=Path(args.paths)
    files=[np.load(paths/f'seed{c["seed"]:03d}.npz') for c in cases]
    length=torch.tensor([int(f['length']) for f in files],device=device)
    width=max(int(f['length']) for f in files)
    def tensor(key):return torch.as_tensor(np.stack([f[key][:width] for f in files]),device=device)
    p,q,a=(tensor(k).double() for k in ('p','q','a'))
    rows=torch.arange(len(cases),device=device);dt=.02
    handoff=release_departure_sample(p,q,length) if args.task=='release' else None
    prepared=[(index,subset,GripperSoftRegion(model,subset,rows,None))
              for index,subset in scene_partitions(scene,lever)]
    counts=[]
    for part in prepared:
        counts.append(collision_counts(model,scene,lever,rows,p,q,a,length,dt,
            panel_index=1,release_handoff=handoff,prepared=[part]))
    counts=torch.stack(counts,1)
    rates=published_rates_valid(p,q,a,length,dt=dt);monotone=closure_is_monotone(a,length)
    release=torch.zeros_like(length)
    transits=torch.zeros((len(length),2),device=device,dtype=torch.long)
    if args.task=='release':
        guide=NS(scene=scene,lever=lever,model=model,rows=rows,release_phase_samples=handoff)
        release=release_constraint_counts(guide,p,q,a,length,owners=rows)
        transits=jaw_transit_counts(model,lever,rows,p,q,a,length)
    act=state['arm_actuator'];ids=act['arm_joint_ids'][0].long();limits=act['dof_pos_limits'][0,ids].double()
    witness=None
    if args.task=='grasp' and args.seed_policy=='original':
        witness=state['dof_pos'][:,ids,None].transpose(1,2).double().expand(-1,width,-1)
    if args.seed_policy=='saved':
        witness=tensor('joint_witness').double()
    ik,inverse,ik_metrics=certify_continuous_ik(p,q,length,state['root_states'].double(),
        state['dof_pos'][:,ids].double(),limits,dt,terminal_fade=args.task=='grasp',witness=witness)
    start,start_q=previous_ee_target(state,rows)
    end=torch.as_tensor(np.stack([x.end for x in items]),device=device).float().double()
    end_q=torch.as_tensor(np.stack([x.end_q for x in items]),device=device).float().double()
    boundary=(p[:,0]==start.float().double()).all(-1)&(q[:,0]==start_q.float().double()).all(-1)
    boundary &= (p[rows,length-1]==end).all(-1)&(q[rows,length-1]==end_q).all(-1)
    boundary &= (a[:,0]==state['gripper_command'][:,0].float().double())
    terminal=torch.as_tensor(np.stack([x.terminal for x in items]),device=device).float().double()
    boundary &= a[rows,length-1]==terminal
    boundary &= (length>0)&(length<=p.shape[1])
    valid=rates&monotone&ik&boundary&(counts.sum(-1)==0)&(release==0)&(transits.sum(-1)==0)
    result=dict(seed=[c['seed'] for c in cases],valid=valid,rates=rates,monotone=monotone,
        ik=ik,boundary=boundary,collision_counts=counts,scene_objects=[part[0] for part in prepared],
        release_constraint_counts=release,jaw_transit_counts=transits,handoff=handoff,ik_metrics=ik_metrics,
        declared_success=[bool(f['valid']) for f in files],seed_policy=args.seed_policy)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(json_value(result),indent=2)+'\n')
    for seed,passed in zip(result['seed'],json_value(valid)):print('AUDIT',args.task,seed,passed,flush=True)
    declared=torch.tensor(result['declared_success'],device=device)
    if (declared&~valid).any():raise RuntimeError('A declared success failed independent saved-path validation')


if __name__=='__main__':main()
