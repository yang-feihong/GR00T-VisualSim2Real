"""Replan archived command boundaries on current USD geometry without a simulator.

Input decoding and static USD/CAD preparation precede tensor-parallel planning.
Only reporting after planning moves results back to the host.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from pxr import Usd, UsdGeom, Gf

from gr00t.rl.auto_open.ee_endpoint_route import plan_endpoint_route
from gr00t.rl.auto_open.joint_grasp import GripperContactModel
from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
from gr00t.rl.auto_open.gripper_soft_region import prepare_body_cuboids
from gr00t.rl.auto_open.ee_red_box_cover import build_box_cover
from gr00t.rl.robot_control.geometry import read_gripper_colliders
from gr00t.rl.robot_control.ee_commands import previous_ee_target
from gr00t.rl.utils.b2z1_asset import ROBOT_USD
from gr00t.rl.manual_doors.asset import prepare_scene, default_scene
from gr00t.rl.vlnverse_doors.room_geometry import grouped_room_geometries


def json_value(value):
    if torch.is_tensor(value):return value.detach().cpu().tolist()
    if isinstance(value,dict):return {k:json_value(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_value(v) for v in value]
    return value


def read_case(case,task):
    ep=Path(case.get('original_episode',case.get('episode')))
    plans=json.loads((ep/'planning.json').read_text())
    plan=next(p for p in plans if p['id']==case['plan_id'])
    with np.load(ep/'arrays.npz') as archive:
        def decode(value):
            if isinstance(value,dict) and 'array' in value:return archive[value['array']].copy()
            if isinstance(value,dict):return {k:decode(v) for k,v in value.items()}
            if isinstance(value,bool):return np.asarray(value)
            return value
        state=decode(plan['inputs'])
        label='joint_release_restore' if task=='release' else 'coupled_grasp'
        path=next((t for t in plan['trajectories'] if t['label']==label),None)
        if path is not None:
            channels=decode(path['channels'])
            count=int(decode(path['length']))
            end=channels['ee_position_world_m'][count-1]
            end_q=channels['ee_orientation_world_wxyz'][count-1]
            terminal=channels['gripper_aperture_rad'][count-1]
            source='recorded task endpoint; recorded interior path is not used'
        else:
            # Failed grasp plans still contain all original endpoint requests.
            # Freeze the first requested endpoint; never drop these 15 inputs.
            if task!='grasp':raise ValueError('Missing release task boundary')
            search=decode(plan['searches'][0])
            index=int(search['selected_index'])
            index=max(0,index)
            end=search['parameters']['position_world_m'][index]
            end_q=search['parameters']['orientation_world_wxyz'][index]
            terminal=np.asarray(0.,dtype=np.float64)
            source=f'original endpoint request index {index}; no archived output path'
    prov=json.loads((ep/'manifest.json').read_text())['provenance']
    runtime=json.loads((ep/'diagnostics.json').read_text())['runtime']
    return NS(case=case,state=state,end=end,end_q=end_q,terminal=terminal,
              provenance=prov,side=runtime['scene']['robot_side'],endpoint_source=source)


def stack_states(states,device):
    def stack(values):
        if isinstance(values[0],dict):return {k:stack([v[k] for v in values]) for k in values[0]}
        if isinstance(values[0],np.ndarray):return torch.as_tensor(np.stack(values),device=device)
        return values[0]
    return stack(states)


def robot_model(device):
    robot=Usd.Stage.Open(str(ROBOT_USD));xc=UsdGeom.XformCache()
    def pose(name):
        prim=next(p for p in robot.Traverse() if p.GetName()==name)
        transform=xc.GetLocalToWorldTransform(prim);q=transform.ExtractRotationQuat()
        return [*transform.ExtractTranslation(),q.GetReal(),*q.GetImaginary()]
    poses=torch.tensor([pose(name) for name in ('link06','gripperMover','gripper_link')],
                       device=device,dtype=torch.float64)
    reference=dict(ee_pos=poses[2,:3][None],ee_orn=poses[2,3:7][None],
        robot_body_state_w=poses[None],gripper_position=poses.new_zeros(1,1))
    model=GripperContactModel.from_state(reference,read_gripper_colliders(robot),
                                        dict(fixed_body_idx=0,moving_body_idx=1,tcp_body_idx=2))
    build_box_cover(model);prepare_body_cuboids(model)
    import warp as wp
    for mesh in (model.fixed,model.moving,model.withdrawal_fixed):
        mesh._query_bounds=(wp.vec3(*mesh.vertices.amin(0).tolist()),
                            wp.vec3(*mesh.vertices.amax(0).tolist()))
    return model


def prepare_batch(items,record,device):
    from gr00t.rl.auto_open.geometry import _joint_axis_in_parent
    from gr00t.rl.auto_open.handle_constraints import horizontal_handle_reference
    state=stack_states([item.state for item in items],device)
    origins=torch.tensor([item.provenance['batch_scene_origin_m'] for item in items],
                         device=device,dtype=torch.float64)
    n=len(items);stage=Usd.Stage.CreateInMemory();roots=[]
    for row,item in enumerate(items):
        root=f'/World/envs/env_{row}/Door';roots.append(root)
        parent=UsdGeom.Xform.Define(stage,f'/World/envs/env_{row}')
        parent.AddTranslateOp().Set(Gf.Vec3d(*map(float,item.provenance['batch_scene_origin_m'])))
        stage.DefinePrim(root,'Xform').GetReferences().AddReference(record['scene_usd_path'],record['source_prim'])
    # The manual-door archive uses hinge/handle joint indices 0/1 and
    # frame/panel/handle body indices 0/1/2. Match both production planners:
    # retain the measured panel pose, but query the handle at joint angle zero.
    axes=np.asarray([_joint_axis_in_parent(stage.GetPrimAtPath(root+'/door_panel/handle_joint'))
                     for root in roots])
    reference=NS(panel_body_idx=1,handle_body_idx=2,handle_joint_idx=1,
        handle_joint_axis_panel_local=torch.as_tensor(axes,device=device,dtype=state['door_body_state_w'].dtype))
    state=horizontal_handle_reference(reference,state)
    env=NS(device=device,num_envs=n,dt=.02,sim=NS(stage=stage),scene=NS(env_origins=origins),
           door=NS(prim_path_for_env=lambda row:roots[row],body_names=['source_frame','door_panel','door_handle']))
    groups=grouped_room_geometries([record]*n,device)
    env.vlnverse_clearance=NS(ground_z=origins[:,2]+record['center'][2],_room_geometries=lambda:groups)
    controllers=[NS(panel_body_idx=1,robot_side=item.side,handle_collider_path=None) for item in items]
    scene=GraspScene(env,controllers,state,include_handle=True)
    lever=LeverSurfaces.from_env(env,controllers,state,dict(handle_body_idx=2))
    return state,env,scene,lever


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--task',choices=['grasp','release'],required=True)
    parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=12);parser.add_argument('--seeds',type=int,nargs='*')
    args=parser.parse_args()
    if not 1<=args.batch_size<=48:raise ValueError('At most 48 environments per GPU')
    torch.set_num_threads(2);device='cuda:0'
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    cases=json.loads(Path(args.manifest).read_text())
    cases=[c for c in cases if c['seed']%args.workers==args.worker and
           (args.seeds is None or c['seed'] in args.seeds)]
    record=prepare_scene(default_scene());model=robot_model(device)
    receipt=dict(task=args.task,manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                 cases=len(cases),worker=args.worker,batch_size=args.batch_size,current_asset=record,
                 simulator_started=False)
    (out/f'worker{args.worker}_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    for begin in range(0,len(cases),args.batch_size):
        batch=cases[begin:begin+args.batch_size]
        print('PREPARE',args.task,[c['seed'] for c in batch],flush=True)
        items=[read_case(c,args.task) for c in batch]
        state,env,scene,lever=prepare_batch(items,record,device)
        rows=torch.arange(len(items),device=device)
        actuator=state['arm_actuator'];ids=actuator['arm_joint_ids'][0].long()
        limits=actuator['dof_pos_limits'][0,ids].double()
        end=torch.as_tensor(np.stack([x.end for x in items]),device=device)
        end_q=torch.as_tensor(np.stack([x.end_q for x in items]),device=device)
        closed=torch.as_tensor(np.stack([x.terminal for x in items]),device=device)
        opened=end.new_full((len(items),),-np.pi/3)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        p,q,a,length,valid,guide=plan_endpoint_route(model,scene,lever,state,rows,end,end_q,
            closed,opened,ids,limits,release=args.task=='release',capacity=2048)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        # All host conversions below are outside the planning interval.
        peak=torch.cuda.max_memory_allocated()/1024**2
        metrics=json_value(scene._ee_gradient_last_metrics)
        values={k:json_value(v) for k,v in dict(p=p,q=q,a=a,length=length,valid=valid).items()}
        starts,start_q=previous_ee_target(state,rows)
        for index,item in enumerate(items):
            seed=item.case['seed'];count=values['length'][index]
            row=dict(seed=seed,success=values['valid'][index],length=count,task=args.task,
                batch_seconds=elapsed,batch_size=len(items),peak_gpu_allocated_mb=peak,
                endpoint_source=item.endpoint_source,episode=item.case.get('original_episode'),
                main_evaluations=guide.main_objective_evaluations,
                optimizer={key:(value[index] if isinstance(value,list) and len(value)==len(items) else value)
                           for key,value in metrics.items()})
            if args.task=='release':row['handoff']=json_value(guide.release_phase_samples[index])
            joint_witness=(json_value(guide.inverse_witness[index]) if guide.inverse_witness is not None
                           else np.full((p.shape[1],6),np.nan))
            np.savez_compressed(out/f'seed{seed:03d}.npz',
                p=np.asarray(values['p'][index]),q=np.asarray(values['q'][index]),a=np.asarray(values['a'][index]),
                length=count,valid=row['success'],start=json_value(starts[index]),
                start_q=json_value(start_q[index]),end=item.end,end_q=item.end_q,
                terminal_aperture=item.terminal,joint_witness=joint_witness)
            with (out/f'worker{args.worker}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print('RESULT',args.task,seed,row['success'],count,round(elapsed,2),flush=True)
        del state,env,scene,lever,guide,p,q,a,length,valid
        import gc
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
