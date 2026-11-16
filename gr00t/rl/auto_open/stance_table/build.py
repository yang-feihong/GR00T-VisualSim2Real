"""Build the full height/motion/x/y/yaw IK distribution, without a simulator."""
import argparse
import hashlib
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch
from gr00t.rl.auto_open.tensor_stage_planning import pregrasp_pitch_constants
from gr00t.rl.auto_open.joint_grasp_precheck import grasp_followup_pose_family
from gr00t.rl.robot_control.pose_planning import solve_pose_targets, PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
from gr00t.rl.robot_control.planning_geometry import _slerp

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
from .input_storage import ARCHIVE as INPUT_ARCHIVE, read_input, load_input
from .result_storage import PENDING as RESULTS, result_exists, load_result, publish_results
CONFIG = dict(heights=np.round(np.arange(.85,1.251,.05),4).tolist(),
              x=np.round(np.arange(.45,1.101,.05),4).tolist(),
              y=np.round(np.arange(-.4,.351,.05),4).tolist(),
              yaw=list(range(-50,51,10)), pitches=[0,5,10,15,20],
              pitch_increment_deg=1.5, base_height_m=.52,
              position_tolerance_m=PLANNING_POSITION_TOLERANCE_M,
              orientation_tolerance=1e-4, eligibility_rate=.95,
              pose_step_m=.004, pose_step_rad=math.pi/180,
              approach_pose_step_m=.002, approach_pose_step_rad=.03,
              grasp_pose_step_m=.0015, grasp_position_noise=[0,0,0],
              motions=['push','pull'], threshold_population='25 doors per motion',
              criterion='current pregrasp + CAD endpoints + direct insertion + press/turn/return IK + direct pregrasp approach IK',
              collisions='no room, base, arm, or path collision checks; CAD endpoint panel/palm clearances retained')


def fingerprint():
    sources = [p for p in (ROOT/'gr00t/rl/auto_open').glob('*.py')
               if p.stem in ('lifecycle','tensor_stage_planning','joint_grasp_precheck',
                             'joint_grasp','joint_grasp_endpoint','joint_grasp_lever',
                             'pregrasp_reachability','control','geometry')]
    sources += [HERE/name for name in ('__init__.py','build.py','prepare.py','validation.py','result_storage.py','input_storage.py')]
    sources += [ROOT/'gr00t/rl/utils/b2z1_asset.py']
    sources += list((ROOT/'gr00t/rl/data/robots/b2z1_lab30').rglob('*.usd'))
    sources += [ROOT/'gr00t/rl/third_party/visual_wholebody_lowlevel/legged_gym/utils/ee_steady_inverse_kernel.py']
    sources += [ROOT/'gr00t/rl/pick/root_clearance.py', ROOT/'gr00t/rl/robot_control/motion_math.py',
                ROOT/'gr00t/rl/robot_control/geometry.py',ROOT/'gr00t/rl/robot_control/triangle_collision.py',
                ROOT/'gr00t/rl/robot_control/scene_collision.py']
    sources += [ROOT/'gr00t/rl/robot_control'/name for name in (
        'pose_planning.py','kinematics.py','planning_geometry.py','precision.py')]
    sources += [ROOT/'gr00t/rl/third_party/visual_wholebody_lowlevel/legged_gym/utils/ee_steady_inverse_gpu.py',
                ROOT/'gr00t/rl/third_party/visual_wholebody_lowlevel/resources/robots/b2z1/urdf/b2z1.urdf']
    sources += [ROOT/'gr00t/rl/pick'/name for name in (
        'batched_geometry.py','scene_object_geometry.py','scene_geometry.py','surface_worklist.py')]
    sources += [INPUT_ARCHIVE]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources) if p.is_file()}
    body = dict(schema=1, config=CONFIG, hashes=hashes)
    body['fingerprint'] = hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    return body


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64,device='cuda')


def joint_limits():
    urdf=ET.parse(ROOT/'gr00t/rl/third_party/visual_wholebody_lowlevel/resources/robots/b2z1/urdf/b2z1.urdf')
    return tensor([[float(urdf.find(f"joint[@name='joint{i}']/limit").get(k))
                    for k in ('lower','upper')] for i in range(1,7)])


def solve(p,q,roots,joints,limits):
    r=solve_pose_targets(p,q,base_position_world=roots[:,:3],
                         base_orientation_world_xyzw=roots[:,[4,5,6,3]],
                         initial_arm_joint_positions=joints,joint_limits=limits)
    pe=r.position_error.norm(dim=-1);qe=r.orientation_error.norm(dim=-1)
    return torch.isfinite(pe)&torch.isfinite(qe)&(pe<=CONFIG['position_tolerance_m'])&(qe<=1e-4),r


def check_shared(p,q,roots,joints,limits,active):
    """Bounded exact sample checks; stop solving rejected standing poses."""
    good=active.clone()
    probes=torch.linspace(0,len(p)-1,min(12,len(p)),device='cuda').round().long().unique()
    remaining=torch.ones(len(p),device='cuda',dtype=torch.bool);remaining[probes]=False
    groups=[probes]+list(torch.where(remaining)[0].split(32))
    for samples in groups:
        ix=torch.where(good)[0]
        if not len(ix):break
        count=len(samples)
        for ids in ix.split(max(1,32768//count)):
            n=len(ids)
            ok,_=solve(p[samples].expand(n,-1,-1).reshape(-1,3),
                       q[samples].expand(n,-1,-1).reshape(-1,4),
                       roots[ids,None].expand(-1,count,-1).reshape(-1,13),
                       joints[ids,None].expand(-1,count,-1).reshape(-1,6),limits)
            good[ids]=ok.reshape(n,count).all(-1)
    return good


def direct_path(p0,q0,p1,q1,step,angle_step):
    angle=2*torch.acos((q0*q1).sum().abs().clamp(0,1))
    length=max(1,int(torch.ceil((p1-p0).norm()/step)),int(torch.ceil(angle/angle_step)))
    fraction=torch.linspace(0,1,length+1,device='cuda',dtype=p0.dtype)
    return p0+fraction[:,None]*(p1-p0),_slerp(q0.expand(length+1,-1),q1.expand(length+1,-1),fraction)


def geometry_families(case,model):
    """Current runtime CAD solver, once per door/pitch, independent of stance."""
    from gr00t.rl.auto_open.joint_grasp_endpoint import solve_grasp_endpoints
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces,sample_triangles
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    cad=load_input(case['cad'])
    center=tensor([[0,0,case['handle_height']]])
    radius=tensor([case['radius']]);half=tensor([case['half_length']])
    free=tensor([case['cache']['handle_free_axis_world']])
    state=dict(door_body_state_w=tensor([[[0,0,0,1,0,0,0],[0,0,0,1,0,0,0]]]))
    lever=LeverSurfaces([sample_triangles(cad['lever'])],0,center,free,half,radius,'cuda')
    lever.set_root_target_surfaces([cad['lever']]);lever.update(state)
    scene=GraspScene.__new__(GraspScene);scene.room=None;scene.box_groups=[]
    scene.mesh_groups=[(1,MeshSceneCollision([TriangleCollision(cad['panel'],'cuda')],
                       torch.zeros(1,device='cuda',dtype=torch.long),tensor([[0,0,0]]),tensor([[1,0,0,0]])))]
    scene.update(state)
    cache={k:tensor(v)[None] for k,v in case['cache'].items()}
    cache['pregrasp_pitch_increment_rad']=tensor([math.radians(CONFIG['pitch_increment_deg'])])
    cache['grasp_position_noise']=tensor([[0,0,0]])
    vals=pregrasp_pitch_constants(cache,tensor(CONFIG['pitches']))
    families=[]
    for pitch in range(5):
        start=vals['position'][0,pitch];sq=vals['quat'][0,pitch]
        p,q,angle,eligible,*_=solve_grasp_endpoints(model,scene,lever,torch.zeros(1,device='cuda',dtype=torch.long),
            center,sq[None],free,half,radius,tensor([-math.pi/3]),tensor([0]),tensor([[1,0,0]]),1)
        bank=[]
        for end in torch.where(eligible[0])[0].tolist():
            pp,qq=direct_path(start,sq,p[0,end],q[0,end],CONFIG['grasp_pose_step_m'],math.pi/180)
            fp,fq,_=grasp_followup_pose_family(p[:,end],q[:,end],tensor([case['axle']]),
                tensor([case['press_axis']]),tensor([case['hinge']]),tensor([case['hinge_angle']]),tensor([0]),tensor([math.pi/4]))
            bank.append((torch.cat((pp,fp)),torch.cat((qq,fq))))
        families.append((start,sq,bank))
    return families


def load_model():
    from gr00t.rl.auto_open.joint_grasp import GripperContactModel
    with load_input('gripper_model.npz') as f:
        model={k:f[k] for k in f.files if not k.endswith('_lengths')}
        for name in ('fixed_parts','moving_parts'):
            model[name]=np.split(model[name],np.cumsum(f[name+'_lengths'])[:-1])
        model['reference_angle']=float(model['reference_angle'])
        return GripperContactModel(**model,device='cuda')


def evaluate(case,height,grid,families,limits):
    n=len(grid);hs=case['hinge_side']
    yaw=math.pi-hs*np.deg2rad(grid[:,2])
    roots=tensor(np.column_stack((grid[:,0],hs*grid[:,1],(.52-(np.broadcast_to(height,(n,))-case['handle_height'])),
                                  np.cos(yaw/2),np.zeros((n,2)),np.sin(yaw/2),np.zeros((n,6)))))
    joints=tensor(case['initial_arm']).expand(n,-1)
    accepted=torch.zeros(n,device='cuda',dtype=torch.bool)
    selected=torch.full((n,),-1,device='cuda',dtype=torch.int8)
    for pitch,(start,sq,bank) in enumerate(families):
        ids=torch.where(~accepted)[0]
        if not len(ids):break
        if not bank:continue
        ok,result=solve(start.expand(len(ids),-1),sq.expand(len(ids),-1),roots[ids],joints[ids],limits)
        pre_joints=joints.clone();pre_joints[ids]=result.arm_joint_positions
        pending=torch.zeros_like(accepted);pending[ids]=ok
        for p,q in bank:
            good=check_shared(p,q,roots,pre_joints,limits,pending)
            accepted|=good;selected[good]=pitch;pending&=~good
            if not pending.any():break
    family_ok=accepted.clone()
    # Ideal direct pregrasp approach from fixed initial arm FK. Runtime obstacle
    # detours and approach arm retraction remain scene-specific online work.
    ids=torch.where(accepted)[0]
    if len(ids):
        current,rot,_=b2z1_gripper_pose_and_jacobian(roots[ids,:3],roots[ids][:,[4,5,6,3]],joints[ids])
        cq=_matrix_to_quaternion_wxyz(rot)
        target=torch.stack([entry[0] for entry in families])[selected[ids].long()]
        tq=torch.stack([entry[1] for entry in families])[selected[ids].long()]
        angle=2*torch.acos((cq*tq).sum(-1).abs().clamp(0,1))
        length=torch.maximum(torch.ceil((target-current).norm(dim=-1)/.002),torch.ceil(angle/.03)).long().clamp_min(1)
        good=torch.ones(len(ids),device='cuda',dtype=torch.bool)
        for st in range(0,int(length.max())+1,32):
            samples=torch.arange(st,st+32,device='cuda')
            ii,kk=torch.where((samples[None]<=length[:,None])&good[:,None])
            if not len(ii):continue
            t=samples[kk]/length[ii]
            pp=current[ii]+t[:,None]*(target[ii]-current[ii])
            qq=_slerp(cq[ii],tq[ii],t)
            ok,_=solve(pp,qq,roots[ids[ii]],joints[ids[ii]],limits)
            good[ii[~ok]]=False
        accepted[ids]=good
    return family_ok.cpu().numpy(),accepted.cpu().numpy(),selected.cpu().numpy()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--part',type=int,default=0);ap.add_argument('--parts',type=int,default=1)
    ap.add_argument('--limit',type=int);ap.add_argument('--assemble',action='store_true')
    args=ap.parse_args();torch.set_num_threads(1)
    manifest=fingerprint();RESULTS.mkdir(exist_ok=True)
    cases=json.loads(read_input('cases.json'))
    preparation=json.loads(read_input('preparation.json'))
    lifecycle_hash=manifest['hashes']['gr00t/rl/auto_open/lifecycle.py']
    if preparation['lifecycle_sha256']!=lifecycle_hash:
        raise ValueError('Reset geometry changed; regenerate canonical inputs before scanning')
    if args.assemble:
        assemble(manifest,cases);return
    limits=joint_limits();model=load_model()
    axes=[np.array(CONFIG[k]) for k in ('x','y','yaw')]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
    work=list(range(len(cases)))[args.part::args.parts]
    if args.limit:work=work[:args.limit]
    for ci in work:
        began=time.monotonic();case=cases[ci];families=geometry_families(case,model)
        print(json.dumps(dict(event='geometry',case=ci,candidates=[len(x[2]) for x in families])),flush=True)
        for hi,height in enumerate(CONFIG['heights']):
            path=RESULTS/f'case_{ci:02d}_h{hi:02d}.npz'
            if result_exists(path.name):
                with load_result(path.name) as old:
                    if str(old['fingerprint'])!=manifest['fingerprint']:
                        raise ValueError(f'Stale shard: {path}; use a clean results directory')
                continue
            t=time.monotonic();family,ok,pitch=evaluate(case,height,grid,families,limits)
            temporary=path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,case=ci,height=height,fingerprint=manifest['fingerprint'],
                                family_ok=family,planning_ok=ok,selected_pitch=pitch)
            temporary.replace(path)
            print(json.dumps(dict(case=ci,motion=case['motion'],height=height,
                family=int(family.sum()),passed=int(ok.sum()),seconds=round(time.monotonic()-t,2),
                elapsed=round(time.monotonic()-began,2))),flush=True)


def assemble(manifest,cases):
    shape=tuple(len(CONFIG[k]) for k in ('x','y','yaw'))
    count=np.zeros((len(CONFIG['heights']),2,*shape),dtype=np.int32)
    population=np.zeros(2,dtype=np.int32)
    for ci,case in enumerate(cases):
        mode=CONFIG['motions'].index(case['motion']);population[mode]+=1
        for hi,h in enumerate(CONFIG['heights']):
            with load_result(f'case_{ci:02d}_h{hi:02d}.npz') as shard:
                if str(shard['fingerprint'])!=manifest['fingerprint'] or float(shard['height'])!=h or int(shard['case'])!=ci:
                    raise ValueError('Shard provenance mismatch')
                count[hi,mode]+=shard['planning_ok'].reshape(shape)
    if (population!=25).any():raise ValueError(f'Unexpected population: {population}')
    publish_results()
    rates=count/population[None,:,None,None,None]
    target=HERE.parent/'stance_distribution.npz';temp=target.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**{k:np.array(CONFIG[k]) for k in ('heights','motions','x','y','yaw')},
                        rates=rates,passed=count,population=population,provenance=json.dumps(manifest,sort_keys=True))
    temp.replace(target)
    manifest['table_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    (HERE.parent/'stance_distribution.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(population=population.tolist(),eligible=(rates>=.95).sum((2,3,4)).tolist(),sha256=manifest['table_sha256'])),flush=True)


if __name__=='__main__':main()
