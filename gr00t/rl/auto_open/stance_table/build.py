"""Build stance rates with the same complete-grasp qualifier as runtime."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from gr00t.rl.auto_open.tensor_stage_planning import grasp_pitch_orientations
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.auto_open.grasp_adjustment import PITCH_CANDIDATES_DEG, GRASP_CANDIDATE_COUNT
from gr00t.rl.auto_open.target_noise import SemanticTargetNoiseConfig

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
from .input_storage import ARCHIVE as INPUT_ARCHIVE, read_input, load_input
from .result_storage import PENDING as RESULTS, result_exists, load_result, publish_results
CONFIG = dict(heights=np.round(np.arange(.85,1.251,.05),4).tolist(),
              x=np.round(np.arange(.45,1.101,.05),4).tolist(),
              y=np.round(np.arange(-.4,.351,.05),4).tolist(),
              yaw=list(range(-50,51,10)), pitches=list(PITCH_CANDIDATES_DEG),
              pitch_increment_max_deg=math.degrees(SemanticTargetNoiseConfig().pregrasp_pitch_increment_rad), base_height_m=.52,
              position_tolerance_m=PLANNING_POSITION_TOLERANCE_M,
              orientation_tolerance=1e-4, eligibility_rate=.95,
              pose_step_m=.004, pose_step_rad=math.pi/180,
              approach_pose_step_m=.002, approach_pose_step_rad=.03,
              grasp_pose_step_m=.0015, grasp_position_noise=[0,0,0],
              motions=['push','pull'], threshold_population='25 doors per motion',
              criterion='shared EE/aperture route proposals + path IK + grasp_followup_inverse; abstract height datum',
              collisions='none; no handle CAD dependency; concrete contact geometry and scene collision are runtime-only',
              control_dt_s=.02, grasp_capacity=1024, batch_size=128,
              grasp_adjustment='exists a horizontal grasp candidate and pitch; fixed height; no closure or 3D stencil',
              grasp_candidates=GRASP_CANDIDATE_COUNT, sampling_seed=0x5354414E4345)


def fingerprint():
    sources = [p for p in (ROOT/'gr00t/rl/auto_open').glob('*.py')
               if p.stem in ('lifecycle','tensor_stage_planning','joint_grasp_precheck',
                             'joint_grasp','joint_grasp_endpoint','joint_grasp_lever',
                             'pregrasp_reachability','control','geometry','target_noise')]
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
    sources += [HERE/'grasp_qualification.py', ROOT/'gr00t/rl/config/robot/b2z1/b2z1.yaml',
                ROOT/'gr00t/rl/config/rewards/wbmanip/reward_door_open_b2z1.yaml']
    sources += [ROOT/'gr00t/rl/auto_open'/name for name in ('grasp_routes.py','grasp_kinematics.py','grasp_adjustment.py','joint_grasp_scene.py','handle_surfaces.py','gripper_route_geometry.py')]
    sources += [INPUT_ARCHIVE]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources) if p.is_file()}
    body = dict(schema=1, config=CONFIG, hashes=hashes)
    body['fingerprint'] = hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    return body


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64,device='cuda')


def joint_limits():
    # Read the same configured limits and soft factor used by IsaacSim, rather
    # than URDF hard limits (which previously differed from online planning).
    import yaml
    robot=yaml.safe_load((ROOT/'gr00t/rl/config/robot/b2z1/b2z1.yaml').read_text())['robot']
    reward=yaml.safe_load((ROOT/'gr00t/rl/config/rewards/wbmanip/reward_door_open_b2z1.yaml').read_text())
    factor=reward['rewards']['reward_limit']['soft_dof_pos_limit']
    ids=[robot['dof_names'].index('joint'+str(i)) for i in range(1,7)]
    bounds=tensor([[robot['dof_pos_lower_limit_list'][i],robot['dof_pos_upper_limit_list'][i]] for i in ids])
    middle=bounds.mean(-1);half=(bounds[:,1]-bounds[:,0])*.5*factor
    return torch.stack((middle-half,middle+half),-1)


def geometry_families(case,model):
    """Height datum, robot clamp offset, actual pitch family, horizontal draws."""
    from gr00t.rl.auto_open.joint_grasp import rotate
    from gr00t.rl.auto_open.grasp_adjustment import robot_capture_candidates
    # Stable per-reference draws, independent of height, mesh, radius or shape.
    key=str(case.get('asset_id','reference'))+':'+str(case.get('motion','push'))
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little') ^ CONFIG['sampling_seed']
    generator=torch.Generator(device='cpu').manual_seed(seed & 0x7fffffffffffffff)
    draws=torch.rand((CONFIG['grasp_candidates'],3),generator=generator,dtype=torch.float64)
    draws=tensor(draws)
    from .prepare import kinematic_orientation
    horizontal=tensor([kinematic_orientation(case)])
    # As online: one episode increment in [0, configured max], shared by all
    # five nominal pitches; 1.5 degrees is not the pitch search range.
    increment=draws[:1,2]*math.radians(CONFIG['pitch_increment_max_deg'])
    quat,_=grasp_pitch_orientations(horizontal,tensor(CONFIG['pitches']),increment)
    from gr00t.rl.robot_control.motion_math import _quat_conjugate
    free=tensor(case.get('free_axis',[0.,-1.,0.]))
    free_sign=torch.sign(rotate(_quat_conjugate(quat[0,0]),free)[1])
    offsets=robot_capture_candidates(model,draws[:,:2],free_sign)
    target=tensor([[[0.,0.,case['handle_height']]]])
    positions=target-rotate(quat[0][None],offsets[:,None].expand(-1,len(CONFIG['pitches']),-1))
    # Horizontal offsets are expressed in the door frame. Changing insertion
    # depth at pitched orientations must not create independent height draws.
    positions[...,2]=positions[0:1,:,2]
    return dict(position=positions[:1],quat=quat,candidate_positions=positions)


def load_model():
    from gr00t.rl.auto_open.joint_grasp import GripperContactModel
    with load_input('gripper_model.npz') as f:
        model={k:f[k] for k in f.files if not k.endswith('_lengths')}
        for name in ('fixed_parts','moving_parts'):
            model[name]=np.split(model[name],np.cumsum(f[name+'_lengths'])[:-1])
        model['reference_angle']=float(model['reference_angle'])
        return GripperContactModel(**model,device='cuda')


def evaluate(case,height,grid,families,limits,*,diagnostics=None):
    from .grasp_qualification import qualify
    n=len(grid);hs=case['hinge_side']
    yaw=math.pi-hs*np.deg2rad(grid[:,2])
    roots=tensor(np.column_stack((grid[:,0],hs*grid[:,1],(CONFIG['base_height_m']-(np.broadcast_to(height,(n,))-case['handle_height'])),
                                  np.cos(yaw/2),np.zeros((n,2)),np.sin(yaw/2),np.zeros((n,6)))))
    joints=tensor(case['initial_arm']).expand(n,-1)
    accepted=np.zeros(n,dtype=bool);selected=np.full(n,-1,dtype=np.int8)
    for begin in range(0,n,CONFIG['batch_size']):
        result=qualify(case,roots[begin:begin+CONFIG['batch_size']],joints[begin:begin+CONFIG['batch_size']],
            families,limits,dt=CONFIG['control_dt_s'],capacity=CONFIG['grasp_capacity'])
        if diagnostics is not None:
            for key,value in result.items():
                if key not in diagnostics:
                    diagnostics[key]=np.zeros((n,*value.shape[1:]),dtype=value.cpu().numpy().dtype)
                diagnostics[key][begin:begin+len(value)]=value.cpu().numpy()
        good=result['valid'].any(-1)
        accepted[begin:begin+len(good)]=good.cpu().numpy()
        pitch=result['valid'].long().argmax(-1)
        selected[begin:begin+len(good)]=torch.where(good,pitch,-1).cpu().numpy()
    return accepted.copy(),accepted,selected


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--part',type=int,default=0);ap.add_argument('--parts',type=int,default=1)
    ap.add_argument('--limit',type=int);ap.add_argument('--assemble',action='store_true')
    ap.add_argument('--output-dir',type=Path,help='Isolated rebuild directory; published files are untouched')
    ap.add_argument('--grid-limit',type=int,help='Bounded pilot only; partial grids cannot be assembled')
    ap.add_argument('--height-index',type=int,action='append',help='Pilot height indices')
    args=ap.parse_args();torch.set_num_threads(1)
    manifest=fingerprint();output=args.output_dir or RESULTS;output.mkdir(parents=True,exist_ok=True)
    cases=json.loads(read_input('cases.json'))
    # Current orientation selection is re-executed from lifecycle.py using
    # kinematic metadata; cached legacy CAD capture targets are never consumed.
    if args.assemble:
        if args.grid_limit or args.height_index:
            raise ValueError('Partial grids or height selections cannot be assembled')
        assemble(manifest,cases,output_dir=args.output_dir);return
    limits=joint_limits();model=load_model()
    axes=[np.array(CONFIG[k]) for k in ('x','y','yaw')]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
    if args.grid_limit:grid=grid[:args.grid_limit]
    work=list(range(len(cases)))[args.part::args.parts]
    if args.limit:work=work[:args.limit]
    for ci in work:
        began=time.monotonic();case=cases[ci];families=geometry_families(case,model)
        print(json.dumps(dict(event='geometry',case=ci,qualifier='shared_complete_grasp')),flush=True)
        for hi,height in enumerate(CONFIG['heights']):
            if args.height_index and hi not in args.height_index:continue
            path=output/f'case_{ci:02d}_h{hi:02d}.npz'
            if args.grid_limit:path=path.with_name('pilot_'+path.name)
            if (path.is_file() if args.output_dir else result_exists(path.name)):
                with (np.load(path) if args.output_dir else load_result(path.name)) as old:
                    if str(old['fingerprint'])!=manifest['fingerprint']:
                        raise ValueError(f'Stale shard: {path}; use a clean results directory')
                continue
            t=time.monotonic();diagnostics={}
            family,ok,pitch=evaluate(case,height,grid,families,limits,diagnostics=diagnostics)
            temporary=path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,case=ci,height=height,fingerprint=manifest['fingerprint'],
                                family_ok=family,planning_ok=ok,selected_pitch=pitch,grid=grid,**diagnostics)
            temporary.replace(path)
            print(json.dumps(dict(case=ci,motion=case['motion'],height=height,
                family=int(family.sum()),passed=int(ok.sum()),seconds=round(time.monotonic()-t,2),
                elapsed=round(time.monotonic()-began,2))),flush=True)


def assemble(manifest,cases,*,output_dir=None):
    shape=tuple(len(CONFIG[k]) for k in ('x','y','yaw'))
    count=np.zeros((len(CONFIG['heights']),2,*shape),dtype=np.int32)
    population=np.zeros(2,dtype=np.int32)
    for ci,case in enumerate(cases):
        mode=CONFIG['motions'].index(case['motion']);population[mode]+=1
        for hi,h in enumerate(CONFIG['heights']):
            name=f'case_{ci:02d}_h{hi:02d}.npz'
            with (np.load(output_dir/name) if output_dir else load_result(name)) as shard:
                if str(shard['fingerprint'])!=manifest['fingerprint'] or float(shard['height'])!=h or int(shard['case'])!=ci:
                    raise ValueError('Shard provenance mismatch')
                count[hi,mode]+=shard['planning_ok'].reshape(shape)
    if (population!=25).any():raise ValueError(f'Unexpected population: {population}')
    if output_dir is None:publish_results()
    rates=count/population[None,:,None,None,None]
    target=(output_dir if output_dir else HERE.parent)/'stance_distribution.npz';temp=target.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**{k:np.array(CONFIG[k]) for k in ('heights','motions','x','y','yaw')},
                        rates=rates,passed=count,population=population,provenance=json.dumps(manifest,sort_keys=True))
    temp.replace(target)
    manifest['table_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(population=population.tolist(),eligible=(rates>=.95).sum((2,3,4)).tolist(),sha256=manifest['table_sha256'])),flush=True)


if __name__=='__main__':main()
