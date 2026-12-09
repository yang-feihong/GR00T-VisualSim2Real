"""Small physical in-hand randomization trial using the deployed robot and gripper control.

Fixed robot base isolates initialization. Objects are supported only while being
put into the open hand; support is removed before the free-hold acceptance window.
"""
import argparse
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(90, repeat=True)
import json
import hashlib
import os
import sys
import traceback
def fail_fast(kind, value, tb):
    traceback.print_exception(kind, value, tb)
    sys.stderr.flush()
    os._exit(1)
sys.excepthook = fail_fast
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--trials', type=int, default=8)
parser.add_argument('--seed-offset', type=int, default=0)
parser.add_argument('--seed-stride', type=int)
parser.add_argument('--attempt', type=int, default=0)
parser.add_argument('--assets', nargs='+')
parser.add_argument('--asset-specs', type=Path,
                    help='Explicit native/variant rows; keeps source identity and geometry provenance.')
parser.add_argument('--directions', nargs='+', type=int, choices=range(6),
                    help='Cycle intrinsic entry directions across trials; unavailable requests stay failed.')
parser.add_argument('--random-trials', type=int, default=0,
                    help='With --directions, run this many normal random trials before direction coverage.')
parser.add_argument('--frame-stride', type=int, default=5,
                    help='Control ticks between saved opposing-view frames; raw physics trace is unchanged.')
parser.add_argument('--seconds', type=float, default=4.)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.frame_stride < 1 or not 0 <= args.random_trials <= args.trials:
    parser.error('frame-stride must be positive and random-trials must be within trials')
if args.asset_specs and args.assets:
    parser.error('Use either asset-specs or assets')
launcher = AppLauncher(args)

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from pxr import UsdGeom
from PIL import Image, ImageDraw, ImageFont

from legged_gym.envs.manip_loco.b2z1_config import B2Z1IsaacLabCfg
from legged_gym.envs.manip_loco.gripper_control import advance_gripper_actuator_targets
from gr00t.rl.pick.environment import _spawn_object
from gr00t.rl.pick.assets import read_asset_metadata, ASSET_ROOT
from gr00t.rl.pick.asset_library import target_asset_eligible
from gr00t.rl.pick.task_config import FRONT_PRESET
from gr00t.rl.pick.retention import make_target_contact_sensor, TargetContactMonitor
from gr00t.rl.pick.held_initialization import sample_object_in_hand, InHandSupport
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.robot_control.motion_math import _quat_multiply, _quat_conjugate
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.acceptance import TensorStabilityWindow

DEFAULT_NAMES=['056_tennis_ball','014_lemon','gso_5_HTP','photo_base_large_box_black','photo_base_u_arch_black']
LABEL_BY_NAME=dict(zip(DEFAULT_NAMES,['Tennis ball','Lemon','Medicine bottle','Long block','U-shaped block']))
specs = json.loads(args.asset_specs.read_text()) if args.asset_specs else None
NAMES=[s['source_asset'] for s in specs] if specs else args.assets or DEFAULT_NAMES
ROW_IDS=[s['row_id'] for s in specs] if specs else NAMES
assert len(set(ROW_IDS)) == len(ROW_IDS), 'Each physical row needs a unique recording identity'
LABELS=[LABEL_BY_NAME.get(name,name) for name in NAMES]
assets=[read_asset_metadata(s['asset_directory']) for s in specs] if specs else [read_asset_metadata(ASSET_ROOT/name) for name in NAMES]
assert all(target_asset_eligible(a) for a in assets)
args.output.mkdir(parents=True, exist_ok=True)
num=len(assets); device=args.device; dt=.005; control_dt=.02
total_ticks=round(args.seconds/control_dt)
assert total_ticks>=100
sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(device=device,dt=dt,render_interval=4,
    physx=sim_utils.PhysxCfg(solver_type=1,min_position_iteration_count=16,max_position_iteration_count=32)))
stage=sim.get_initial_stage()
for row in range(num):
    UsdGeom.Xform.Define(stage,f'/World/envs/env_{row}')
robot_cfg=B2Z1IsaacLabCfg().robot.copy()
robot_cfg.spawn.articulation_props.fix_root_link=True
robot_cfg.spawn.rigid_props.disable_gravity=True
robot_cfg.spawn.collision_props.contact_offset=.002
robot_cfg.init_state.joint_pos.update({'joint1':FRONT_PRESET[0],'joint2':FRONT_PRESET[1],
    'joint3':FRONT_PRESET[2],'joint4':FRONT_PRESET[3],'joint5':FRONT_PRESET[4],'joint6':FRONT_PRESET[5],
    'jointGripper':-np.pi/3})
print('SPAWN robot',flush=True)
robot=Articulation(robot_cfg)
print('SPAWN objects',flush=True)
episodes=[dict(asset=a) for a in assets]
obj=_spawn_object(episodes,'PickObject')
light=sim_utils.DomeLightCfg(intensity=2500., color=(.9,.93,1.))
light.func('/World/Light',light)
ground=sim_utils.CuboidCfg(size=(40.,10.,.05),collision_props=sim_utils.CollisionPropertiesCfg(),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.15,.17,.21)))
ground.func('/World/Ground',ground,translation=(6.,0.,-.05))
filters={i:[f'/World/envs/env_{i}/Robot/link06',f'/World/envs/env_{i}/Robot/gripperMover'] for i in range(num)}
contact=make_target_contact_sensor(stage,filters=filters,device=device)
jaw_sensors=[ContactSensor(ContactSensorCfg(prim_path=f'/World/envs/env_.*/Robot/{name}',
    update_period=0.,filter_prim_paths_expr=['/World/envs/env_.*/PickObject'],max_contact_data_count_per_prim=128))
    for name in ('link06','gripperMover')]
camera=Camera(CameraCfg(prim_path='/World/envs/env_.*/Camera',update_period=0.,height=320,width=400,
    data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=24.,horizontal_aperture=20.955,
        clipping_range=(.01,20.))))
camera_back=Camera(CameraCfg(prim_path='/World/envs/env_.*/CameraBack',update_period=0.,height=320,width=400,
    data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=24.,horizontal_aperture=20.955,clipping_range=(.01,20.))))
print('SIM reset',flush=True)
sim.reset()
print('SIM ready',flush=True)
robot.update(dt); obj.update(dt)
monitor=TargetContactMonitor(contact,dt)
arm_ids=[robot.joint_names.index(f'joint{i}') for i in range(1,7)]
grip_id=robot.joint_names.index('jointGripper')
ee_id=robot.body_names.index('gripper_link')
roots=robot.data.default_root_state.clone(); roots[:,0]=torch.arange(num,device=device)*3.; roots[:,2]=.75
robot.write_root_state_to_sim(roots)
positions=robot.data.default_joint_pos.clone();positions[:,arm_ids]=positions.new_tensor(FRONT_PRESET); positions[:,grip_id]=-np.pi/3
robot.write_joint_state_to_sim(positions,torch.zeros_like(positions));robot.set_joint_position_target(positions)
robot.write_data_to_sim()
# Initialize the genuine articulation's measured link frames before placing objects.
for _ in range(12):
    sim.step(render=False);robot.update(dt)
center=robot.data.body_pos_w[:,ee_id]+_quat_rotate(robot.data.body_quat_w[:,ee_id],positions.new_tensor([.09,0,.025]))
eye=center+_quat_rotate(robot.data.body_quat_w[:,ee_id],positions.new_tensor([.13,-.37,.23]))
camera.set_world_poses_from_view(eye,center)
camera_back.set_world_poses_from_view(center+_quat_rotate(robot.data.body_quat_w[:,ee_id],positions.new_tensor([.13,.37,.23])),center)
for _ in range(8):sim.render()
camera.update(control_dt,force_recompute=True)
camera_back.update(control_dt,force_recompute=True)
font_path='/job/font.ttc'
try:
    font=ImageFont.truetype(font_path,16)
except OSError:
    font=ImageFont.load_default()
all_results=[]; traces=[]
source_paths = [Path(__file__), Path(__file__).parents[1]/'pick'/'held_initialization.py']
source_hashes = {}
for source_path in source_paths:
    contents = source_path.read_bytes()
    source_hashes[source_path.name] = hashlib.sha256(contents).hexdigest()
    (args.output/source_path.name).write_bytes(contents)
(args.output/'metadata.json').write_text(json.dumps(dict(body_names=robot.body_names, joint_names=robot.joint_names, total_ticks=total_ticks, control_dt=control_dt, frame_stride=args.frame_stride, source_hashes=source_hashes, rows=[dict(row_id=ROW_IDS[i],source_asset=NAMES[i],asset=assets[i],spec=specs[i] if specs else None) for i in range(num)])))

def request(row, trial):
    spec = specs[row] if specs else {}
    seed = spec.get('seed_offset', args.seed_offset+row) + trial*(args.seed_stride or num)
    attempt = spec.get('attempt', args.attempt)
    direction = (args.directions[(trial-args.random_trials) % len(args.directions)]
                 if args.directions and trial >= args.random_trials else None)
    return seed, attempt, spec.get('direction', direction)

for trial in range(args.trials):
    sampled=[]
    for row in range(num):
        try:
            seed, attempt, direction = request(row, trial)
            sampled.append(sample_object_in_hand(seed, attempt, asset=assets[row], device=device, direction=direction))
        except NoValidInitialScene as error:
            # Preserve a failed request in the denominator; do not offer it or
            # silently replace it with another seed/object.
            sampled.append(dict(position=[.5,0.,0.],quaternion_wxyz=[1.,0.,0.,0.],
                open_hand_clearance_verified=False,presentation_error=str(error)))
    offered=torch.tensor(['presentation_error' not in p for p in sampled],device=device)

    local_pos=[p['position'] for p in sampled];local_q=[p['quaternion_wxyz'] for p in sampled]
    support=InHandSupport([dict(held_pose=dict(object_in_ee=p)) for p in sampled],device,dt=control_dt)
    support.released[~offered]=True
    relpos=positions.new_tensor(local_pos);relq=positions.new_tensor(local_q)
    positions[:,grip_id]=-np.pi/3
    robot.write_joint_state_to_sim(positions,torch.zeros_like(positions))
    robot.set_joint_position_target(positions)
    robot.write_data_to_sim();robot.reset();obj.reset();contact.reset()
    for s in jaw_sensors:s.reset()
    targets=positions[:,grip_id:grip_id+1].clone()
    hold_active=torch.zeros(num,device=device,dtype=torch.bool)
    released=torch.zeros_like(hold_active);release_tick=torch.full((num,),-1,device=device,dtype=torch.long)
    streak=torch.zeros(num,device=device,dtype=torch.long)
    stable_window=TensorStabilityWindow(num,device,window_size=15,max_position_span_m=.005,max_orientation_span_rad=.06)
    rows=torch.arange(num,device=device)
    frames=[];saved=[];history=[]
    stable=torch.zeros(num,device=device,dtype=torch.bool)
    for tick in range(total_ticks):
        ee=robot.data.body_pos_w[:,ee_id];eq=robot.data.body_quat_w[:,ee_id]
        support.place(obj,dict(object_state=obj.data.root_state_w,ee_pos=ee,ee_orn=eq,gripper_position=robot.data.joint_pos[:,grip_id:grip_id+1]),torch.ones(num,device=device,dtype=torch.bool))
        forces=torch.stack([s.data.force_matrix_w[:,0].norm(dim=-1).sum(-1) for s in jaw_sensors],-1)
        if tick>=10:
            targets,hold_active=advance_gripper_actuator_targets(torch.zeros_like(targets),
                robot.data.joint_pos[:,grip_id:grip_id+1],targets,hold_active,forces,dt=control_dt,
                **support.gripper_options())
        commands=positions.clone();commands[:,grip_id]=targets[:,0]
        robot.set_joint_position_target(commands);robot.write_data_to_sim()
        was_released=support.released.clone()
        step_depth=torch.zeros(num,device=device)
        for substep in range(4):
            support.apply(obj)
            support.limit_motion(obj)
            obj.write_data_to_sim()
            sim.step(render=False);robot.update(dt);obj.update(dt);contact.update(dt)
            for s in jaw_sensors:s.update(dt)
            step_depth=torch.maximum(step_depth,monitor.read()['object_gripper_penetration_m'])
        live=monitor.read()
        live['object_gripper_penetration_m']=step_depth
        # Depth is recorded for inspection; transient solver overlap is not a latched failure.
        ee=robot.data.body_pos_w[:,ee_id];eq=robot.data.body_quat_w[:,ee_id]
        actual=obj.data.root_state_w.clone()
        local=_quat_rotate(_quat_conjugate(eq),actual[:,:3]-ee)
        localrot=_quat_multiply(_quat_conjugate(eq),actual[:,3:7])
        stable,_,_=stable_window.update(dict(ee_pos=local,ee_orn=localrot),rows)
        # Match production admission: observe the completed physics step and
        # its new stability feedback, rather than unloading from stale feedback.
        if tick>=15:
            support.observe(dict(object_finger_forces=torch.stack([s.data.force_matrix_w[:,0].sum(1) for s in jaw_sensors],1), object_stable=stable),
                torch.ones(num,device=device,dtype=torch.bool))
        released=support.released
        newly=released & ~was_released
        release_tick[newly]=tick
        retained=live['object_gripper_contact']&((actual[:,:3]-ee).norm(dim=-1)<.25)
        qualified=released&stable&retained&(support.support_fraction==0)
        streak=torch.where(qualified,streak+1,0)
        history.append(dict(tick=tick,forces=forces.cpu().tolist(),released=released.cpu().tolist(),
            support_fraction=support.support_fraction.cpu().tolist(),
            assistance_force_w=support.applied_force_w.cpu().tolist(),
            assistance_torque_w=support.applied_torque_w.cpu().tolist(),
            handoff_restarts=support.handoff_restarts.cpu().tolist(),
            grip_force_threshold=support.grip_force_threshold.cpu().tolist(),
            penetration_m=live['object_gripper_penetration_m'].cpu().tolist(),
            contact=live['object_gripper_contact'].cpu().tolist(),streak=streak.cpu().tolist(),
            object_state=actual.cpu().tolist(),joint_positions=robot.data.joint_pos.cpu().tolist(),
            contact_positions_w=contact.data.contact_pos_w.cpu().tolist(),
            body_states=robot.data.body_state_w.cpu().tolist()))
        if tick%args.frame_stride==0 or tick in (90,total_ticks-1):
            sim.render();camera.update(control_dt,force_recompute=True)
            camera_back.update(control_dt,force_recompute=True)
            rgbs=np.concatenate((camera.data.output['rgb'][...,:3].cpu().numpy(),camera_back.data.output['rgb'][...,:3].cpu().numpy()),axis=2)
            panel=Image.new('RGB',(800,360*num),(23,27,34))
            for row in range(num):
                panel.paste(Image.fromarray(rgbs[row]),(0,360*row+40))
                d=ImageDraw.Draw(panel)
                status='NO SUPPORTED PRESENTATION' if not offered[row] else 'supported / closing' if not released[row] else 'free hold' if retained[row] else 'DROPPED'
                d.text((8,360*row+4),f'{LABELS[row]} | trial {trial+1}',font=font,fill='white')
                d.text((8,360*row+23),f'{tick*.02:.1f}s {status} | depth {step_depth[row]*1000:.2f} mm | front / back',font=font,fill=(100,230,160) if qualified[row] else (240,190,100))
            frames.append(np.asarray(panel))
            if tick in (0,90,total_ticks-1):saved.append((tick,rgbs.copy()))
    support.restore_motion_limits()
    accepted=(streak>=50).cpu().tolist()
    for row,a in enumerate(assets):
        seed, attempt, direction = request(row, trial)
        result=dict(asset=NAMES[row],row=row,row_id=ROW_IDS[row],label=LABELS[row],trial=trial,seed=seed,attempt=attempt,
            asset_configuration=dict(usd_path=a['usd_path'],size_m=a['size_m'],mass_kg=a['mass_kg'],variant_id=a.get('variant_id'),randomization=a.get('randomization')),
            requested_direction=direction,
            presentation_metadata={key: sampled[row].get(key) for key in (
                'entry_axis', 'entry_sign', 'direction_id', 'direction_group',
                'closing_axis', 'closing_sign', 'transverse_section', 'transverse_coordinate_m',
                'material_coordinates_normalized', 'depth_fraction', 'contact_anchor_in_ee',
                'admitted_directions', 'admitted_direction_groups', 'geometry_direction_groups')},
            initial_object_in_ee=dict(position=local_pos[row],quaternion_wxyz=local_q[row]),
            presentation_adjustment=sampled[row].get('presentation_adjustment',0),
            initialization_method=sampled[row].get('initialization_method'),
            grasp_anchor_in_object=sampled[row].get('grasp_anchor_in_object'),
            offered_to_gripper=bool(offered[row]),
            handoff_restarts=int(support.handoff_restarts[row]),
            presentation_error=sampled[row].get('presentation_error'),
            assistance_removed=bool(released[row]) and float(support.support_fraction[row])==0,
            failure_reason='presentation_unavailable' if not offered[row] else None if accepted[row] else 'not_gripped' if not bool(released[row]) else 'free_hold_failed',
            accepted=accepted[row],open_hand_clearance_verified=sampled[row]['open_hand_clearance_verified'],
            max_penetration_m=max(h['penetration_m'][row] for h in history),
            final_penetration_m=history[-1]['penetration_m'][row],
            last_second_max_penetration_m=max(h['penetration_m'][row] for h in history[-50:]),held_streak=int(streak[row]),release_tick=int(release_tick[row]),
            final_object_in_ee=local[row].cpu().tolist())
        all_results.append(result)
    np.savez_compressed(args.output/f'trial_{trial:02d}_frames.npz',frames=np.stack(frames))
    (args.output/f'trial_{trial:02d}_frame_ticks.json').write_text(json.dumps([h['tick'] for h in history if h['tick']%args.frame_stride==0 or h['tick'] in (90,total_ticks-1)]))
    (args.output/f'trial_{trial:02d}_trace.json').write_text(json.dumps(history))
    for tick,rgbs in saved:
        for row in range(num):Image.fromarray(rgbs[row]).save(args.output/f'{ROW_IDS[row]}_trial{trial:02d}_tick{tick:03d}.png')
    (args.output/'results.json').write_text(json.dumps(all_results,indent=2))
    print('TRIAL',trial,accepted,streak.tolist(),flush=True)
print('DONE',args.output,flush=True)
import sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
