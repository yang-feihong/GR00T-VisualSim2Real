"""Spawn predicates use initialization clearance, one FK, and only coarse survivors."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick import spawn_collision as sc
from gr00t.rl.pick.randomization import PickRandomizationConfig, initial_arm_joints
from gr00t.rl.scene.scene_geometry import SceneGeometry

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def setup(request, monkeypatch):
    device = request.param
    calls = []
    def local_boxes(joints):
        calls.append(joints.clone())
        return (joints.new_zeros(len(joints), 1, 3),
                torch.eye(3, device=device)[None, None].expand(len(joints), 1, 3, 3))
    model = SimpleNamespace(local_boxes=local_boxes,
                            half=torch.tensor([[.1, .1, .1]], device=device),
                            nonfoot=torch.tensor([True], device=device))
    monkeypatch.setattr(sc, 'robot_defaults', lambda dev: (
        model, torch.zeros(7, device=device), list(range(6)), 6))
    points = torch.tensor([[0.,-2.,0.], [0.,2.,0.], [0.,0.,2.]], device=device)
    room = SceneGeometry(points, torch.tensor([[0,1,2]], device=device), device,
                         labels=torch.tensor([5], device=device))
    checker = sc.SpawnCollision(room, [101,102], PickRandomizationConfig())
    return device, checker, calls, room


def test_coarse_survivors_only_room_and_target_fallback(setup):
    device, checker, calls, room = setup
    def tensor(x):return torch.tensor(x, device=device, dtype=torch.float32)
    candidates=[]
    for _ in range(2):
        candidates.append(dict(base_xy=tensor([[0.,0.],[1.,0.],[2.,0.],[0.,0.]]),
                               base_yaw=tensor([0.,0.,0.,0.]),
                               object_position=tensor([[5.,0.,.55],[5.,0.,.55],
                                                       [2.,0.,.55],[5.,0.,.55]]),
                               object_yaw=tensor([0.,0.,0.,0.]),
                               checks={'valid':torch.tensor([1,1,1,0],device=device,dtype=torch.bool)}))
    observed=[];original=checker.room_clear
    def clear(owners, poses, **kwargs):
        observed.extend(poses[:,0].tolist());return original(owners,poses,**kwargs)
    checker.room_clear=clear
    assets=[{'size_m':[.05,.05,.05]}]*2
    checker.filter_candidates(candidates,assets)
    assert all(r['checks']['valid'].tolist()==[False,True,False,False] for r in candidates)
    assert len(observed)==6 and len(calls)==1
    assert checker.checker.obstacles.geometries[0].mesh is room.mesh


def test_spawn_margin_rejects_near_wall_and_object_geometry_is_cached(setup):
    device,checker,_,_=setup
    owners=torch.tensor([0,0],device=device)
    poses=torch.tensor([[.105,0.,0.],[.12,0.,0.]],device=device)
    # Raw robot extends 10cm; shared initialization adds 10mm horizontal clearance.
    assert checker.room_clear(owners,poses).tolist()==[False,True]
    torch.testing.assert_close(sc.initialization_margin(poses), poses.new_tensor([.01,.01,.005]))
    corners=checker.corners(owners,torch.tensor([[1.,0.,0.],[1.,0.,0.]],device=device))
    asset={'size_m':[.05,.05,.05]}
    positions=torch.tensor([[1.,0.,.55],[5.,0.,.55]],device=device)
    yaw=torch.zeros(2,device=device)
    assert checker.object_clear(corners,asset,positions,yaw).tolist()==[False,True]
    query=next(iter(checker.assets.values()))['query']
    checker.object_clear(corners,asset,positions,yaw)
    assert next(iter(checker.assets.values()))['query'] is query


def test_distractor_proposals_use_selected_start_and_keep_other_candidates(setup):
    device,checker,calls,_=setup
    episodes=[dict(seed=102,base_xy=[1.,0.],base_yaw=0.)]
    assets=[[{'size_m':[.05,.05,.05]}]]
    positions=torch.tensor([[[1.,0.,.55],[3.,0.,.55],[1.,0.,.55]]],device=device)
    original=torch.tensor([[True,True,False]],device=device)
    allowed=checker.filter_distractors(episodes,assets,torch.zeros(1,3,device=device,dtype=torch.long),
                                       positions,torch.zeros(1,3,device=device),original)
    assert allowed.tolist()==[[False,True,False]]
    assert original.tolist()==[[True,True,False]] and len(calls)==1


def test_object_broadphase_contains_rotated_padded_box(setup):
    device,checker,_,_=setup
    owner=torch.tensor([0],device=device)
    corners=checker.corners(owner,torch.tensor([[1.,0.,torch.pi/4]],device=device))
    # At 45 degrees, 10mm OBB padding adds 20mm in world X.
    # A raw-AABB + 10mm test would incorrectly skip this collision.
    x=1.+2**.5*.1+.015+.002
    position=torch.tensor([[x,0.,.55]],device=device)
    assert not checker.object_clear(corners,{'size_m':[.004,.004,.004]},position,
                                     torch.zeros(1,device=device)).any()


@pytest.mark.parametrize('device',DEVICES)
def test_initial_arm_pose_matches_existing_seed_stream(device):
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.pick.task_config import MIDDLE_PRESET, INITIAL_ARM_NOISE_RAD
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF
    config=PickRandomizationConfig();seeds=torch.tensor([101,102],device=device)
    limits=torch.tensor(read_arm_joint_limits(ROBOT_URDF).copy(),device=device,dtype=torch.float32)
    assert config.arm_joint_noise_rad == INITIAL_ARM_NOISE_RAD == .25
    expected=limits.new_tensor(MIDDLE_PRESET)+(episode_uniform(
        seeds,0x41524D,1,6)[:,0]*2-1)*config.arm_joint_noise_rad
    expected=expected.clamp(limits[:,0],limits[:,1])
    torch.testing.assert_close(initial_arm_joints(seeds,device,config),expected,atol=0,rtol=0)
    torch.testing.assert_close(initial_arm_joints([102],device,config)[0],expected[1],atol=0,rtol=0)


def test_external_transfer_keeps_shared_sampling_posture(monkeypatch):
    from copy import deepcopy
    from gr00t.rl.pick import transfer_preparation as transfer
    from gr00t.rl.pick.task_config import MIDDLE_PRESET

    # The transfer wrapper must retain exactly what sampling checked, even on
    # later admission attempts whose pose seed differs from the episode seed.
    episode = dict(seed=101, scene_id="room", asset={"name":"target", "size_m":[.05]*3},
                   object_position=[1., 0., .4], support_z=.4,
                   arm_preset=list(MIDDLE_PRESET), arm_joint_noise_rad=.25,
                   initial_arm_joints=initial_arm_joints([102], 'cpu', PickRandomizationConfig())[0].tolist())
    monkeypatch.setattr(transfer, 'prepare_external_batch',
                        lambda *args, **kwargs: {101: deepcopy(episode)})
    result = transfer.prepare_transfer_batch(
        [101], None, SimpleNamespace(geometry=SimpleNamespace(device='cpu')), task='external')[101]
    for key in ('arm_preset', 'arm_joint_noise_rad', 'initial_arm_joints'):
        assert result[key] == episode[key]


def test_placement_point_checks_robot_against_room_without_ghost_object(setup, monkeypatch):
    device, checker, _, _ = setup
    def forbidden(*args, **kwargs):
        raise AssertionError('Placement point must not add an external object collider')
    monkeypatch.setattr(checker, 'object_clear', forbidden)
    rows = [dict(base_xy=torch.tensor([[0., 0.], [1., 0.]], device=device),
                 base_yaw=torch.zeros(2, device=device),
                 checks={'valid': torch.ones(2, device=device, dtype=torch.bool)}) for _ in range(2)]
    checker.filter_candidates(rows, [{}, {}], include_target=False)
    assert all(row['checks']['valid'].tolist() == [False, True] for row in rows)
