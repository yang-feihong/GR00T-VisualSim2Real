"""Held starts reuse external sampling, reset, stage execution and semantic selection."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
from gr00t.rl.pick.task_config import FRONT_PRESET
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.scene.occupancy import NoSafeRobotSpawn


def position_catalog():
    entries = [dict(id='kitchen', room_id='kitchen_1', relation='on', anchor_class='cabinet', anchor_id='c'),
               dict(id='bedroom', room_id='bedroom_1', relation='beside_wall_floor', anchor_class='wall', anchor_id='w')]
    return SemanticRegionCatalog(dict(shape=[2, 2], x0=0., y0=0., step_m=.05),
        entries, [np.array([0]), np.array([3])], np.zeros((2, 2)), 'cpu', 'source')


def test_shared_semantic_sampler_conditions_each_object_and_preserves_batch_invariance():
    cat = position_catalog()
    seeds = torch.tensor([3, 8, 13])
    assets = [dict(category='pepper shaker'), dict(category='tennis ball'), dict(category='marker')]
    config = SemanticSamplingConfig((1.,)*6)
    region, category, mass = cat.choose_regions(seeds, config, candidates=5, assets=assets)
    assert (region[0] == 0).all() and (region[1] == 1).all()
    assert mass[0, 0] == 1 and mass[1, 3] == 1
    assert mass[2].sum() == 0  # Incompatible object does not reject its valid partners.
    for i in range(3):
        single = cat.choose_regions(seeds[i:i+1], config, candidates=5, assets=assets[i:i+1])
        for full, value in zip((region, category, mass), single):
            torch.testing.assert_close(full[i:i+1], value)
    fixed = [cat.descriptor(1, mass[1].tolist())]
    with pytest.raises(NoSafeRobotSpawn, match='mismatch'):
        cat.choose_regions(seeds[:1], config, fixed=fixed, assets=assets[:1])


def template():
    return dict(target=dict(name='fixture', size_m=[.05]*3), gripper_joint=-.2,
        object_in_ee=dict(position=[.1, .01, 0.], quaternion_wxyz=[1., 0., 0., 0.]))


def test_held_preparation_reuses_external_sampler_without_changing_robot_or_destination(monkeypatch):
    from gr00t.rl.pick import transfer_preparation as preparation, held_initialization as held
    from gr00t.rl.pick.transfer_inputs import validate_transfer_input
    source = dict(seed=7, scene_id='room', base_xy=[2., -1.], base_yaw=.8,
        station_xy=[3., -1.], station_yaw=.6, object_position=[3.5, -1., .7], object_yaw=.4,
        support_z=.65, support_type='furniture', support_kind='furniture', distractors=[],
        support_semantic=dict(region_id='table', category='furniture_on'), asset=template()['target'])
    calls = []
    def prepare(seeds, scenes_root, cache, **options):
        calls.append(options)
        return {7: deepcopy(source)}
    monkeypatch.setattr(preparation, 'prepare_external_batch', prepare)
    monkeypatch.setattr(held, 'held_assets', lambda *a: ({7: source['asset']}, {7: template()}))
    result = preparation.prepare_transfer_batch([7], '/scenes', None, task='place_external')[7]
    assert calls[0]['include_distractors'] is False
    assert calls[0]['assets_by_seed'][7] == source['asset']
    for key in ('base_xy', 'base_yaw', 'station_xy', 'station_yaw', 'scene_id'):
        assert result[key] == source[key]
    for key in ('object_position', 'support_z', 'support_semantic'):
        assert result['external_support'][key] == source[key]
    assert result['pick_operation'] == 'place_only' and result['support_type'] == 'gripper'
    validate_transfer_input(result, task='place_external')
    with pytest.raises(NoValidInitialScene, match="task_mismatch"):
        validate_transfer_input(result, task="basket")
    result['held_pose']['target']['size_m'][0] += .01
    with pytest.raises(NoValidInitialScene, match='held_pose_target_geometry_mismatch'):
        validate_transfer_input(result, task='place_external')


def test_held_reset_preserves_measured_object_to_wrist_transform_across_scene_origins():
    from gr00t.rl.pick.held_initialization import initialize_held_episode
    from gr00t.rl.pick.scene_adapter import batch_reset_tensors
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.robot_control.motion_math import _quat_conjugate, _quat_multiply
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    episodes = [dict(asset=template()['target'], base_xy=[1., -2.], base_yaw=yaw, object_yaw=0.) for yaw in (0., 1.4)]
    for e in episodes:
        initialize_held_episode(e, template())
    root, joints, objects = batch_reset_tensors(episodes, torch.tensor([[0., 0., 0.], [10., -5., 2.]]).double(),
        torch.zeros(2, 7).double(), torch.arange(6), torch.tensor([6]))
    p, r, _ = b2z1_gripper_pose_and_jacobian(root[:, :3], root[:, [4, 5, 6, 3]], joints[:, :6])
    inverse = _quat_conjugate(_matrix_to_quaternion_wxyz(r))
    local = _quat_rotate(inverse, objects[0][:, :3] - p)
    torch.testing.assert_close(local, torch.tensor([[.1, .01, 0.]]).double().expand(2, -1), atol=1e-7, rtol=0)
    orientation = _quat_multiply(inverse, objects[0][:, 3:7])
    assert (orientation[:, 0].abs() - 1).abs().max() < 1e-7
    torch.testing.assert_close(joints[:, -1], joints.new_full((2,), -.2))


def test_held_approach_keeps_joint_pose_and_uses_existing_place_stage(monkeypatch):
    from gr00t.rl.pick import transfer
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.stages import PickStage as S
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    monkeypatch.setattr(transfer, 'TransferRuntime', lambda *a: SimpleNamespace())
    env, controllers, state = batch(monkeypatch)
    for c in controllers:
        c.episode.update(pick_operation='place_only', task_type='place_external',
            initial_arm_joints=list(FRONT_PRESET), external_support=dict(object_position=[1., 0., .5]))
    fsm = TensorPickFSM(env, controllers)
    assert fsm.stage_specs[S.APPROACH_OBJECT].successors == (S.MOVE_TO_PLACE,)
    assert fsm.stage_specs[S.MOVE_TO_PLACE].successors == (S.RELEASE_OBJECT,)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert buffers.arm_joint_mode.all()
    torch.testing.assert_close(buffers.arm_joint, torch.tensor([FRONT_PRESET]*2))
    assert not buffers.gripper.any()
    # Existing joint-to-EE handoff must begin from measurement after walking.
    state['ee_pos'] += 1
    p, _ = fsm.ee_path_start(state, fsm.rows)
    torch.testing.assert_close(p, state['ee_pos'])


def test_held_stability_uses_wrist_frame_not_world_or_ground():
    from gr00t.rl.pick.task_initialization import payload_pose_stability
    from gr00t.rl.robot_control.acceptance import TensorStabilityWindow
    window = TensorStabilityWindow(1, 'cpu', window_size=3)
    for x in range(5):
        root = torch.tensor([[float(x), 0., .55, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]])
        obj = root.clone(); obj[:, 0] += .1
        state = dict(root_states=root, ee_pos=root[:, :3], ee_orn=root[:, 3:7],
            object_state=obj, distractor_states=torch.empty(1, 0, 13))
        _, span, _ = payload_pose_stability(window, state, reference_frame='gripper')
    assert span.max() < 1e-6


@pytest.mark.parametrize('retained', [True, False])
def test_held_admission_uses_shared_schedule_and_requires_continuous_contact(monkeypatch, tmp_path, retained):
    from gr00t.rl.pick import task_initialization as initial
    from gr00t.rl.tests.test_pick_task_initialization import fixture
    runner, episode, calls, resets = fixture(monkeypatch, layout_valid=True)
    episode.update(task_type='place_external', pick_operation='place_only', scene_usd_path='room.usd',
                   support_type='gripper', held_pose=template())
    state = runner.env.get_control_state()
    state['object_gripper_contact'] = torch.tensor([retained])
    state['object_support_contact'] = torch.tensor([False])
    class Room:
        device = torch.device('cpu')
        def select(self, rows):
            return SimpleNamespace()
        def rigid_surface_clearance(self, positions, *args, **options):
            return positions.new_full(positions.shape[:-1], .1)
    room = Room(); room.source = room
    monkeypatch.setattr(initial.BatchedSceneGeometry, 'from_views', lambda rooms: room)
    from gr00t.rl.pick import grasp_rules
    monkeypatch.setattr(grasp_rules, 'asset_rule_support', lambda assets, device:
        (torch.zeros(1, 1, 3), torch.ones(1, 1, dtype=torch.bool)))
    _, _, _, checks, plans = initial.admit_pick_batch(runner, [episode], [room], tmp_path, attempts=1)
    assert checks[0]['accepted'] is retained
    assert (checks[0]['held_streak'] >= 50) is retained
    assert checks[0]['checks']['clear_of_scene']
    assert len(resets) == 1 and len(calls) >= 50
    assert hasattr(plans[0], 'external_geometry_factory')


def test_held_drop_does_not_enter_pickup_retry(monkeypatch):
    from gr00t.rl.pick import transfer
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.stages import PickStage as S
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    monkeypatch.setattr(transfer, 'TransferRuntime', lambda *a: SimpleNamespace())
    env, controllers, state = batch(monkeypatch)
    for c in controllers:
        c.episode.update(pick_operation='place_only', task_type='place_external',
            initial_arm_joints=list(FRONT_PRESET), external_support=dict(object_position=[1., 0., .5]))
    fsm = TensorPickFSM(env, controllers)
    state['object_finger_forces'].zero_()
    state['object_gripper_contact'].zero_()
    state['object_support_contact'].zero_()
    for _ in range(10):
        events = fsm.advance(state)
    assert (fsm.stage == int(S.FAILURE)).all()
    assert (fsm.failure_code == 3).all()
    assert not len(events['lift_object_plan'])


def test_shared_candidate_metadata_is_seed_local_in_batched_and_single_sampling(monkeypatch):
    from gr00t.rl.pick import randomization, room_spawn_sampling
    from gr00t.rl.tests.test_pick_gpu_preparation import proposal_fixture
    record, geometry = proposal_fixture(monkeypatch, torch.device('cpu'))
    def starts(record, geometry, occupancy, catalog, xy, regions, random, config):
        heading = xy.new_zeros(xy.shape[:-1])
        return xy + xy.new_tensor([-2., 0.]), heading, heading, torch.ones_like(heading, dtype=torch.bool)
    monkeypatch.setattr(room_spawn_sampling, 'sample_room_starts_batch', starts)
    seeds = [3, 17]
    assets = [dict(size_m=[.04]*3), dict(size_m=[.05]*3)]
    config = randomization.PickRandomizationConfig(candidates=16)
    combined = randomization.sample_candidates_batch(record, assets, geometry, seeds, config)
    for row in range(2):
        single = randomization.sample_candidates_batch(record, assets[row:row+1], geometry, seeds[row:row+1], config)[0]
        assert single['semantic_category_probabilities'].shape == (6,)
        for key, value in single.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, combined[row][key], rtol=0, atol=0)


def test_shape_guided_offer_is_reproducible_clear_and_covers_end_and_side_entries(tmp_path):
    from scipy.spatial import ConvexHull
    from gr00t.rl.pick.held_initialization import sample_object_in_hand, open_hand_clearance
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    points = np.array([[x,y,z] for x in (-.02,.02) for y in (-.02,.02) for z in (-.08,.08)])
    np.save(tmp_path/'collision_support.npy', points.astype(np.float32))
    np.save(tmp_path/'collision_faces.npy', ConvexHull(points).simplices)
    asset = dict(name='synthetic_long_box', usd_path=str(tmp_path/'object.usda'))
    first = sample_object_in_hand(4, asset=asset)
    assert first == sample_object_in_hand(4, asset=asset)
    second = sample_object_in_hand(5, asset=asset)
    assert first != second
    assert open_hand_clearance(asset, [first, second]).all()
    # A long object may be offered from either end or across its side. Do not
    # enforce the old invariant that every request becomes a middle side grip.
    poses = [sample_object_in_hand(4, asset=asset, direction=d) for d in (0, 4, 5)]
    assert [p['direction_id'] for p in poses] == [0, 4, 5]
    assert open_hand_clearance(asset, poses).all()
    q = torch.tensor([p['quaternion_wxyz'] for p in poses])
    long = _quat_rotate(q, q.new_tensor([[0,0,1.]]).expand(3, -1))
    assert long[0, 0].abs() < .25
    assert long[1, 0] > .8 and long[2, 0] < -.8
    assert poses[1]['material_coordinates_normalized'][2] < .35
    assert poses[2]['material_coordinates_normalized'][2] > .65
    # Exactly symmetric opposite ends share sampling weight, while the long
    # and transverse directions remain different geometric families.
    groups = first['geometry_direction_groups']
    assert groups[4] == groups[5] and groups[0] != groups[4]
    random_offers = [sample_object_in_hand(seed, asset=asset) for seed in range(12)]
    assert {p['direction_group'] for p in random_offers} == {groups[0], groups[4]}
    assert np.ptp([p['material_coordinates_normalized'][2] for p in random_offers]) > .5
    import json
    json.dumps(poses)  # Recorded metadata must work for symmetric objects too.


def test_hollow_tube_pinch_center_can_be_in_cavity_with_clear_real_jaws(tmp_path):
    from scipy.spatial import ConvexHull
    from gr00t.rl.pick.held_initialization import (
        _material_distance, open_hand_clearance, sample_object_in_hand,
    )
    outer, inner, half_length = .0225, .0175, .0825
    intervals = [((-outer, outer), (inner, outer)),
                 ((-outer, outer), (-outer, -inner)),
                 ((inner, outer), (-inner, inner)),
                 ((-outer, -inner), (-inner, inner))]
    parts = [np.array([[x, y, z] for x in xs for y in ys
                       for z in (-half_length, half_length)]) for xs, ys in intervals]
    np.savez(tmp_path/'collision_parts.npz',
             **{f'part_{i:02d}_vertices': part for i, part in enumerate(parts)})
    np.save(tmp_path/'collision_support.npy', np.concatenate(parts).astype(np.float32))
    np.save(tmp_path/'collision_faces.npy', np.concatenate(
        [ConvexHull(part).simplices + 8*i for i, part in enumerate(parts)]))
    asset = dict(name='synthetic_hollow_tube', usd_path=str(tmp_path/'object.usda'))
    poses = [sample_object_in_hand(seed, asset=asset, direction=4) for seed in range(6)]
    assert open_hand_clearance(asset, poses).all()
    # Opposing walls are real contact material even when their midpoint is air.
    # A reference point in the cavity does not put either jaw through the tube.
    references = np.array([p['grasp_anchor_in_object'] for p in poses])
    assert (_material_distance(asset['usd_path'], references) > .001).any()


def test_initial_hand_support_stops_writing_objects_after_real_contact_release():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    state = dict(object_state=torch.zeros(1, 13), ee_pos=torch.zeros(1, 3),
        ee_orn=torch.tensor([[1., 0., 0., 0.]]), object_finger_forces=torch.zeros(1, 2, 3),
        object_gripper_penetration_m=torch.zeros(1))
    writes = []
    force_writes, torque_writes = [], []
    actor = SimpleNamespace(write_root_state_to_sim=lambda pose, env_ids: writes.append(pose.clone()),
        root_physx_view=SimpleNamespace(get_masses=lambda: torch.tensor([[.2]]), get_coms=lambda:torch.zeros(1,7)),
        set_external_force_and_torque=lambda f, t, **kw: (force_writes.append(f.clone()), torque_writes.append(t.clone())))
    active = torch.ones(1, dtype=torch.bool)
    support.place(actor, state, active)
    assert len(writes) == 1 and not support.released.any()
    assert force_writes[-1][0, 0, 2] > 0
    support.place(actor, state, active)
    assert len(writes) == 1  # Closing must never teleport the payload back into a jaw.
    state['object_state'][:, 3:7] = torch.tensor([[0., 1., 0., 0.]])
    support.place(actor, state, active)
    assert len(writes) == 1 and all(not t.any() for t in torque_writes)
    state['object_finger_forces'][:, :, 0] = 2
    for _ in range(18):
        support.observe(state, active)
    assert not support.released.any()  # Contact while assisted is not a loaded grasp.
    support.support_fraction.zero_()
    for _ in range(15):
        support.observe(state, active)
    assert support.released.all()
    support.place(actor, state, active)
    assert len(writes) == 1
    assert not force_writes[-1].any()


def test_transient_contact_overlap_does_not_abort_natural_closure():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    state = dict(object_finger_forces=torch.zeros(1, 2, 3), object_gripper_penetration_m=torch.tensor([.002]))
    active = torch.ones(1, dtype=torch.bool)
    support.observe(state, active)
    assert not support.released.any()
    state['object_finger_forces'].fill_(2)
    for _ in range(18):
        support.observe(state, active)
    support.support_fraction.zero_()
    for _ in range(15):
        support.observe(state, active)
    assert support.released.all()


def test_insertion_rejects_containment_and_intersection_in_actual_parts(monkeypatch):
    from gr00t.rl.pick import held_initialization as held
    corners = np.array([[x,y,z] for x in (-.01,.01) for y in (-.01,.01) for z in (-.01,.01)])
    monkeypatch.setattr(held, '_open_hand_parts', lambda: [corners])
    monkeypatch.setattr(held, '_object_parts', lambda path: [corners * .5])
    poses = [dict(position=p, quaternion_wxyz=[1.,0.,0.,0.]) for p in ([0.,0.,0.],[.012,0.,0.],[.03,0.,0.])]
    assert held.open_hand_clearance(dict(usd_path='test'), poses).tolist() == [False,False,True]


def test_hand_never_releases_an_ungripped_object_on_timeout():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    state = dict(object_finger_forces=torch.zeros(1, 2, 3), object_stable=torch.ones(1,dtype=torch.bool))
    for _ in range(250):
        support.observe(state, torch.ones(1,dtype=torch.bool))
    assert not support.released.any()
    assert support.grip_force_threshold.item() == 1  # No blind force ramp without a held contact.


def test_handoff_waits_for_settling_and_restarts_when_contact_is_lost():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    active = torch.ones(1,dtype=torch.bool)
    state = dict(object_finger_forces=torch.ones(1, 2, 3), object_stable=~active)
    for _ in range(30):
        support.observe(state, active)
    assert support.contact_steps.item() == 0 and not support.released.any()
    state['object_stable'] = active
    for _ in range(10):
        support.observe(state, active)
    assert support.contact_steps.item() == 10 and not support.released.any()
    state['object_stable'] = ~active
    support.observe(state, active)
    assert support.contact_steps.item() == 10  # Follow adjustment without abruptly reloading.
    state['object_finger_forces'].zero_()
    support.observe(state, active)
    assert support.contact_steps.item() == 0 and not support.released.any()
    assert support.grip_force_threshold.item() > 1  # Losing the weight requests a firmer grip.
    state['object_finger_forces'].fill_(2)
    state['object_stable'] = active
    support.support_fraction.zero_()
    for _ in range(14):
        support.observe(state, active)
    assert not support.released.any()
    state['object_finger_forces'].zero_()
    support.observe(state, active)
    assert support.unloaded_steps.item() == 0 and not support.released.any()


def test_randomized_compound_collision_parts_keep_the_gap_between_them(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.pick.held_initialization import _object_parts
    path = tmp_path/'variant.usda'
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/Object').GetPrim()
    stage.SetDefaultPrim(root)
    vertices = [(x,y,z) for x in (-.005,.005) for y in (-.005,.005) for z in (-.005,.005)]
    for i,x in enumerate((-.02,.02)):
        mesh = UsdGeom.Mesh.Define(stage, f'/Object/Collision/part_{i}')
        mesh.CreatePointsAttr(vertices)
        UsdGeom.Xformable(mesh).AddTranslateOp().Set((x,0,0))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.GetRootLayer().Save()
    parts = _object_parts(str(path))
    assert len(parts) == 2
    np.testing.assert_allclose([part.mean(0)[0] for part in parts], [-.02,.02], atol=1e-8)
    assert all((np.abs(part[:,0]) >= .015-1e-8).all() for part in parts)


def test_held_destination_sampling_does_not_randomize_unused_library_assets(monkeypatch):
    from gr00t.rl.pick import external_preparation as external
    monkeypatch.setattr(external, 'discover_vlnverse_scenes', lambda *a, **k: [])
    monkeypatch.setattr(external, 'target_asset_eligible', lambda asset: True)
    def unused_pool(*a, **k):
        raise AssertionError('Held payload is already selected; unused library variants must not be sampled')
    monkeypatch.setattr(external, 'episode_asset_pool', unused_pool)
    result = external.prepare_external_batch([1], '/scenes', None,
        assets_by_seed={1: dict(name='held')}, include_distractors=False)
    assert isinstance(result[1], NoValidInitialScene)
    assert 'No valid initial scene' in str(result[1])


def test_shared_waiting_cohort_can_reset_zero_hand_rows():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    positions = support.positions.clone()
    support.contact_steps.fill_(7)
    support.clear(torch.empty(0,dtype=torch.long), [dict(held_pose=template())])
    torch.testing.assert_close(support.positions, positions)
    assert support.contact_steps.item() == 7


def test_material_anchor_avoids_empty_centroid_of_compound_shape(monkeypatch):
    from gr00t.rl.pick import held_initialization as held
    corners = np.array([[x,y,z] for x in (-.005,.005) for y in (-.005,.005) for z in (-.005,.005)])
    parts = [corners + [x,0,0] for x in (-.02,.02)]
    monkeypatch.setattr(held, '_object_parts', lambda path: parts)
    anchor = held._grasp_material_anchor('synthetic_disjoint_material_anchor')
    assert abs(anchor[0]) > .015
    assert any(np.all(anchor >= p.min(0)) and np.all(anchor <= p.max(0)) for p in parts)


def test_hand_yields_to_closing_motion_and_does_not_use_stale_inserted_state():
    from gr00t.rl.pick.held_initialization import InHandSupport
    from gr00t.rl.pick.reference_placement import fingertips_in_tool
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    active=torch.ones(1,dtype=torch.bool)
    state=dict(object_state=torch.tensor([[0.,0.,-10.,1.,0.,0.,0.,100.,0.,0.,0.,0.,0.]]),
        ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]),gripper_position=torch.tensor([[-torch.pi/3]]))
    writes=[]
    actor=SimpleNamespace(root_physx_view=SimpleNamespace(get_masses=lambda:torch.tensor([[.2]]),get_coms=lambda:torch.zeros(1,7)),
        write_root_state_to_sim=lambda p,env_ids:writes.append(p.clone()),
        set_external_force_and_torque=lambda *a,**k:None)
    support.place(actor,state,active)
    gravity=torch.tensor([[0.,0.,1.962]])
    torch.testing.assert_close(support.applied_force_w,gravity)
    tips=fingertips_in_tool(torch.tensor([torch.pi/3]));axis=tips[:,1]-tips[:,0];axis/=axis.norm(dim=-1,keepdim=True)
    state['object_state']=writes[0].clone();state['object_state'][:,:3]+=.005*axis
    support.place(actor,state,active)
    assert len(writes)==1
    torch.testing.assert_close(support.applied_force_w,gravity,atol=1e-4,rtol=0)
    support.touched[:] = True
    state['object_state'][:, :3] += torch.tensor([[0., .08, 0.]])
    support.place(actor,state,active)
    assert support.containment_force_w[0,1] < 0
    assert support.containment_force_w.norm() <= gravity.norm() + 1e-6
    assert not support.applied_torque_w.any() and len(writes) == 1
    support.contact_steps.fill_(18)
    support.place(actor,state,active)
    assert not support.applied_force_w.any()  # Hand resistance leaves with weight support.


def test_world_support_is_reconverted_after_object_rotates():
    from gr00t.rl.pick.held_initialization import InHandSupport
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    support=InHandSupport([dict(held_pose=template())], 'cpu')
    state=dict(object_state=torch.zeros(1,13),ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]))
    packets=[];poses=[]
    actor=SimpleNamespace(root_physx_view=SimpleNamespace(get_masses=lambda:torch.tensor([[.2]]),get_coms=lambda:torch.zeros(1,7)),
        write_root_state_to_sim=lambda p,env_ids:poses.append(p.clone()),
        set_external_force_and_torque=lambda f,t,**kw:packets.append((f.clone(),t.clone(),kw)))
    active=torch.ones(1,dtype=torch.bool)
    support.place(actor,state,active)
    state['object_state']=poses[0].clone()
    c=2**-.5;state['object_state'][:,3:7]=torch.tensor([[c,c,0.,0.]])
    support.place(actor,state,active)
    f,t,kw=packets[-1]
    assert kw['is_global'] is False and not t.any() and len(poses)==1
    restored=_quat_rotate(state['object_state'][:,None,3:7],f)[:,0]
    torch.testing.assert_close(restored,torch.tensor([[0.,0.,1.962]]),atol=1e-5,rtol=0)


def test_hand_region_follows_grasp_point_without_remembering_object_orientation():
    from gr00t.rl.pick.held_initialization import InHandSupport
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    support.anchors[:] = torch.tensor([[.03, 0., 0.]])
    # An ideal pinch midpoint must not tug the object away from its actual offer.
    support.contact_positions[:] = torch.tensor([[-.5, 0., 0.]])
    state = dict(object_state=torch.zeros(1,13), ee_pos=torch.zeros(1,3),
                 ee_orn=torch.tensor([[1.,0.,0.,0.]]))
    poses = []
    actor = SimpleNamespace(root_physx_view=SimpleNamespace(get_masses=lambda:torch.tensor([[.2]]),get_coms=lambda:torch.zeros(1,7)),
        write_root_state_to_sim=lambda p,env_ids:poses.append(p.clone()),
        set_external_force_and_torque=lambda *a,**k:None)
    active = torch.ones(1,dtype=torch.bool)
    support.place(actor,state,active)
    torch.testing.assert_close(support.hand_anchor_w,support.positions+support.anchors)
    assert not support.containment_force_w.any()
    state['object_state'] = poses[0].clone()
    q = torch.tensor([[2**-.5, 0., 0., 2**-.5]])
    state['object_state'][:,3:7] = q
    state['object_state'][:,:3] = support.hand_anchor_w - _quat_rotate(q,support.anchors)
    support.place(actor,state,active)
    assert not support.containment_force_w.any() and not support.applied_torque_w.any()
    assert len(poses) == 1  # A large rotation with a stationary grasp point stays free.
    state['object_state'][:,0] += .1
    support.place(actor,state,active)
    assert support.containment_force_w[0,0] < 0
    assert support.containment_force_w.norm() <= .2 * 9.81 + 1e-6
    torch.testing.assert_close(support.applied_torque_w,
        torch.cross(_quat_rotate(q,support.anchors),support.containment_force_w,dim=-1))
    assert support.applied_torque_w.norm() > 0  # A force at an offset point has a physical moment.


def test_hand_resistance_is_relative_to_the_moving_hand():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    state = dict(object_state=torch.zeros(1,13), ee_pos=torch.zeros(1,3),
                 ee_orn=torch.tensor([[1.,0.,0.,0.]]))
    poses = []
    actor = SimpleNamespace(root_physx_view=SimpleNamespace(
        get_masses=lambda:torch.tensor([[.2]]),get_coms=lambda:torch.zeros(1,7)),
        write_root_state_to_sim=lambda p,env_ids:poses.append(p.clone()),
        set_external_force_and_torque=lambda *a,**k:None)
    active = torch.ones(1,dtype=torch.bool)
    support.place(actor,state,active)
    state['object_state'] = poses[0].clone()
    state['object_state'][:,0] += .016
    support.place(actor,state,active)
    stationary_force = support.containment_force_w.clone()
    state['ee_pos'][:,0] += .004
    state['object_state'][:,0] += .004
    state['object_state'][:,7] = .2  # Both hand and object translate at0.2m/s.
    support.place(actor,state,active)
    torch.testing.assert_close(support.hand_velocity_w,torch.tensor([[.2,0.,0.]]),atol=1e-6,rtol=0)
    torch.testing.assert_close(support.containment_force_w,stationary_force,atol=1e-6,rtol=0)


def test_held_robot_retry_borrows_loaded_scene_when_discovery_resolves_alias(monkeypatch):
    from pathlib import Path
    from gr00t.rl.pick import task_initialization as initial, randomization
    geometry = SimpleNamespace(device='cpu')
    geometry.source = geometry
    episode = dict(seed=1, scene_id='room',
        scene_usd_path='/loaded/room/start_result_navigation.usd', external_support={})
    record = SimpleNamespace(usd_path=Path('/original/room/start_result_navigation.usd'))
    monkeypatch.setattr(initial, 'discover_vlnverse_scenes', lambda *a, **k: [record])
    observed = []
    def sample(record, borrowed, *args):
        observed.append(borrowed)
        raise NoSafeRobotSpawn('no candidate in this test')
    monkeypatch.setattr(randomization, 'sample_fixed_approach_batch', sample)
    result = initial._resample_basket_robot_proposals([episode], [0], [geometry], [1])
    assert observed == [geometry]
    assert isinstance(result[0], NoValidInitialScene)


def test_handoff_grip_feedback_uses_existing_hook_and_restores_options_on_error():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    support.grip_force_threshold.fill_(3)
    original = {'contact_force_threshold': 1.}
    env = SimpleNamespace(gripper_control_options=original)
    def advance():
        assert env.gripper_control_options['contact_force_threshold'].item() == 3
        assert env.gripper_control_options['closing_speed_scale'].item() == .25
        raise RuntimeError('step failed')
    with pytest.raises(RuntimeError, match='step failed'):
        support.step(env, advance)
    assert env.gripper_control_options is original
    support.released[:] = True
    assert support.gripper_options()['closing_speed_scale'].item() == 1.


def test_support_only_cancels_gravity_inside_the_free_motion_region():
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    state=dict(object_state=torch.zeros(1,13),ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]))
    poses=[]
    actor=SimpleNamespace(root_physx_view=SimpleNamespace(
        get_masses=lambda:torch.tensor([[.2]]),get_coms=lambda:torch.zeros(1,7),get_inertias=lambda:torch.eye(3)[None]*.0001),
        write_root_state_to_sim=lambda p,env_ids:poses.append(p.clone()),
        set_external_force_and_torque=lambda *args,**kw:None)
    active=torch.ones(1,dtype=torch.bool)
    support.place(actor,state,active)
    state['object_state']=poses[0].clone()
    c=2**-.5;state['object_state'][:,3:7]=torch.tensor([[c,0.,c,0.]])
    support.place(actor,state,active)
    assert not support.applied_torque_w.any()  # Any stationary orientation is allowed.
    state['object_state'][:,10]=2.
    support.place(actor,state,active)
    state['object_state'][:, :3] += torch.tensor([[.003, -.004, .002]])
    state['object_state'][:, 7:10] = torch.tensor([[.2, -.1, .3]])
    support.place(actor,state,active)
    torch.testing.assert_close(support.applied_force_w, torch.tensor([[0., 0., 1.962]]))
    assert not support.applied_torque_w.any()
    assert len(poses) == 1  # Contact-induced motion must never reset the pose.
    support.contact_steps.fill_(10)
    support.place(actor,state,active)
    torch.testing.assert_close(support.applied_force_w, torch.tensor([[0., 0., 1.962 * 8 / 15]]))
    assert not support.applied_torque_w.any()
    support.released[:]=True
    support.place(actor,state,active)
    assert not support.applied_torque_w.any() and not support.applied_force_w.any()


def test_in_hand_speed_caps_preserve_direction_and_leave_released_objects_alone(monkeypatch):
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template()) for _ in range(5)], 'cpu', max_linear_speed=.1)
    support.inserted[:] = True
    support.inserted[4] = False
    support.released[3] = True
    velocity = torch.tensor([[.3, .4, 0., 0., 3., 4.],
                             [.03, .04, 0., 0., .3, .4],
                             [.03, .04, 0., 0., 3., 4.],
                             [.3, .4, 0., 0., 3., 4.],
                             [.3, .4, 0., 0., 3., 4.]])
    writes = []
    class Attribute:
        def __init__(self, value): self.value = value
        def Get(self): return self.value
        def Set(self, value): self.value = value
    attrs = [[Attribute(10.), Attribute(1000.)] for _ in range(5)]
    monkeypatch.setattr(support, '_motion_limit_attributes', lambda actor:attrs)
    actor = SimpleNamespace(data=SimpleNamespace(root_vel_w=velocity,
        root_quat_w=torch.tensor([[1.,0.,0.,0.]]).expand(5,-1)),
        write_root_velocity_to_sim=lambda v, env_ids:writes.append((v.clone(), env_ids.clone())))
    support.limit_motion(actor)
    for row in (0, 1, 2):
        assert [a.Get() for a in attrs[row]] == pytest.approx([.1, np.degrees(2.)])
    for row in (3, 4):
        assert [a.Get() for a in attrs[row]] == [10., 1000.]
    limited, rows = writes[0]
    assert rows.tolist() == [0, 2]
    torch.testing.assert_close(limited[0], torch.tensor([.06, .08, 0., 0., 1.2, 1.6]))
    torch.testing.assert_close(limited[1, :3], velocity[2, :3])
    torch.testing.assert_close(limited[1, 3:], torch.tensor([0., 1.2, 1.6]))
    support.released[:] = True
    support.limit_motion(actor)
    assert len(writes) == 1
    assert not support._solver_limits
    assert all([a.Get() for a in row] == [10., 1000.] for row in attrs)
    support.released[0] = False
    support.limit_motion(actor)
    support.restore_motion_limits()
    assert not support._solver_limits
    assert [a.Get() for a in attrs[0]] == [10., 1000.]
    env = SimpleNamespace(gripper_control_options={})
    def interrupted_step():
        support.limit_motion(actor)
        assert attrs[0][0].Get() == .1
        raise RuntimeError('interrupted physics step')
    with pytest.raises(RuntimeError, match='interrupted physics step'):
        support.step(env, interrupted_step)
    assert not support._solver_limits
    assert [a.Get() for a in attrs[0]] == [10., 1000.]


def test_motion_limits_use_the_actors_stage_instead_of_the_ambient_stage(monkeypatch):
    import sys
    import isaaclab
    import pxr
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    from gr00t.rl.pick.held_initialization import InHandSupport

    owned = Usd.Stage.CreateInMemory()
    ambient = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Xform.Define(owned, '/World/Payload').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    wrong_context = SimpleNamespace(get_current_stage=lambda: ambient)
    monkeypatch.setitem(sys.modules, 'isaaclab.sim', wrong_context)
    monkeypatch.setattr(isaaclab, 'sim', wrong_context, raising=False)
    # PhysxSchema is loaded by the simulation app, absent in CPU-only pytest.
    # Keep real USD stages/attributes so resolving the wrong stage still fails.
    def apply(prim):
        assert prim.IsValid()
        linear = prim.CreateAttribute('physxRigidBody:maxLinearVelocity', Sdf.ValueTypeNames.Float)
        angular = prim.CreateAttribute('physxRigidBody:maxAngularVelocity', Sdf.ValueTypeNames.Float)
        return SimpleNamespace(GetMaxLinearVelocityAttr=lambda: linear,
            GetMaxAngularVelocityAttr=lambda: angular)
    monkeypatch.setattr(pxr, 'PhysxSchema', SimpleNamespace(
        PhysxRigidBodyAPI=SimpleNamespace(Apply=apply)), raising=False)
    actor = SimpleNamespace(stage=owned,
        root_physx_view=SimpleNamespace(prim_paths=['/World/Payload']))

    attrs = InHandSupport._motion_limit_attributes(actor)[0]
    attrs[0].Set(.1)
    attrs[1].Set(120.)
    assert [attr.Get() for attr in attrs] == pytest.approx([.1, 120.])
    assert all(attr.GetPrim().GetStage() == owned for attr in attrs)
    assert not ambient.GetPrimAtPath('/World/Payload')


def test_hand_limits_grasp_point_motion_and_allows_rotation_about_it(monkeypatch):
    from gr00t.rl.pick.held_initialization import InHandSupport
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    support.inserted[:] = True
    support.anchors[:] = torch.tensor([[.1,0.,0.]])
    velocity = torch.tensor([[0.,-.1,0.,0.,0.,1.]])
    native, writes = [], []
    attrs = [SimpleNamespace(Get=lambda:10.,Set=lambda v:native.append(v)) for _ in range(2)]
    monkeypatch.setattr(support,'_motion_limit_attributes',lambda actor:[attrs])
    actor = SimpleNamespace(data=SimpleNamespace(root_vel_w=velocity,
        root_quat_w=torch.tensor([[1.,0.,0.,0.]])),
        write_root_velocity_to_sim=lambda v,env_ids:writes.append(v.clone()))
    support.limit_motion(actor)
    assert not writes  # COM moves 0.1m/s, but the hand's held point is stationary.
    assert native[:2] == pytest.approx([.205,np.degrees(2.)])
    support.hand_velocity_w[:] = torch.tensor([[.2,0.,0.]])
    velocity[:,:3] += support.hand_velocity_w
    support.limit_motion(actor)
    assert not writes  # Following the hand is not drifting relative to the hand.
    velocity[:,:3] += torch.tensor([[.03,.04,0.]])
    support.limit_motion(actor)
    limited = writes[-1]
    point = limited[:,:3] + torch.cross(limited[:,3:],support.anchors,dim=-1) - support.hand_velocity_w
    torch.testing.assert_close(point,torch.tensor([[.003,.004,0.]]),atol=1e-7,rtol=0)
    torch.testing.assert_close(limited[:,3:],torch.tensor([[0.,0.,1.]]))
    velocity[:,3:] = torch.tensor([[0.,0.,4.]])
    velocity[:,:3] = support.hand_velocity_w - torch.cross(velocity[:,3:],support.anchors,dim=-1)
    support.limit_motion(actor)
    limited = writes[-1]
    torch.testing.assert_close(limited[:,3:],torch.tensor([[0.,0.,2.]]))
    torch.testing.assert_close(limited[:,:3]+torch.cross(limited[:,3:],support.anchors,dim=-1),support.hand_velocity_w)
    support.com_in_object[:] = torch.tensor([[.02,0.,0.]])
    actor.data.root_quat_w[:] = torch.tensor([[2**-.5,0.,0.,2**-.5]])
    velocity[:] = torch.tensor([[.28,0.,0.,0.,0.,1.]])
    before = len(writes)
    support.limit_motion(actor)
    assert len(writes) == before  # A rotated, off-centre COM still rotates about the held point.
    before = len(writes)
    support.support_fraction.zero_()  # The unassisted test starts before 'released' is confirmed.
    assert not support.released.any()
    support.limit_motion(actor)
    assert len(writes) == before and not support._solver_limits


def test_gravity_buffer_refreshes_after_rotation_without_advancing_handoff():
    from gr00t.rl.pick.held_initialization import InHandSupport
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    support = InHandSupport([dict(held_pose=template())], 'cpu')
    state = dict(object_state=torch.zeros(1,13), ee_pos=torch.zeros(1,3),
                 ee_orn=torch.tensor([[1.,0.,0.,0.]]))
    packets, poses = [], []
    actor = SimpleNamespace(
        data=SimpleNamespace(root_quat_w=torch.tensor([[1.,0.,0.,0.]])),
        root_physx_view=SimpleNamespace(get_masses=lambda:torch.tensor([[.2]]),get_coms=lambda:torch.zeros(1,7)),
        write_root_state_to_sim=lambda p,env_ids:poses.append(p.clone()),
        set_external_force_and_torque=lambda f,t,**kw:packets.append((f.clone(),t.clone())))
    support.place(actor,state,torch.ones(1,dtype=torch.bool))
    actor.data.root_state_w = poses[0].clone()
    c=2**-.5
    for q in ([c,c,0.,0.],[c,0.,c,0.],[0.,1.,0.,0.]):
        actor.data.root_quat_w.copy_(torch.tensor([q]))
        actor.data.root_state_w[:,3:7] = actor.data.root_quat_w
        support.apply(actor)
        force,torque=packets[-1]
        world=_quat_rotate(actor.data.root_quat_w[:,None],force)[:,0]
        torch.testing.assert_close(world,torch.tensor([[0.,0.,1.962]]),atol=1e-6,rtol=0)
        assert not torque.any()
    assert len(poses)==1 and support.contact_steps.item()==0
    torch.testing.assert_close(support.support_fraction,torch.ones(1))


@pytest.mark.parametrize('buffer_dtype', [torch.float32, torch.float64])
def test_reset_clearance_copies_observed_joints_to_buffer_dtype(monkeypatch, buffer_dtype):
    from gr00t.rl.pick import placement_exit
    rows = torch.tensor([2, 0])
    roots = torch.zeros(3, 13, dtype=torch.float32)
    roots[:, 3] = 1
    observed = torch.arange(21, dtype=torch.float32).reshape(3, 7) / 16
    arm_ids = torch.tensor([1, 3, 5])
    installed, arrivals = [], []
    fsm = SimpleNamespace(
        env=SimpleNamespace(arm_joint_ids=arm_ids, dt=.02), device='cpu',
        base_path=SimpleNamespace(install=lambda *a: installed.append(a)),
        hold_xy=torch.zeros(3, 2), hold_yaw=torch.zeros(3),
        fail=lambda rejected, code: None,
        reset_base_arrival=lambda *a: arrivals.append(a))
    runtime = SimpleNamespace(fsm=fsm, reset_joints=torch.full((3, 3), -7., dtype=buffer_dtype))
    monkeypatch.setattr(placement_exit, 'reset_routes', lambda *a: (
        None, None, torch.ones(2, dtype=torch.bool),
        {'candidate_feasible': torch.ones(2, 1, dtype=torch.bool)}))
    coordinator = SimpleNamespace(carry_diagnostics=[])
    placement_exit.install_reset_clearance(runtime, coordinator,
        {'root_states': roots, 'dof_pos': observed}, rows)
    torch.testing.assert_close(runtime.reset_joints[rows], observed[rows][:, arm_ids].to(buffer_dtype))
    assert (runtime.reset_joints[1] == -7).all()
    assert len(installed) == len(arrivals) == 1


@pytest.mark.parametrize('joint_dtype', [torch.float32, torch.float64])
def test_reset_clearance_publishes_original_joint_hold_in_command_dtype(monkeypatch, joint_dtype):
    from gr00t.rl.pick import transfer
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.stages import PickStage as S
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env, controllers, state = batch(monkeypatch)
    state['dof_pos'][:] = torch.arange(6) / 16
    joints = state['dof_pos'][:, env.arm_joint_ids].to(joint_dtype)
    monkeypatch.setattr(transfer, 'TransferRuntime', lambda *a: SimpleNamespace(reset_joints=joints))
    fsm = TensorPickFSM(env, controllers)
    fsm.transfer = SimpleNamespace(reset_joints=joints)
    fsm.stage[:] = int(S.CLEAR_FOR_RESET)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert buffers.arm_joint_mode.all()
    torch.testing.assert_close(buffers.arm_joint, joints.to(buffers.arm_joint))
    assert not fsm.cartesian_execution.available.any()


@pytest.mark.parametrize('planning_dtype', [torch.float32, torch.float64])
def test_transfer_joint_buffers_use_command_precision_independent_of_planning(monkeypatch, planning_dtype):
    from gr00t.rl.pick import transfer
    from gr00t.rl.robot_control import arm_model
    from gr00t.rl.robot_control.precision import COMMAND_DTYPE
    count = 3
    monkeypatch.setattr(transfer, 'asset_rule_support', lambda *a: (
        torch.zeros(count, 2, 3), torch.ones(count, 2, dtype=torch.bool)))
    monkeypatch.setattr(transfer, 'placement_profile', lambda *a: {'preferred_mode': torch.zeros(count)})
    monkeypatch.setattr(transfer, 'BatchedSceneGeometry', lambda *a: SimpleNamespace())
    monkeypatch.setattr(arm_model, 'read_arm_joint_limits', lambda *a, **k: np.array([[-3., 3.]]*6))
    fsm = SimpleNamespace(target=torch.zeros(count, 3, dtype=planning_dtype),
        basket=SimpleNamespace(geometry=object()), device='cpu', num_envs=count,
        arm_path=SimpleNamespace(capacity=4),
        command_compensation=SimpleNamespace(ground_z=torch.zeros(count)))
    controls = [SimpleNamespace(episode={'asset': {}, 'task_type': 'place_external',
        'external_support': {'object_position': [1., 0., .5], 'support_z': .4}}) for _ in range(count)]
    runtime = transfer.TransferRuntime(fsm, controls)
    for name in ('joint_paths', 'joint_goal', 'reset_joints'):
        assert getattr(runtime, name).dtype == COMMAND_DTYPE
    assert runtime.external.dtype == runtime.physical_limits.dtype == planning_dtype
