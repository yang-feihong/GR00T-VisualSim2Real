"""All three scene providers share physical draws and preserve replay physics."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.scene import door_dynamics as dynamics
from gr00t.rl.scene.door_parameters import apply_asset_physics_randomization, physics_recipe, sample_native_door_physics
from gr00t.rl.manual_doors.physics import author_episode_dynamics, sync_retained_dynamics
from gr00t.rl.tests.test_scene_door_parameters import config as legacy_config
from legged_gym.utils.episode_rng import stream_seed


def doorman_config():
    source = Path(__file__).parents[1] / 'isaac_utils/playground/env_rand/door.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'DoorSpawnerCfg')
    names = ('hinge_friction_range', 'joint_dynamics_policy', 'handle_drive_stiffness_range',
             'rand_hinge_joint_friction', 'rand_hinge_drive_damping', 'rand_hinge_drive_max_force',
             'rand_handle_drive_max_force')
    namespace = vars(dynamics).copy()
    return SimpleNamespace(**{n.target.id: eval(compile(ast.Expression(n.value), str(source), 'eval'), namespace)
                              for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id in names})


def fixture(stage, path):
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    hinge = UsdPhysics.RevoluteJoint.Define(stage, path + '/source_frame/hinge_joint')
    hinge.CreateBody1Rel().SetTargets([path + '/door_panel'])
    UsdPhysics.MassAPI.Apply(UsdGeom.Xform.Define(stage, path + '/door_panel').GetPrim())
    handle = UsdPhysics.RevoluteJoint.Define(stage, path + '/door_panel/handle_joint')
    return root, hinge.GetPrim(), handle.GetPrim()


def readings(hinge, handle):
    output = {}
    for prim, prefix in ((hinge, 'hinge'), (handle, 'handle')):
        output[prefix + 'JointFriction'] = prim.GetAttribute('physxJoint:jointFriction').Get()
        drive = UsdPhysics.DriveAPI(prim, 'angular')
        for key, attr in (('DriveStiffness', drive.GetStiffnessAttr()),
                          ('DriveDamping', drive.GetDampingAttr()),
                          ('DriveMaxForce', drive.GetMaxForceAttr()),
                          ('DriveTargetPosition', drive.GetTargetPositionAttr())):
            output[prefix + key] = attr.Get()
    return output


def test_shared_table_ranges_seed_independence_and_no_global_rng_changes():
    cfg = doorman_config()
    state = np.random.get_state()
    values = [dynamics.sample_joint_dynamics(stream_seed(seed, 'door_physics'), cfg) for seed in range(4096)]
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]
    friction = np.array([row['hingeJointFriction'] for row in values])
    counts, _ = np.histogram(friction, bins=np.linspace(.001, .005, 5))
    assert np.all((counts / len(values) > .22) & (counts / len(values) < .28))
    assert friction.mean() == pytest.approx(.003, abs=.0001)
    for seed, row in enumerate(values):
        assert row == dynamics.sample_joint_dynamics(stream_seed(seed, 'door_physics'))
        assert row == dynamics.sample_joint_dynamics(stream_seed(seed, 'door_physics'), cfg)
        assert row['hingeResistanceBand'] == 0
        assert .001 <= row['hingeJointFriction'] <= .005
        assert 20. <= row['handleDriveStiffness'] <= 100.
        for key, expected in dynamics.FIXED_DYNAMICS.items():
            assert row[key] == expected
    assert len({row['handleDriveStiffness'] for row in values}) == len(values)


def test_joint_sampler_draws_friction_directly_without_a_band_choice(monkeypatch):
    class RandomStream:
        def __init__(self):
            self.calls = []

        def choice(self, *args, **kwargs):
            pytest.fail('Hinge friction must not sample a band')

        def uniform(self, low, high):
            self.calls.append((low, high))
            return (low + high) / 2

    rng = RandomStream()
    monkeypatch.setattr(dynamics.np.random, 'RandomState', lambda seed: rng)
    result = dynamics.sample_joint_dynamics(100)
    assert rng.calls == [(.001, .005), (20., 100.)]
    assert result['hingeJointFriction'] == .003
    assert result['handleDriveStiffness'] == 60.


@pytest.mark.parametrize('interval', [(-.001, .005), (.005, .001),
                                     (float('nan'), .005), (.001, float('inf'))])
def test_invalid_uniform_hinge_ranges_are_rejected(interval):
    with pytest.raises(ValueError, match='hinge friction range'):
        dynamics.sample_joint_dynamics(1, SimpleNamespace(hinge_friction_range=interval))


def test_current_native_activation_does_not_sample_legacy_bands(monkeypatch):
    from gr00t.rl.scene import door_parameters

    cfg = legacy_config(random_seed=1234)
    mass = sample_native_door_physics(cfg)['doorWeight']

    def reject_legacy_draw(*args, **kwargs):
        pytest.fail('Current native activation must not sample legacy hinge bands')

    monkeypatch.setattr(door_parameters, 'sample_hinge_resistance', reject_legacy_draw)
    result = sample_native_door_physics(cfg, current_joint_dynamics=True)
    assert result == dict(doorWeight=mass, **dynamics.sample_joint_dynamics(cfg.random_seed))


def test_current_uniform_recipe_roundtrip():
    cfg = legacy_config(hinge_friction_range=dynamics.HINGE_FRICTION_RANGE,
                        joint_dynamics_policy=dynamics.POLICY,
                        handle_drive_stiffness_range=dynamics.HANDLE_STIFFNESS_RANGE)
    del cfg.hinge_resistance_mixture
    recipe = json.loads(json.dumps(physics_recipe(cfg)))
    assert recipe['parameters']['hinge_friction_range'] == [.001, .005]
    assert 'hinge_resistance_mixture' not in recipe['parameters']
    restored = SimpleNamespace(**recipe['parameters'], random_seed=cfg.random_seed)
    assert sample_native_door_physics(restored) == sample_native_door_physics(cfg)


def test_manual_and_current_vlnverse_activation_match_doorman_without_changing_geometry():
    stage = Usd.Stage.CreateInMemory()
    manual, mh, ml = fixture(stage, '/Manual')
    native, nh, nl = fixture(stage, '/Native')
    recipe = json.loads(json.dumps(physics_recipe(legacy_config())))
    native.SetCustomDataByKey('scene_mechanism_randomization', json.dumps(recipe))
    native.SetCustomDataByKey('scene_hinge_joint_path', '/source_frame/hinge_joint')
    native.SetCustomDataByKey('scene_handle_joint_path', '/door_panel/handle_joint')
    UsdPhysics.RevoluteJoint(nh).CreateUpperLimitAttr(123.4)
    for seed in (1000, 10001, 11728):
        author_episode_dynamics(stage, '/Manual', seed)
        apply_asset_physics_randomization(native, seed)
        expected = dynamics.sample_joint_dynamics(stream_seed(seed, 'door_physics'), doorman_config())
        assert readings(mh, ml) == readings(nh, nl)
        for key, value in readings(mh, ml).items():
            assert value == pytest.approx(expected.get(key, 0.), rel=1.e-6)
        assert UsdPhysics.RevoluteJoint(nh).GetUpperLimitAttr().Get() == pytest.approx(123.4)
        assert json.loads(native.GetCustomDataByKey('scene_mechanism_randomization')) == recipe
        legacy = sample_native_door_physics(legacy_config(random_seed=stream_seed(seed, 'door_physics')))
        assert UsdPhysics.MassAPI(stage.GetPrimAtPath('/Native/door_panel')).GetMassAttr().Get() == pytest.approx(legacy['doorWeight'])


def test_retained_slots_and_restored_snapshots_update_sdk_and_actuator_buffers():
    from gr00t.rl.auto_open.io import door_asset_stage_snapshot
    from gr00t.rl.simulator.isaacsim.asset_snapshot_restore import restore_asset_snapshot

    stage = Usd.Stage.CreateInMemory()
    paths = ['/Slot0', '/Slot1']
    for path, seed in zip(paths, (1000, 1001)):
        fixture(stage, path)
        author_episode_dynamics(stage, path, seed)
    snapshot = door_asset_stage_snapshot(stage, stage.GetPrimAtPath(paths[0]))
    buffers = {name: torch.zeros(2, 2) for name in ('stiffness', 'damping', 'limit', 'friction')}
    applied = {}
    def writer(name):
        def write(values, joint_ids, env_ids):
            buffers[name][env_ids[:, None], joint_ids] = values
            applied[name] = buffers[name].clone()
        return write
    actuator = SimpleNamespace(is_implicit_model=True, joint_indices=slice(None),
        **{name: torch.zeros(2, 2) for name in ('stiffness', 'damping', 'effort_limit', 'effort_limit_sim')})
    asset = SimpleNamespace(joint_names=['handle_joint', 'hinge_joint'],
        data=SimpleNamespace(joint_pos=torch.zeros(2, 2)), actuators={'native': actuator},
        write_joint_stiffness_to_sim=writer('stiffness'), write_joint_damping_to_sim=writer('damping'),
        write_joint_effort_limit_to_sim=writer('limit'), write_joint_friction_coefficient_to_sim=writer('friction'))
    env = SimpleNamespace(sim=SimpleNamespace(stage=stage), cfg=SimpleNamespace(scene_mechanism_targets=paths),
        door=SimpleNamespace(assets=[asset], group_env_ids=[torch.tensor([1, 0])]))
    sync_retained_dynamics(env, 2)
    first = {name: value.clone() for name, value in buffers.items()}
    author_episode_dynamics(stage, paths[0], 2000)
    sync_retained_dynamics(env, 1)
    assert not torch.equal(buffers['stiffness'][1], first['stiffness'][1])
    for name in buffers:
        torch.testing.assert_close(buffers[name][0], first[name][0])
    restore_asset_snapshot(stage, paths[0], snapshot)
    sync_retained_dynamics(env, 1)
    for name in buffers:
        torch.testing.assert_close(buffers[name], first[name])
    torch.testing.assert_close(actuator.stiffness, buffers['stiffness'])
    torch.testing.assert_close(actuator.damping, buffers['damping'])
    torch.testing.assert_close(actuator.effort_limit_sim, buffers['limit'])
