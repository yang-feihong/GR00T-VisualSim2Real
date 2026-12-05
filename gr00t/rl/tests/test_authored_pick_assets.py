"""Authored cavities and compound colliders survive native installation/variants."""
from pathlib import Path
import numpy as np
import pytest
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.pick.authored_assets import install
from gr00t.rl.pick.asset_library import materialize_variant


def test_compound_settling_birth_locations_cannot_overlap():
    from scipy.spatial.distance import pdist
    from gr00t.rl.pick.settled_poses.probe import settling_origins
    for count in [2, 79, 512, 513]:
        points = np.asarray(settling_origins(count))
        assert points.shape == (count, 2)
        assert pdist(points).min() >= 2.
        # The plane extends to +/-200m; every initial body has a wide margin.
        assert np.abs(points).max() < 199.


def test_native_scene_bvh_can_be_reused_by_the_pick_admission_checker():
    import torch
    from types import SimpleNamespace
    from gr00t.rl.scene.scene_geometry import SceneGeometry
    from gr00t.rl.pick.approach_collision import scene_collision
    points = torch.tensor([[0., -1, 0], [0., 1, 0], [0., -1, 2], [0., 1, 2]])
    native = SceneGeometry(points, torch.tensor([[0, 1, 2], [1, 3, 2]]), device='cpu')
    view = SimpleNamespace(geometries=[native], scene_indices=torch.zeros(2, dtype=torch.long),
                           origins=torch.zeros(2, 3),
                           orientations=torch.tensor([[1., 0, 0, 0], [1., 0, 0, 0]]))
    checker = scene_collision(view, torch.zeros(2))
    assert native._pose_collision.mesh is native.mesh
    corners = torch.tensor([[x, y, z] for x in (-.1, .1) for y in (-.1, .1)
                            for z in (-.1, .1)])
    boxes = corners[None] + torch.tensor([[0., 0, .5], [2., 0, .5]])[:, None]
    assert checker.clear(torch.arange(2), boxes[:, None], 0.).flatten().tolist() == [False, True]
    assert scene_collision(view, torch.zeros(2)).geometries[0] is native._pose_collision


def test_empty_shared_episode_is_not_a_grasp_attempt(tmp_path, monkeypatch):
    import json
    from gr00t.rl.pick.object_benchmark import analysis
    import gr00t.rl.pick.dataset as dataset
    seed = 7
    run = tmp_path / 'logs/rank0-control' / f'seed_{seed}'
    run.mkdir(parents=True)
    manifest = run / 'dataset/episodes/episode_000000/manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'frames': 0}))
    summary = dict(seed=seed, full_workflow_success=False, workflow_retries=0,
                   initial_accepted=False, success=False, failed_stage='INITIALIZATION',
                   failure='initial_state_admission_failed', planning={}, transitions=[])
    (run / 'summary.json').write_text(json.dumps(summary))
    episode = dict(asset={'name': 'test', 'randomization': {'scale_xyz': [1., 1., 1.]},
                          'mass_kg': .05}, object_position=[0, 0, .5], initial_arm_joints=[0] * 6)
    (run / 'scene.json').write_text(json.dumps(episode))
    job = tmp_path / 'job.json'
    job.write_text(json.dumps({'id': 'test', 'container_output': str(tmp_path),
                               'cases': [{'seed': seed, 'asset': 'test'}]}))
    monkeypatch.setattr(analysis, 'read_arm_joint_limits', lambda _, **kw: np.array([[-3., 3.]] * 6))
    def must_not_load(*args, **kwargs):
        raise AssertionError('A zero-frame setup has no physical state table to load')
    monkeypatch.setattr(dataset, 'load_control_record', must_not_load)
    result = analysis.extract_job(job)
    assert len(result['rows']) == 1
    assert not result['rows'][0]['comfortable_capture_setup']
    assert not result['rows'][0]['physical_endpoint_verified']
    assert result['rows'][0]['observed_outcome'] == 'initialization_or_setup'


@pytest.fixture
def arch(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    stage = Usd.Stage.CreateNew(str(source / 'object.usda'))
    root = UsdGeom.Xform.Define(stage, '/Object').GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(.05)
    mass.CreateCenterOfMassAttr().Set((0., 0., .005))
    mass.CreateDiagonalInertiaAttr().Set((2e-5, 3e-5, 4e-5))
    parts = []
    for extents, center in [([.04, .04, .08], [-.06, 0, 0]),
                            ([.04, .04, .08], [.06, 0, 0]),
                            ([.08, .04, .02], [0, 0, .03])]:
        part = trimesh.creation.box(extents=extents)
        part.apply_translation(center)
        parts.append(part)
    for path, part in [('/Object/Scan', trimesh.util.concatenate(parts)),
                       *[(f'/Object/Collision/part_{i}', p) for i, p in enumerate(parts)]]:
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(part.vertices.tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(part.faces))
        mesh.CreateFaceVertexIndicesAttr(part.faces.reshape(-1).tolist())
        mesh.CreateNormalsAttr(part.vertex_normals.tolist())
        mesh.SetNormalsInterpolation('vertex')
        if '/Collision/' in path:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    stage.GetRootLayer().Save()
    return install('test_authored_arch', source, tmp_path / 'installed',
                   {'source_id': 'arch', 'mass_kg': .05}, category='arch', family='geometry',
                   object_zh='拱形', source_group='test', appearance='plain')


def test_installed_planning_boundary_keeps_the_arch_open(arch):
    folder = Path(arch['usd_path']).parent
    mesh = trimesh.Trimesh(np.load(folder / 'collision_support.npy'),
                           np.load(folder / 'collision_faces.npy'), process=False)
    assert mesh.is_volume
    assert mesh.volume == pytest.approx(.16 * .04 * .08 - .08 * .04 * .06, rel=1e-6)
    # An outer convex hull would put a Y-facing surface only 20mm from this point.
    _, distance, _ = trimesh.proximity.closest_point_naive(mesh, [[0, 0, -.01]])
    assert distance[0] > .025
    assert arch['collision_part_count'] == 3


def test_variant_transforms_all_visuals_colliders_and_planning_boundary(arch, tmp_path):
    from scipy.spatial.transform import Rotation
    scale = np.array([1.08, .94, 1.02])
    rotation = Rotation.from_euler('xyz', [20, -35, 40], degrees=True).as_matrix()
    params = dict(scale_xyz=scale.tolist(), canonical_rotation=rotation.tolist(),
                  texture_rgb_multiplier=[1, 1, 1], roughness=.6,
                  asset_admission_policy='test')
    variant = materialize_variant(arch, 1, root=tmp_path / 'variants', parameters=params)
    source, target = Usd.Stage.Open(arch['usd_path']), Usd.Stage.Open(variant['usd_path'])
    points = np.load(Path(arch['usd_path']).with_name('collision_support.npy'))
    rotated = (points * scale) @ rotation.T
    center = (rotated.min(0) + rotated.max(0)) / 2
    for prim in source.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            old = UsdGeom.Mesh(prim)
            new = UsdGeom.Mesh(target.GetPrimAtPath(prim.GetPath()))
            expected = (np.array(old.GetPointsAttr().Get()) * scale) @ rotation.T - center
            np.testing.assert_allclose(new.GetPointsAttr().Get(), expected, atol=1e-8)
            if old.GetNormalsAttr().Get():
                normal = (np.array(old.GetNormalsAttr().Get()) / scale) @ rotation.T
                normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
                np.testing.assert_allclose(new.GetNormalsAttr().Get(), normal, atol=1e-7)
    np.testing.assert_allclose(np.load(Path(variant['usd_path']).with_name('collision_support.npy')),
                               rotated - center, atol=1e-8)
    assert len([p for p in target.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]) == 3
    mass = UsdPhysics.MassAPI(target.GetDefaultPrim())
    np.testing.assert_allclose(mass.GetCenterOfMassAttr().Get(),
                               (np.array([0, 0, .005]) * scale) @ rotation.T - center, atol=1e-8)
    native_inertia = np.diag([2e-5, 3e-5, 4e-5])
    moment = np.eye(3) * (np.trace(native_inertia) / 2) - native_inertia
    moment = rotation @ (moment * scale[:, None] * scale[None, :]) @ rotation.T * scale.prod()
    expected = np.eye(3) * np.trace(moment) - moment
    q = mass.GetPrincipalAxesAttr().Get()
    basis = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
    actual = (basis * np.array(mass.GetDiagonalInertiaAttr().Get())) @ basis.T
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-10)
