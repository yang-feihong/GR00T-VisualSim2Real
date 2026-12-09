"""Asset diversity must retain identity and agree across rendering, physics and planning."""

import copy
import json
import math
import zipfile
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import torch

from gr00t.rl.pick.asset_library import (
    acquire,
    episode_asset_pool,
    installed_assets,
    materialize_variant,
    safe_extract,
    sample_instances,
    source_entry,
    target_shape_eligible,
    variant_parameters,
)
from gr00t.rl.pick.assets import prepare_mesh_asset, read_asset_metadata
from gr00t.rl.pick.distractors import target_semantics


def test_relocated_asset_rebinds_paths_without_changing_geometry_fingerprint(scan,tmp_path):
    from gr00t.rl.pick.object_benchmark.protocol import source_fingerprint
    old = Path(scan['usd_path']).parent
    fingerprint = source_fingerprint(scan)
    original = (old/'asset.json').read_bytes()
    root = tmp_path/'maintained_assets'
    root.mkdir()
    directory = root/old.name
    old.rename(directory)
    relocated = read_asset_metadata(directory)
    for key,name in [('usd_path','object.usda'),('collision_support_path','collision_support.npy'),
                     ('collision_faces_path','collision_faces.npy')]:
        assert relocated[key] == str(directory/name)
        assert Path(relocated[key]).is_file()
    assert source_fingerprint(relocated) == fingerprint
    assert (directory/'asset.json').read_bytes() == original
    assert installed_assets(root)[0]['usd_path'] == relocated['usd_path']


@pytest.mark.parametrize(
    "size,expected",
    [
        ([0.055, 0.060, 0.065], True),
        ([0.02, 0.02, 0.15], True),
        ([0.016, 0.08, 0.12], True),
        ([0.005, 0.05, 0.05], True),
        ([0.012, 0.09, 0.5], True),
        ([0.09, 0.001, 0.012], True),
        ([0.090001, 0.09, 0.5], False),
        ([0.011999, 0.09, 0.5], False),
        ([0.04, 0.08, 0.16], True),
        ([0.0119, 0.05, 0.076], True),
        ([0.03, 0.08, 0.08], True),
        ([0, 0.03, 0.04], False),
        ([0.11, 0.12, 0.13], False),
        ([0.03, 0.04, float("nan")], False),
    ],
)
def test_target_shapes_require_any_two_dimensions_in_closed_width_interval(size, expected):
    for ordering in permutations(size):
        assert target_shape_eligible(ordering) is expected


@pytest.mark.parametrize("dimensions", [[0.005, 0.05, 0.05], [0.03, 0.04, 0.35], [0.04, 0.08, 0.16]])
def test_import_and_sampling_share_the_same_two_dimension_rule(tmp_path, dimensions):
    import trimesh

    mesh = tmp_path / "source.obj"
    trimesh.creation.box(extents=dimensions).export(mesh)
    asset = prepare_mesh_asset("test_shape", tmp_path / "shape", mesh, provenance={})
    assert target_shape_eligible(asset["size_m"])


def test_randomized_dimensions_obey_the_rule_without_grasp_audit_scales(scan):
    source = {**scan, "size_m": [0.012, 0.09, 0.35], "admitted_scale_xyz": [[9, 9, 9]]}
    for seed in range(100):
        scale = np.asarray(variant_parameters(source, seed)["scale_xyz"])
        assert target_shape_eligible(np.asarray(source["size_m"]) * scale)


@pytest.fixture
def scan(tmp_path, monkeypatch):
    import trimesh

    from gr00t.rl.pick.settled_poses import catalog
    from scipy.spatial.transform import Rotation
    original=catalog.classes_for_asset
    from gr00t.rl.pick.settled_poses import sampling
    original_sampling=sampling.sampling_for_asset
    monkeypatch.setattr(sampling,'sampling_for_asset',lambda a,e:dict(sampling_id='fixture',groups=[dict(group_id=str(i),label=str(i),class_ids=[i],probability=1./len(e['classes'])) for i in range(len(e['classes']))]) if a['name']=='test_apple' else original_sampling(a,e))
    rotations=Rotation.from_euler('xy',[[0,0],[180,0],[90,0],[-90,0],[0,90],[0,-90]],degrees=True).as_matrix()
    groups=[{'class_id':i,'rotation':r.tolist(),'up_native':r[2].tolist()} for i,r in enumerate(rotations)]
    monkeypatch.setattr(catalog,'classes_for_asset',lambda asset: {'classes':groups,'catalog_id':'fixture'} if asset['name']=='test_apple' else original(asset))
    directory = tmp_path / "test_apple"
    directory.mkdir()
    mesh_path = directory / "source.obj"
    trimesh.creation.box(extents=[0.055, 0.060, 0.065]).export(mesh_path)
    return prepare_mesh_asset(
        "test_apple",
        directory,
        mesh_path,
        provenance={"category": "apple", "instance_id": "test_apple", "archive_sha256": "test"},
    )


def test_category_balanced_instance_selection_is_seed_local():
    assets = [{"name": f"apple{i}", "category": "apple"} for i in range(20)]
    assets += [{"name": "lemon", "category": "lemon"}]
    first = sample_instances(assets, 1700)
    assert [a["category"] for a in first] == ["apple", "lemon"]
    np.random.seed(99)
    np.random.rand(100)
    assert sample_instances(assets, 1700) == first
    assert len({sample_instances(assets, seed)[0]["name"] for seed in range(100)}) > 10


def test_unreviewed_instance_cannot_poison_the_category_pool(scan, monkeypatch):
    from gr00t.rl.pick import asset_library
    unreviewed = {**scan, 'name': 'unreviewed_fixture', 'instance_id': 'unreviewed_fixture'}
    monkeypatch.setattr(asset_library, 'installed_assets', lambda root: [unreviewed, scan])
    for seed in range(10):
        pool = episode_asset_pool(seed)
        assert [a['name'] for a in pool] == [scan['name']]


def test_explicit_unreviewed_instance_reports_its_missing_review(scan, monkeypatch):
    from gr00t.rl.pick import asset_library
    from gr00t.rl.pick.settled_poses.catalog import MissingSettledPoseCatalog
    unreviewed = {**scan, 'name': 'unreviewed_fixture', 'instance_id': 'unreviewed_fixture'}
    monkeypatch.setattr(asset_library, 'installed_assets', lambda root: [unreviewed, scan])
    with pytest.raises(MissingSettledPoseCatalog, match='unreviewed_fixture'):
        episode_asset_pool(0, names=['unreviewed_fixture'])


def test_randomization_is_repeatable_varies_across_seeds_and_preserves_identity(scan):
    original = copy.deepcopy(scan)
    a = variant_parameters(scan, 1700)
    assert a == variant_parameters(scan, 1700)
    assert a != variant_parameters(scan, 1701)
    assert a != variant_parameters(scan, 1700, 1)
    assert np.max(np.abs(np.asarray(a["scale_xyz"]) - 1)) < 0.15
    assert np.min(a["texture_rgb_multiplier"]) >= 0.88
    assert scan == original


def test_legacy_grasp_admitted_scales_do_not_restrict_variants(scan):
    bank = [[0.91, 0.93, 0.95], [0.96, 0.98, 0.97]]
    asset = {**scan, "admitted_scale_xyz": bank}
    for seed in range(20):
        assert variant_parameters(asset, seed) == variant_parameters(scan, seed)


def test_legacy_joint_grasp_bank_does_not_restrict_resting_faces_or_scales(scan):
    rotation = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    bank = [
        {"scale_xyz": [0.91, 0.93, 0.95], "poses": [{"rotation": np.eye(3).tolist()}]},
        {"scale_xyz": [1.03, 1.02, 1.01], "poses": [{"rotation": rotation}]},
    ]
    asset = {**scan, "supported_placement_shapes": bank}
    for seed in range(20):
        assert variant_parameters(asset, seed) == variant_parameters(scan, seed)


def test_both_tasks_ignore_legacy_grasp_banks_and_materialize_identical_variants(scan, tmp_path):
    generic = [{"scale_xyz": [0.91, 0.93, 0.95], "poses": [{"rotation": np.eye(3).tolist()}]}]
    basket = [{"scale_xyz": [1.03, 1.02, 1.01], "poses": [{"rotation": np.eye(3).tolist()}]}]
    source = {
        **scan,
        "supported_placement_shapes": generic,
        "placement_profiles": {"basket": {"supported_shapes": basket}},
    }
    Path(scan["usd_path"]).with_name("asset.json").write_text(json.dumps(source))
    external = variant_parameters(source, 1700)
    params = variant_parameters(source, 1700, placement_profile="basket")
    assert external == params == variant_parameters(scan, 1700)
    preview = episode_asset_pool(1700, root=tmp_path, placement_profile="basket")[0]
    actual = materialize_variant(preview, 0, root=tmp_path)
    assert actual["randomization"] == params
    assert actual["size_m"] == pytest.approx(preview["size_m"])
    assert actual["mass_kg"] == pytest.approx(preview["mass_kg"])
    assert variant_parameters(source, 1700) == external
    assert episode_asset_pool(1700, root=tmp_path) == episode_asset_pool(
        1700, root=tmp_path, placement_profile="basket"
    )


def test_missing_or_empty_basket_profile_never_excludes_dimension_eligible_assets(scan, tmp_path):
    source = {**scan, "enabled": False, "supported_placement_shapes": [],
              "placement_profiles": {"basket": {"supported_shapes": []}}}
    Path(scan["usd_path"]).with_name("asset.json").write_text(json.dumps(source))
    assert variant_parameters(source, 1700, placement_profile="basket") == variant_parameters(scan, 1700)
    assert installed_assets(tmp_path) == [source]
    assert episode_asset_pool(1700, root=tmp_path, placement_profile="basket") == episode_asset_pool(
        1700, root=tmp_path
    )


def test_offline_placement_support_is_identical_to_the_materialized_asset(tmp_path,monkeypatch):
    import trimesh

    from gr00t.rl.pick.grasp_quality import load_grasp_support
    from gr00t.rl.pick.supported_asset_audit import baked_pose_support

    directory = tmp_path / "dense_apple"
    directory.mkdir()
    mesh = trimesh.creation.icosphere(subdivisions=3)
    mesh.apply_scale([0.0275, 0.03, 0.0325])
    mesh_path = directory / "source.obj"
    mesh.export(mesh_path)
    scan = prepare_mesh_asset("dense_apple", directory, mesh_path, provenance={"category": "apple"})
    rotation = trimesh.transformations.euler_matrix(0.4, 0.7, -0.2)[:3, :3]
    source = {**scan, "stable_placement_rotations": [rotation.tolist()]}
    from gr00t.rl.pick.settled_poses import catalog
    monkeypatch.setattr(catalog,"classes_for_asset",lambda a:{"classes":[{"class_id":0,"rotation":rotation.tolist(),"up_native":rotation[2].tolist()}],"catalog_id":"geometry_fixture"})
    from gr00t.rl.pick.settled_poses import sampling
    monkeypatch.setattr(sampling,'sampling_for_asset',lambda a,e:dict(sampling_id='fixture',groups=[dict(group_id='one',label='one',class_ids=[0],probability=1.)]))
    params = variant_parameters(source, 1700)
    actual = materialize_variant(source, 1700, root=tmp_path)
    directory = Path(source["usd_path"]).parent
    points = np.load(directory / "collision_support.npy") * params["scale_xyz"]
    faces = np.load(directory / "collision_faces.npy")
    audited = baked_pose_support(points, faces, np.asarray(params["canonical_rotation"]), "cpu")
    loaded = load_grasp_support(actual["usd_path"], "cpu")
    assert len(loaded) > 384
    torch.testing.assert_close(audited, loaded, rtol=0, atol=0)
    assert len(loaded) == len(points) + 4 * len(faces)
    original_vertices = np.load(Path(actual["usd_path"]).with_name("collision_support.npy"))
    torch.testing.assert_close(
        loaded[: len(points)], torch.as_tensor(original_vertices), rtol=0, atol=0
    )


def test_no_infinite_plane_solution_does_not_disable_furniture_edge_assets(scan, tmp_path):
    source = {**scan, "enabled": True, "supported_placement_shapes": []}
    Path(scan["usd_path"]).with_name("asset.json").write_text(json.dumps(source))
    preview = episode_asset_pool(1700, root=tmp_path)[0]
    from gr00t.rl.pick.object_admission import POLICY_ID
    assert preview["asset_admission_policy"] == POLICY_ID
    asset = materialize_variant(preview, 0, root=tmp_path)
    assert asset["enabled"]
    assert asset["asset_admission_policy"] == POLICY_ID
    assert installed_assets(tmp_path) == [source]


def test_oversized_asset_is_excluded_even_when_legacy_metadata_marks_it_enabled(scan, tmp_path):
    path = Path(scan["usd_path"]).with_name("asset.json")
    metadata = {**scan, "enabled": True, "size_m": [0.12, 0.095, 0.016]}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="No installed pick assets"):
        installed_assets(tmp_path)
    assert len(installed_assets(tmp_path, include_disabled=True)) == 1


def test_visual_collider_mass_and_planner_hull_use_identical_variant(scan, tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    asset = materialize_variant(scan, 1700, root=tmp_path)
    assert materialize_variant(scan, 1700, root=tmp_path) == asset
    scale = np.asarray(asset["randomization"]["scale_xyz"])
    directory = Path(asset["usd_path"]).parent
    hull = np.load(directory / "collision_support.npy")
    source_hull = np.load(Path(scan["usd_path"]).with_name("collision_support.npy"))
    expected = (source_hull * scale) @ np.asarray(asset["randomization"]["canonical_rotation"]).T
    expected -= (expected.min(0) + expected.max(0)) / 2
    np.testing.assert_allclose(hull, expected, atol=1e-8)
    stage = Usd.Stage.Open(asset["usd_path"])
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Object/Scan"))
    points = np.asarray(mesh.GetPointsAttr().Get())
    np.testing.assert_allclose(points.ptp(0), asset["size_m"], atol=1e-8)
    assert mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Object")).GetMassAttr().Get()
    assert mass == pytest.approx(scan["mass_kg"] * scale.prod())
    assert asset["mass_kg"] == pytest.approx(mass)
    assert asset["source_instance_id"] == scan["instance_id"]
    assert not (directory / "albedo.png").exists()
    assert installed_assets(tmp_path) == [scan]


def test_pool_defers_geometry_work_until_only_chosen_assets_are_materialized(scan, tmp_path):
    pool = episode_asset_pool(1700, root=tmp_path)
    assert len(pool) == 1
    assert not (tmp_path / ".variants").exists()
    asset = materialize_variant(pool[0], 999, root=tmp_path)
    np.testing.assert_allclose(asset["size_m"], pool[0]["size_m"], atol=1e-8)
    assert "_variant_source" not in asset
    assert asset["randomization"] == variant_parameters(scan, 1700, 0)


def test_legacy_resting_rotation_is_ignored_but_preview_and_both_meshes_still_match(scan, tmp_path):
    from pxr import Usd, UsdGeom

    angle = 0.37
    rotation = [
        [1, 0, 0],
        [0, math.cos(angle), -math.sin(angle)],
        [0, math.sin(angle), math.cos(angle)],
    ]
    source = {**scan, "stable_placement_rotations": [rotation]}
    Path(scan["usd_path"]).with_name("asset.json").write_text(json.dumps(source))
    preview = episode_asset_pool(1700, root=tmp_path)[0]
    asset = materialize_variant(preview, 0, root=tmp_path)
    assert asset["randomization"]["canonical_rotation"] != rotation
    stage = Usd.Stage.Open(asset["usd_path"])
    visual = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/Object/Scan")).GetPointsAttr().Get())
    hull = np.load(Path(asset["usd_path"]).with_name("collision_support.npy"))
    np.testing.assert_allclose(preview["size_m"], asset["size_m"], atol=2e-8)
    np.testing.assert_allclose(
        asset["intrinsic_size_m"], np.asarray(scan["size_m"]) * asset["randomization"]["scale_xyz"]
    )
    np.testing.assert_allclose(hull.min(0), visual.min(0), atol=2e-8)
    np.testing.assert_allclose(hull.max(0), visual.max(0), atol=2e-8)
    np.testing.assert_allclose(hull.min(0) + hull.max(0), 0, atol=2e-8)


def test_variant_parameters_are_recorded_in_target_semantics(scan, tmp_path):
    asset = materialize_variant(scan, 1700, root=tmp_path)
    target = target_semantics({"asset": asset, "support_type": "floor"})
    assert target["object_category"] == "apple"
    assert target["source_instance_id"] == "test_apple"
    assert target["variant_id"] == asset["variant_id"]
    assert target["randomization"] == asset["randomization"]
    assert target["size_m"] == asset["size_m"]


def test_archive_cannot_escape_destination(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("../escaped", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, tmp_path / "extract")
    assert not (tmp_path / "escaped").exists()


def test_original_gso_license_is_required_before_conversion(tmp_path):
    entry = source_entry({"source": "gso", "model": "bad", "category": "toy"})
    directory = tmp_path / ".downloads" / entry["name"]
    directory.mkdir(parents=True)
    with zipfile.ZipFile(directory / "source.zip", "w") as out:
        out.writestr("metadata.pbtxt", 'license: "unknown"')
    with pytest.raises(ValueError, match="CC BY 4.0"):
        acquire(entry, tmp_path)
    assert not (tmp_path / entry["name"] / "asset.json").exists()


def test_excluded_scan_cannot_remain_enabled_after_annotation_sync(tmp_path):
    entry = source_entry(
        {
            "source": "gso",
            "model": "two_objects",
            "category": "toy car",
            "exclude_reason": "two separate cars",
        }
    )
    directory = tmp_path / entry["name"]
    directory.mkdir()
    (directory / "asset.json").write_text(json.dumps({"name": entry["name"], "enabled": True}))
    assert not acquire(entry, tmp_path)["enabled"]


def test_impossible_source_cannot_be_rescued_by_rescaling(tmp_path):
    import trimesh

    mesh = tmp_path / "huge.obj"
    trimesh.creation.box(extents=[1, 1, 1]).export(mesh)
    with pytest.raises(ValueError, match="not a small graspable"):
        prepare_mesh_asset("huge", tmp_path, mesh, provenance={})
