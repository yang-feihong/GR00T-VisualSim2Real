"""Collision publishing must preserve visible CAD, ownership and units."""
import json

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from gr00t.rl.scene.collision_asset_publication import (
    COLLISION_CHILD, author_collision_child, editable_scene, export_scene, file_sha256,
    explicit_mesh_colliders, planar_orientations,
    verify_source_opinions,
)
from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes


def make_source(path, scale=1., instance=False):
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, scale)
    UsdPhysics.CollisionAPI.Apply(root).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(root).CreateApproximationAttr("none")
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(False)
    matrix = Gf.Matrix4d(1.).SetScale(Gf.Vec3d(-2., .3, 1.7))
    matrix *= Gf.Matrix4d(1.).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 47.))
    matrix *= Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(1200., -312., 1.))
    UsdGeom.Xformable(root).MakeMatrixXform().Set(matrix)
    base = "/Root/Prototype" if instance else "/Root"
    if instance:
        UsdGeom.Xform.Define(stage, base)
    mesh = UsdGeom.Mesh.Define(stage, base + "/Visual")
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.5, .5, 0]], np.float32)
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.int32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr([3] * 4)
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    target = base + "/Visual"
    if instance:
        inst = UsdGeom.Xform.Define(stage, "/Root/Instance").GetPrim()
        inst.GetReferences().AddInternalReference(base)
        inst.SetInstanceable(True)
        target = "/Root/Instance/Visual"
    stage.GetRootLayer().Save()
    return target, points, faces


def centered_geometry(prim, points, scale):
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    world = (points.astype(float) @ matrix[:3, :3] + matrix[3, :3]) * scale
    origin = world.mean(0)
    return (world - origin).astype(np.float32), origin


@pytest.mark.parametrize("scale", [1., .01, 10.])
def test_collision_child_preserves_visual_geometry_axes_and_body(tmp_path, scale):
    source = tmp_path / "source.usda"
    path, points, faces = make_source(source, scale)
    pristine, stage = Usd.Stage.Open(str(source)), editable_scene(source)
    original = pristine.GetPrimAtPath(path)
    vertices, origin = centered_geometry(original, points, scale)
    result = author_collision_child(stage, original, vertices,
        np.array([[0, 1, 2], [0, 2, 3]], np.uint32), origin, scale=scale)
    proxy = stage.GetPrimAtPath(path + "/" + COLLISION_CHILD)
    assert np.array_equal(np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get()), points)
    assert not UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get()
    assert [str(p.GetPath()) for p in enabled_collision_meshes(stage)] == [str(proxy.GetPath())]
    assert not proxy.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdGeom.Imageable(proxy).GetVisibilityAttr().Get() == "invisible"
    assert UsdPhysics.MeshCollisionAPI(proxy).GetApproximationAttr().Get() == "none"
    before = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(original))[:3, :3]
    after = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(proxy))[:3, :3]
    assert np.allclose(before, after)
    assert result["exported_vertex_error_m"] + result["source_quantization_m"] < .00005
    assert not original.HasAPI(UsdPhysics.CollisionAPI)  # Source layer untouched.


def test_instance_edit_is_local_and_retains_original_source(tmp_path):
    source = tmp_path / "source.usda"
    path, points, _ = make_source(source, instance=True)
    pristine, stage = Usd.Stage.Open(str(source)), editable_scene(source)
    original = pristine.GetPrimAtPath(path)
    assert original.IsInstanceProxy()
    vertices, origin = centered_geometry(original, points, 1.)
    author_collision_child(stage, original, vertices,
        np.array([[0, 1, 2], [0, 2, 3]], np.uint32), origin, scale=1.)
    assert stage.GetPrimAtPath(path + "/" + COLLISION_CHILD)
    assert not stage.GetPrimAtPath("/Root/Prototype/Visual/" + COLLISION_CHILD)
    assert pristine.GetPrimAtPath(path).IsInstanceProxy()


def test_merge_collections_cannot_keep_original_visual_collision_alive(tmp_path):
    source = tmp_path / "source.usda"
    path, points, _ = make_source(source)
    pristine = Usd.Stage.Open(str(source))
    root = pristine.GetPrimAtPath("/Root")
    root.AddAppliedSchema("PhysxMeshMergeCollisionAPI")
    root.CreateRelationship("collection:collisionmeshes:includes").SetTargets([path])
    pristine.GetRootLayer().Save()
    stage = editable_scene(source)
    result = explicit_mesh_colliders(stage, pristine, [path])
    assert result["disabled_merge_owners"] == ["/Root"]
    assert "PhysxMeshMergeCollisionAPI" not in stage.GetPrimAtPath("/Root").GetMetadata("apiSchemas").GetAppliedItems()
    assert not stage.GetPrimAtPath("/Root").HasAPI(UsdPhysics.CollisionAPI)
    assert stage.GetPrimAtPath("/Root").GetAttribute("physics:collisionEnabled").Get() is True
    vertices, origin = centered_geometry(pristine.GetPrimAtPath(path), points, 1.)
    author_collision_child(stage, pristine.GetPrimAtPath(path), vertices,
                           np.array([[0, 1, 2], [0, 2, 3]], np.uint32), origin, scale=1.)
    assert [str(p.GetPath()) for p in enabled_collision_meshes(stage)] == [path + "/" + COLLISION_CHILD]
    assert "PhysxMeshMergeCollisionAPI" not in stage.GetPrimAtPath(path + "/" + COLLISION_CHILD).GetMetadata("apiSchemas").GetAppliedItems()
    assert root.GetRelationship("collection:collisionmeshes:includes").GetTargets() == [Sdf.Path(path)]


def test_planar_retriangulation_retains_source_collision_sides():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.5, .5, 0]], np.float32)
    original = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.uint32)
    candidate = np.array([[0, 2, 1], [0, 3, 2]], np.uint32)
    faces, action = planar_orientations(vertices, original, candidate)
    assert action == "restored_source_winding"
    assert (np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                     vertices[faces[:, 2]] - vertices[faces[:, 0]])[:, 2] > 0).all()
    faces, action = planar_orientations(vertices, np.concatenate([original, original[:, ::-1]]), candidate)
    assert len(faces) == 4 and action == "preserved_both_source_sides"
    faces, action = planar_orientations(vertices, np.concatenate([candidate, candidate[:, ::-1]]), candidate)
    assert faces is None and action == "oriented_candidate_has_no_reduction"


def test_asset_identity_uses_original_scene_context_after_relocation(tmp_path):
    directory = tmp_path / "kujiale_fixture"
    directory.mkdir()
    (directory / "Textures").mkdir()
    texture = directory / "Textures/normal.png"
    texture.write_bytes(b"texture fixture")
    source = directory / "source.usda"
    make_source(source)
    pristine = Usd.Stage.Open(str(source))
    shader = pristine.DefinePrim("/Root/Looks/Shader", "Shader")
    shader.CreateAttribute("inputs:normal_map_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("C:/legacy/kujiale_fixture/Textures/normal.png"))
    pristine.GetRootLayer().Save()
    moved = editable_scene(source)
    output = tmp_path / "relocated.usda"
    moved.GetRootLayer().Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    verify_source_opinions(pristine, reopened)
    other = directory / "Textures/different.png"
    other.write_bytes(b"texture fixture")
    reopened.GetAttributeAtPath("/Root/Looks/Shader.inputs:normal_map_texture").Set(Sdf.AssetPath(str(other)))
    with pytest.raises(ValueError, match="Original attribute changed"):
        verify_source_opinions(pristine, reopened)


def test_asset_identity_uses_value_layer_beneath_metadata_override(tmp_path):
    directory = tmp_path / "scene"
    (directory / "Meshes").mkdir(parents=True)
    (directory / "Textures").mkdir()
    texture = directory / "Textures/normal.png"
    texture.write_bytes(b"texture fixture")
    child = Usd.Stage.CreateNew(str(directory / "Meshes/mesh.usda"))
    child.DefinePrim("/Root", "Xform")
    child.DefinePrim("/Root/Shader", "Shader").CreateAttribute(
        "inputs:normal", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../Textures/normal.png"))
    child.GetRootLayer().Save()
    source = directory / "source.usda"
    pristine = Usd.Stage.CreateNew(str(source))
    pristine.DefinePrim("/Root", "Xform").GetReferences().AddReference("Meshes/mesh.usda", "/Root")
    attribute = pristine.GetAttributeAtPath("/Root/Shader.inputs:normal")
    attribute.SetDocumentation("Metadata override without a new asset value")
    pristine.GetRootLayer().Save()
    assert attribute.GetPropertyStack()[0].layer == pristine.GetRootLayer()
    assert attribute.Get().resolvedPath == str(texture)
    output = tmp_path / "relocated.usda"
    editable_scene(source).GetRootLayer().Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    verify_source_opinions(pristine, reopened)
    reopened.GetAttributeAtPath("/Root/Shader.inputs:normal").Set(Sdf.AssetPath(str(directory / "other.png")))
    with pytest.raises(ValueError, match="Original attribute changed"):
        verify_source_opinions(pristine, reopened)


def test_export_requires_complete_outputs_and_verifies_collision_count(tmp_path):
    source = tmp_path / "source.usda"
    path, points, faces = make_source(source)
    pristine = Usd.Stage.Open(str(source))
    vertices, origin = centered_geometry(pristine.GetPrimAtPath(path), points, 1.)
    inp = tmp_path / "input.npz"
    np.savez(inp, v=vertices, f=faces.astype(np.uint32), origin=origin)
    np.savez(tmp_path / "override_0000.npz", v=vertices,
             sf=np.array([[0, 1, 2], [0, 2, 3]], np.uint32), origin=origin)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(rows=[dict(rank=0, path=path, input=str(inp))])))
    results = tmp_path / "mesh_results.jsonl"
    results.write_text(json.dumps(dict(rank=0, path=path, status="simplified_validated",
                                      final_triangles=2, observed_maximum_mm=.0001)) + "\n")
    receipt = export_scene(source, manifest, results, tmp_path / "canonical.usdc", release_id="test")
    assert receipt["collision_triangles"] == 2
    reopened = Usd.Stage.Open(str(tmp_path / "canonical.usdc"))
    assert np.array_equal(np.asarray(UsdGeom.Mesh(reopened.GetPrimAtPath(path)).GetPointsAttr().Get()), points)
    assert not Sdf.Layer.FindOrOpen(str(tmp_path / "canonical.usdc")).GetExternalReferences()
    results.write_text("")
    with pytest.raises(ValueError, match="every source Mesh"):
        export_scene(source, manifest, results, tmp_path / "bad.usdc", release_id="test")


def test_prepare_one_creates_and_checks_original_backup(tmp_path, monkeypatch):
    from gr00t.rl.scripts import publish_simplified_scene_bank as publisher
    release, assets = tmp_path / "release", tmp_path / "assets"
    scene = "scene_fixture"
    (release / scene).mkdir(parents=True)
    (assets / scene).mkdir(parents=True)
    source = assets / scene / "start_result_navigation.usd"
    source.write_bytes(b"source opinions")
    source_hash = file_sha256(source)
    (release / "source_manifest.json").write_text(json.dumps(dict(
        release_id="test", scenes=[dict(scene_id=scene, source_sha256=source_hash,
                                       mesh_count_expected=1)])))
    (release / scene / "optimization_status.json").write_text(json.dumps(dict(
        status="optimized", summary="/release/work/fixture/summary.json")))
    calls = []
    def export(*args, **kwargs):
        calls.append(args)
        return dict(source_meshes=1, source_sha256=source_hash,
                    canonical_sha256="candidate", collision_triangles=2)
    monkeypatch.setattr(publisher, "export_scene", export)
    job = (str(release), str(assets), scene)
    assert publisher.prepare_one(job)["status"] == "verified"
    backup = release / scene / "original.usd"
    assert backup.read_bytes() == source.read_bytes()
    backup.write_bytes(b"wrong backup")
    result = publisher.prepare_one(job)
    assert result["status"] == "failed" and "backup differs" in result["error"]
    assert len(calls) == 1


def publication_fixture(tmp_path):
    release, assets = tmp_path / "release", tmp_path / "assets"
    release.mkdir()
    (assets / "door_assets").mkdir(parents=True)
    catalog = assets / "door_assets/runtime_doorways.json"
    catalog.write_text(json.dumps(dict(doorways=[])))
    scenes, hashes, semantic_hashes = [], {}, {}
    for rank in range(262):
        scene = "scene_%04d" % rank
        (assets / scene).mkdir()
        (release / scene).mkdir()
        source = assets / scene / "start_result_navigation.usd"
        source.write_bytes(b"original")
        (release / scene / "original.usd").write_bytes(b"original")
        candidate = release / scene / "canonical.usdc"
        candidate.write_bytes(b"optimized")
        hashes[scene] = file_sha256(candidate)
        (release / scene / "usd_status.json").write_text(json.dumps(
            dict(canonical_sha256=hashes[scene], publication_recipe_version=3)))
        semantic_source = assets / scene / "support_semantics"
        semantic_candidate = release / scene / "support_semantics"
        semantic_source.mkdir()
        semantic_candidate.mkdir()
        (semantic_source / "semantic_index.json").write_text("original labels")
        (semantic_candidate / "semantic_index.json").write_text("refreshed labels")
        (release / scene / "semantic_status.json").write_text(json.dumps(dict(
            verified=True, canonical_sha256=hashes[scene],
            source_files={"semantic_index.json": file_sha256(semantic_source / "semantic_index.json")},
            output_files={"semantic_index.json": file_sha256(semantic_candidate / "semantic_index.json")})))
        semantic_hashes[scene] = file_sha256(release / scene / "semantic_status.json")
        scenes.append(dict(scene_id=scene, source_sha256=file_sha256(source)))
    data = {
        "source_manifest.json": dict(scenes=scenes, release_id="test"),
        "usd_progress.json": dict(verified=262),
        "prepared_catalog.json": dict(doorways=[], compiled_scene_release="test"),
    }
    for name, value in data.items():
        (release / name).write_text(json.dumps(value))
    pending_hash = file_sha256(release / "prepared_catalog.json")
    (release / "catalog_preparation.json").write_text(json.dumps(dict(
        source_catalog_sha256=file_sha256(catalog), prepared_catalog_sha256=pending_hash)))
    (release / "unit_validation.json").write_text(json.dumps(dict(passed=True, code_sha256={})))
    (release / "runtime_validation.json").write_text(json.dumps(dict(passed=True,
        release_id="test", canonical_sha256=hashes, semantic_status_sha256=semantic_hashes,
        prepared_catalog_sha256=pending_hash,
        source_manifest_sha256=file_sha256(release / "source_manifest.json"),
        unit_validation_sha256=file_sha256(release / "unit_validation.json"))))
    return release, assets


def test_publication_rolls_back_entire_bank_after_runtime_failure(tmp_path, monkeypatch):
    from gr00t.rl.scripts.publish_simplified_scene_bank import publish
    release, assets = publication_fixture(tmp_path)
    def reject(*args, **kwargs):
        raise ValueError("runtime check failed")
    monkeypatch.setattr("gr00t.rl.vlnverse_doors.runtime.resolve_records", reject)
    with pytest.raises(ValueError, match="runtime check failed"):
        publish(release, assets)
    assert all(path.read_bytes() == b"original"
               for path in assets.glob("scene_*/start_result_navigation.usd"))
    assert json.loads((assets / "door_assets/runtime_doorways.json").read_text()) == dict(doorways=[])
    assert all(path.read_text() == "original labels"
               for path in assets.glob("scene_*/support_semantics/semantic_index.json"))
    assert not (release / "publication.json").exists()


def test_publication_rejects_stale_runtime_receipt_before_writing(tmp_path):
    from gr00t.rl.scripts.publish_simplified_scene_bank import publish
    release, assets = publication_fixture(tmp_path)
    (release / "scene_0000/canonical.usdc").write_bytes(b"changed after validation")
    with pytest.raises(ValueError, match="does not bind this exact asset bank"):
        publish(release, assets)
    assert all(path.read_bytes() == b"original"
               for path in assets.glob("scene_*/start_result_navigation.usd"))


def test_publication_commits_usds_semantics_catalog_and_backups(tmp_path, monkeypatch):
    from gr00t.rl.scripts.publish_simplified_scene_bank import publish
    release, assets = publication_fixture(tmp_path)
    monkeypatch.setattr("gr00t.rl.vlnverse_doors.runtime.resolve_records", lambda *a, **k: None)
    monkeypatch.setattr("gr00t.rl.scripts.publish_simplified_scene_bank.verify_published_defaults",
                        lambda *a, **k: dict(passed=True))
    receipt = publish(release, assets)
    assert receipt["published"] and receipt["default_resolution_verified"]
    assert all(path.read_bytes() == b"optimized"
               for path in assets.glob("scene_*/start_result_navigation.usd"))
    assert all(path.read_text() == "refreshed labels"
               for path in assets.glob("scene_*/support_semantics/semantic_index.json"))
    assert all(path.read_text() == "original labels"
               for path in release.glob("scene_*/original_support_semantics/semantic_index.json"))
    assert len(list(release.glob("scene_*/original_support_semantics/semantic_index.json"))) == 262
    assert not list(assets.glob("scene_*/support_semantics.previous_*"))
    assert not list(assets.glob("scene_*/support_semantics.publishing"))
    assert json.loads((release / "publication_transaction.json").read_text())["status"] == "committed"


def test_publication_requires_explicit_completion_gate(tmp_path):
    from gr00t.rl.scripts.publish_simplified_scene_bank import publish
    (tmp_path / 'compression_completion_gate.json').write_text(json.dumps({
        'publication_allowed': False,
    }))
    with pytest.raises(ValueError, match='publication forbidden'):
        publish(tmp_path, tmp_path / 'assets')
