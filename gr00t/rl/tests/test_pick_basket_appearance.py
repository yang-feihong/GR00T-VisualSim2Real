"""Appearance changes must be reproducible and isolated from physical scenes."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pytest

from gr00t.rl.robot_control.basket_appearance import apply_appearance, prepare_appearance, texture_path


def test_private_rng_and_replay():
    np.random.seed(123)
    state = np.random.get_state()
    a = {"seed": 300000, "object_position": [1, 2, 3]}
    prepare_appearance(a)
    assert all(np.array_equal(x, y) for x, y in zip(state, np.random.get_state()))
    b = {"seed": 300000}
    prepare_appearance(b)
    assert a["basket_appearance"] == b["basket_appearance"]
    c = {"seed": 300001}
    prepare_appearance(c)
    assert c["basket_appearance"] != b["basket_appearance"]
    recorded = copy.deepcopy(a)
    prepare_appearance(a, enabled=False, replay=True)
    assert a == recorded
    legacy = {"seed": 10}
    prepare_appearance(legacy, replay=True)
    assert legacy == {"seed": 10}
    prepare_appearance(legacy, enabled=False)
    assert not legacy["basket_appearance"]["enabled"]
    with pytest.raises(ValueError, match="version"):
        prepare_appearance({"basket_appearance": {"version": 999}})


def test_content_addressed_texture(tmp_path):
    from PIL import Image
    a = {"seed": 300000}
    prepare_appearance(a)
    r = a["basket_appearance"]["regions"]["floor"]
    p = texture_path(r, tmp_path)
    data = p.read_bytes()
    p.unlink()
    assert texture_path(r, tmp_path).read_bytes() == data
    assert Image.open(p).size == (256, 256)
    assert texture_path(r, tmp_path).read_bytes() == data


def test_real_usd_visual_only(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    asset = Path(__file__).resolve().parents[1] / "data/robots/b2z1_lab30/b2z1.usd"
    stage = Usd.Stage.Open(str(asset))
    # Use a separate override layer; source USD assets remain read-only.
    stage.SetEditTarget(stage.GetSessionLayer())
    before = {str(p.GetPath()): {a.GetName(): str(a.Get()) for a in p.GetAttributes()} for p in stage.Traverse()}
    relationships = {str(p.GetPath()): {r.GetName(): list(r.GetTargets()) for r in p.GetRelationships()} for p in stage.Traverse()}
    physics = {str(p.GetPath()): p.GetAllMetadata() for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    episode = {"seed": 300000}
    prepare_appearance(episode)
    start = time.perf_counter()
    apply_appearance(stage, "/b2_description", episode["basket_appearance"], tmp_path)
    print("basket visual setup cold_s=", time.perf_counter() - start)
    start = time.perf_counter()
    apply_appearance(stage, "/b2_description", episode["basket_appearance"], tmp_path)
    print("basket visual setup warm_s=", time.perf_counter() - start)
    meshpath = "/b2_description/base_link/visuals/back_box"
    for path, attributes in before.items():
        prim = stage.GetPrimAtPath(path)
        for name, value in attributes.items():
            assert str(prim.GetAttribute(name).Get()) == value, (path, name)
    for path, bindings in relationships.items():
        for name, targets in bindings.items():
            assert stage.GetPrimAtPath(path).GetRelationship(name).GetTargets() == targets
    assert physics == {str(p.GetPath()): p.GetAllMetadata() for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(meshpath))
    subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")
    assert len(subsets) == 2
    faces = [list(s.GetIndicesAttr().Get()) for s in subsets]
    assert all(faces)
    assert sorted(faces[0] + faces[1]) == list(range(len(mesh.GetFaceVertexCountsAttr().Get())))
    assert len(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()) == len(mesh.GetFaceVertexIndicesAttr().Get())
    for subset in subsets:
        material, relationship = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()
        assert material
        assert material.ComputeSurfaceSource()[0]
    # Applying again must not mutate the episode descriptor or add varying state.
    saved = json.dumps(episode, sort_keys=True)
    apply_appearance(stage, "/b2_description", episode["basket_appearance"], tmp_path)
    assert json.dumps(episode, sort_keys=True) == saved


@pytest.mark.parametrize("task,replay,enabled,expected", [
    ("basket", False, "on", True), ("basket", False, "off", False),
    ("basket", True, "on", None), ("external", False, "on", True),
    ("external", False, "off", False), ("external", True, "on", None),
])
def test_preparation_entry_defaults(tmp_path, monkeypatch, task, replay, enabled, expected):
    from gr00t.rl.pick import prepare_batch
    episodes = {300000: {"seed": 300000}}
    monkeypatch.setattr(prepare_batch, f"prepare_{task}_batch", lambda *a, **kw: episodes)
    output = tmp_path / "prepared.json"
    argv = ["prepare_batch", "--seeds", "300000", "--task", task, "--output", str(output)]
    if enabled == "off":
        argv += ["--basket-appearance", "off"]
    if replay:
        argv += ["--replay"]
    monkeypatch.setattr("sys.argv", argv)
    prepare_batch.main()
    episode = json.loads(output.read_text())[0]["episode"]
    if expected is None:
        assert "basket_appearance" not in episode
    else:
        assert episode["basket_appearance"]["enabled"] is expected
    assert json.loads((tmp_path / "seed_300000/episode.json").read_text()) == episode


def test_per_environment_materials_do_not_leak(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdShade
    asset = Path(__file__).resolve().parents[1] / "data/robots/b2z1_lab30/b2z1.usd"
    stage = Usd.Stage.CreateInMemory()
    colors = []
    for row, seed in enumerate((300000, 300001)):
        root = f"/World/envs/env_{row}/Robot"
        UsdGeom.Xform.Define(stage, root).GetPrim().GetReferences().AddReference(str(asset))
        episode = {"seed": seed}
        prepare_appearance(episode)
        apply_appearance(stage, root, episode["basket_appearance"], tmp_path)
        material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(root + "/base_link/visuals/back_box/floor")).ComputeBoundMaterial()
        assert str(material.GetPath()).startswith(root + "/BasketAppearance/")
        texture = UsdShade.Shader(stage.GetPrimAtPath(str(material.GetPath()) + "/Texture"))
        colors.append(str(texture.GetInput("file").Get()))
    assert colors[0] != colors[1]
