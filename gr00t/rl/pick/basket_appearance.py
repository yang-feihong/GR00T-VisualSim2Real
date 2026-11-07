"""Episode-constant visual randomization; never edits collision or physics materials."""

import colorsys
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

VERSION = 1


def prepare_appearance(episode, *, enabled=True, replay=False):
    """Use a private RNG so appearance cannot change scene/layout sampling."""
    if "basket_appearance" in episode:
        validate(episode["basket_appearance"])
        return
    if replay:
        return  # Legacy canonical trajectories keep their original gray basket.
    seed = int(episode["seed"])
    entropy = int.from_bytes(hashlib.sha256(f"basket-appearance-v1:{seed}".encode()).digest()[:16], "little")
    rng = np.random.Generator(np.random.PCG64(entropy))
    original = int.from_bytes(hashlib.sha256(f"basket-original-v1:{seed}".encode()).digest()[:8], "little") % 5 == 0
    descriptor = {"version": VERSION, "enabled": bool(enabled), "original": bool(original or not enabled)}
    if enabled and not original:
        material = str(rng.choice(["plastic", "painted_metal", "metal"]))
        hue, saturation, value = rng.uniform(), rng.uniform(.05, .8), rng.uniform(.22, .88)
        color = np.array(colorsys.hsv_to_rgb(hue, saturation, value))
        descriptor.update(material=material, regions={})
        for region in ("walls", "floor"):
            descriptor["regions"][region] = {
                "color": np.clip(color * (rng.uniform(.65, 1.) if region == "floor" else 1.), 0, 1).tolist(),
                "roughness": float(rng.uniform(.3, .9)),
                "metallic": float(rng.uniform(.5, .85)) if material == "metal" else 0.,
                "pattern": str(rng.choice(["grain", "stripes", "mottled", "woven"])),
                "contrast": float(rng.uniform(.02, .16)),
                "dirt": float(rng.uniform(0, .12)),
                "tile_m": float(rng.uniform(.06, .18)),
                "rotation_deg": float(rng.uniform(0, 180)),
                "texture_seed": int(rng.integers(0, 2**32)),
            }
    episode["basket_appearance"] = descriptor


def validate(descriptor):
    if descriptor.get("version") != VERSION:
        raise ValueError("Unsupported basket appearance version")
    if not isinstance(descriptor.get("enabled"), bool):
        raise ValueError("Basket appearance enabled must be boolean")
    if "original" in descriptor and not isinstance(descriptor["original"], bool):
        raise ValueError("Basket appearance original must be boolean")
    if descriptor["enabled"] and not descriptor.get("original", False):
        for name in ("floor", "walls"):
            r = descriptor["regions"][name]
            values = [*r["color"], r["roughness"], r["metallic"], r["contrast"], r["dirt"], r["tile_m"], r["rotation_deg"]]
            if not np.isfinite(values).all() or len(r["color"]) != 3:
                raise ValueError("Invalid basket appearance values")
            if not all(0 <= v <= 1 for v in [*r["color"], r["roughness"], r["metallic"], r["contrast"], r["dirt"]]) or r["tile_m"] <= 0:
                raise ValueError("Basket appearance outside permitted ranges")
            if r["pattern"] not in ("grain", "stripes", "mottled", "woven"):
                raise ValueError("Unknown basket texture pattern")


def texture_path(region, cache_root=None):
    """Content-addressed cache, atomically published for concurrent render ranks."""
    from PIL import Image

    key = hashlib.sha256(json.dumps([VERSION, region], sort_keys=True).encode()).hexdigest()
    root = Path(cache_root or os.environ.get("AUTO_OPEN_DERIVED_CACHE_ROOT", "/tmp/gr00t-derived")) / "basket_appearance"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.png"
    if not path.exists():
        rng = np.random.default_rng(region["texture_seed"])
        y, x = np.mgrid[:256, :256] / 256.
        grain = rng.normal(0, .3, (256, 256))
        patterns = {
            "grain": grain,
            "stripes": np.sin(x * np.pi * 16),
            "woven": np.sin(x * np.pi * 64) * np.sin(y * np.pi * 64),
            "mottled": np.sin(x * np.pi * 4) * np.cos(y * np.pi * 6) + grain * .3,
        }
        dirt = np.maximum(0, np.sin(x * np.pi * 6 + 1) * np.cos(y * np.pi * 4))
        modulation = 1 + region["contrast"] * patterns[region["pattern"]] - region["dirt"] * dirt
        pixels = np.uint8(np.clip(np.array(region["color"])[None, None] * modulation[..., None], 0, 1) * 255)
        temporary = root / f".{key}.{os.getpid()}.png"
        Image.fromarray(pixels).save(temporary)
        os.replace(temporary, path)
    return path


@lru_cache(maxsize=8)
def _mesh_layout(points_bytes, counts_bytes, indices_bytes):
    points = np.frombuffer(points_bytes, dtype=np.float32).reshape(-1, 3)
    counts = np.frombuffer(counts_bytes, dtype=np.int32)
    indices = np.frombuffer(indices_bytes, dtype=np.int32)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    a, b, c = points[indices[starts]], points[indices[starts + 1]], points[indices[starts + 2]]
    normals = np.cross(b - a, c - a)
    dominant = np.argmax(np.abs(normals), axis=1)
    centroid = np.add.reduceat(points[indices], starts, axis=0) / counts[:, None]
    floor = (dominant == 2) & (centroid[:, 2] < points[:, 2].min() + np.ptp(points[:, 2]) * .25)
    face_axis = np.repeat(dominant, counts)
    corners = points[indices]
    uv = np.where((face_axis == 0)[:, None], corners[:, [1, 2]], corners[:, [0, 2]])
    uv[face_axis == 2] = corners[face_axis == 2][:, [0, 1]]
    return uv.astype(np.float32), np.flatnonzero(floor).astype(np.int32), np.flatnonzero(~floor).astype(np.int32)


def apply_appearance(stage, robot_path, descriptor, cache_root=None):
    """Author visual-only USD opinions once, before rendering starts."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    validate(descriptor)
    if not descriptor["enabled"] or descriptor.get("original", False):
        return
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(robot_path + "/base_link/visuals/back_box"))
    if not mesh or mesh.GetPrim().IsInstanceProxy():
        raise ValueError(f"Basket visual mesh missing or instance proxy: {robot_path}")
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    uv, floor, walls = _mesh_layout(points.tobytes(), counts.tobytes(), indices.tobytes())
    if not len(floor) or not len(walls):
        raise ValueError("Basket visual cannot be partitioned into floor and walls")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(uv))
    UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.partition)
    for name, faces in (("floor", floor), ("walls", walls)):
        region = descriptor["regions"][name]
        material = UsdShade.Material.Define(stage, robot_path + "/BasketAppearance/" + name)
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(region["roughness"])
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(region["metallic"])
        reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("UV"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        transform = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Transform"))
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1 / region["tile_m"]))
        transform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(region["rotation_deg"])
        texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Texture"))
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_path(region, cache_root)))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for axis in ("S", "T"):
            texture.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(transform.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        subset = UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(faces), "materialBind")
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
