"""Independent, episode-constant arm paint shared by all manipulation tasks."""
import colorsys
import hashlib

import numpy as np

VERSION = 1
ORIGINAL_PROBABILITY = .2
ARM_BODIES = tuple(f"link{i:02d}" for i in range(7)) + ("gripperMover", "gripper_link")


def sample_arm_appearance(seed, enabled=True):
    entropy = int.from_bytes(hashlib.sha256(f"arm-paint-v1:{int(seed)}".encode()).digest()[:16], "little")
    rng = np.random.Generator(np.random.PCG64(entropy))
    original = not enabled or bool(rng.random() < ORIGINAL_PROBABILITY)
    descriptor = {"version": VERSION, "enabled": bool(enabled), "original": original}
    if not original:
        descriptor["color"] = list(colorsys.hsv_to_rgb(rng.uniform(), rng.uniform(0, .8), rng.uniform(.15, .9)))
    return descriptor


def validate_arm_appearance(descriptor):
    if descriptor.get("version") != VERSION:
        raise ValueError("Unsupported arm appearance version")
    if not isinstance(descriptor.get("enabled"), bool) or not isinstance(descriptor.get("original"), bool):
        raise ValueError("Invalid arm appearance switches")
    if not descriptor["enabled"] and not descriptor["original"]:
        raise ValueError("Disabled arm randomization must preserve original appearance")
    if not descriptor["original"]:
        color = np.asarray(descriptor["color"])
        if color.shape != (3,) or not np.isfinite(color).all() or (color < 0).any() or (color > 1).any():
            raise ValueError("Invalid arm color")


def prepare_arm_appearance(episode, *, enabled=True, replay=False):
    if "arm_appearance" in episode:
        validate_arm_appearance(episode["arm_appearance"])
    elif not replay:
        episode["arm_appearance"] = sample_arm_appearance(episode["seed"], enabled)


def apply_arm_appearance(stage, robot_path, descriptor):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    validate_arm_appearance(descriptor)
    if descriptor["original"]:
        return
    visuals = [stage.GetPrimAtPath(f"{robot_path}/{name}/visuals") for name in ARM_BODIES]
    visuals = [prim for prim in visuals if prim and any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))]
    if not visuals:
        raise ValueError(f"No arm visual meshes found under {robot_path}")
    material = UsdShade.Material.Define(stage, robot_path + "/ArmAppearance/Paint")
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*descriptor["color"]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.55)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.15)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    for prim in visuals:
        if prim.IsInstanceProxy():
            raise ValueError(f"Arm visual is an instance proxy: {prim.GetPath()}")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)



def isolate_arm_material_bindings(stage, robot_paths):
    """Freeze each clone's original root binding before env0 can affect peers."""
    from pxr import UsdShade
    snapshots = []
    for root in robot_paths:
        for name in ARM_BODIES:
            prim = stage.GetPrimAtPath(f"{root}/{name}/visuals")
            if prim and not prim.IsInstanceProxy():
                relationship = prim.GetRelationship("material:binding")
                snapshots.append((prim, list(relationship.GetTargets()) if relationship else [],
                                  UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(relationship)
                                  if relationship else UsdShade.Tokens.weakerThanDescendants))
    for prim, targets, strength in snapshots:
        relationship = prim.CreateRelationship("material:binding", custom=False)
        relationship.SetTargets(targets)
        UsdShade.MaterialBindingAPI.SetMaterialBindingStrength(relationship, strength)

def configure_door_arm_appearances(args, seeds, recorded=None, recorded_baskets=None):
    """Missing appearance in a replay source means original, regardless of defaults."""
    args.arm_appearances = {}
    args.basket_appearances = {}
    from gr00t.rl.pick.basket_appearance import prepare_appearance

    for row, seed in enumerate(seeds):
        episode = {"seed": int(seed)}
        if recorded_baskets is not None and recorded_baskets[row] is not None:
            episode["basket_appearance"] = recorded_baskets[row]
        prepare_appearance(
            episode,
            enabled=getattr(args, "basket_appearance_randomization", "on") == "on",
            replay=recorded is not None or recorded_baskets is not None,
        )
        if "basket_appearance" in episode:
            args.basket_appearances[int(seed)] = episode["basket_appearance"]
        descriptor = (recorded[row] if recorded is not None else
                      sample_arm_appearance(seed, getattr(args, "arm_color_randomization", "on") == "on"))
        if descriptor is not None:
            validate_arm_appearance(descriptor)
            args.arm_appearances[int(seed)] = descriptor


def apply_door_arm_appearances(args, runner, seeds):
    if getattr(args, "collection_camera_mode", "none") == "none":
        return
    stage = runner.env.sim.stage
    if any(not value["original"] for value in args.arm_appearances.values()):
        isolate_arm_material_bindings(stage, [f"/World/envs/env_{row}/Robot" for row in range(len(seeds))])
    from gr00t.rl.pick.basket_appearance import apply_appearance

    for row, seed in enumerate(seeds):
        descriptor = args.arm_appearances.get(int(seed))
        if descriptor is not None:
            apply_arm_appearance(stage, f"/World/envs/env_{row}/Robot", descriptor)
        basket = args.basket_appearances.get(int(seed))
        if basket is not None:
            apply_appearance(stage, f"/World/envs/env_{row}/Robot", basket)
