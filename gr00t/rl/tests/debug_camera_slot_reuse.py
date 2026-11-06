"""Exercise production RGB readback on real RTX cameras without running a policy."""

import argparse
import ast
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import MethodType, SimpleNamespace


def bind_methods(target, path, names, namespace):
    tree = ast.parse(path.read_text())
    methods = [
        node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in methods} == set(names)
    for node in methods:
        node.decorator_list = []
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    for name in names:
        function = namespace[name]
        static = name in (
            "_activate_rgb_camera_env",
            "_apply_rgb_camera_valid_circle_mask",
            "_reset_rgb_camera_history",
        )
        setattr(target, name, function if static else MethodType(function, target))


def main():
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--switches", type=int, default=40)
    parser.add_argument("--pool-size", type=int, default=2)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--fisheye", action="store_true")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--staggered", action="store_true")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--height", type=int)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.height = args.height or args.resolution
    if args.fisheye:
        args.kit_args += " --enable omni.usd.schema.omni_lens_distortion"
    launcher = AppLauncher(args)
    assert launcher.app.is_running()
    import av
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab.sensors import Camera, CameraCfg
    from PIL import Image

    from gr00t.rl.data_collection.auto_open_writer import StreamingVideoEncoder

    root = Path(__file__).resolve().parents[3]
    source = root / "gr00t/rl/third_party/visual_wholebody_lowlevel/legged_gym"
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device))
    renderer_spec = importlib.util.spec_from_file_location(
        "collection_renderer", source / "utils/isaaclab_app.py"
    )
    renderer_module = importlib.util.module_from_spec(renderer_spec)
    renderer_spec.loader.exec_module(renderer_module)
    renderer_module._capture_renderer_feature_settings(
        SimpleNamespace(
            rtx_reflections=False,
            rtx_translucency=False,
            rtx_subsurface_scattering=False,
            rtx_caustics=False,
            rtx_indirect_diffuse=False,
            rtx_ambient_occlusion=False,
            rtx_direct_lighting_spp=1,
            rtx_reflections_spp=1,
        )
    )
    renderer_module.apply_renderer_feature_settings()
    colors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    count = args.pool_size * 3
    for row in range(count):
        color = colors[(row // args.pool_size) % len(colors)]
        cfg = sim_utils.CuboidCfg(
            size=(8.0, 8.0, 0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                emissive_color=color,
                roughness=1.0,
            ),
        )
        cfg.func(f"/World/Room{row}/Floor", cfg, translation=(row * 64.0, 0.0, -0.05))

    env = SimpleNamespace(sim=sim, dt=0.02, num_envs=count, _rgb_camera_rigs={})
    for name in ("base_0_rgb", "left_wrist_0_rgb"):
        slots = []
        for slot in range(args.pool_size):
            camera = Camera(
                CameraCfg(
                    prim_path=f"/World/RGBCameras/slot{slot}/{name}",
                    height=args.height,
                    width=args.resolution,
                    update_period=0.0,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0),
                )
            )
            slots.append({"mono": camera})
        env._rgb_camera_rigs[name] = {
            "backend": "camera",
            "mode": "mono",
            "sidecar_pool_size": args.pool_size,
            "cameras_by_env": [slots[row % args.pool_size] for row in range(count)],
            "eyes_by_env": [[{"name": "mono"}] for row in range(count)],
        }
    namespace = {"np": np, "torch": torch, "sim_utils": sim_utils}
    bind_methods(env, source / "envs/base/legged_robot.py", ["_activate_rgb_camera_env"], namespace)
    names = [
        "_camera_rgb_to_numpy",
        "_apply_rgb_camera_valid_circle_mask",
        "render_stereo_rgb_camera_rigs",
        "render_stereo_rgb_camera_rigs_batch",
    ]
    bind_methods(env, source / "envs/manip_loco/manip_loco.py", names, namespace)
    if not args.legacy:
        bind_methods(
            env,
            source / "envs/base/legged_robot.py",
            ["_render_rgb_camera_frame", "_reset_rgb_camera_history"],
            namespace,
        )
    bind_methods(
        env, source / "envs/base/legged_robot.py", ["_apply_rgb_camera_lens_calibration"], namespace
    )

    manager_spec = importlib.util.spec_from_file_location(
        "camera_manager", source / "scripts/rgb_camera_debug.py"
    )
    manager_module = importlib.util.module_from_spec(manager_spec)
    manager_spec.loader.exec_module(manager_module)
    manager = manager_module.SimRgbCameraManager.__new__(manager_module.SimRgbCameraManager)
    manager.enabled = True
    manager.env = env
    manager._episode_specs = {row: [] for row in range(count)}
    manager._configured_env_by_slot = {}

    def configure(specs, env_id):
        for rig in env._rgb_camera_rigs.values():
            camera = rig["cameras_by_env"][env_id]["mono"]
            camera._sensor_prims[0].GetFocalLengthAttr().Set(20.0 + env_id)
            if args.fisheye:
                scale = args.resolution / 640.0
                namespace["_apply_rgb_camera_lens_calibration"](
                    camera.cfg.prim_path,
                    dict(
                        projection_type="opencvFisheye",
                        width=args.resolution,
                        height=args.height,
                        fx=float(np.float32((265 + env_id) * scale)),
                        fy=float(np.float32((270 + env_id) * scale)),
                        cx=args.resolution / 2,
                        cy=args.height / 2,
                        distortion_coefficients=[
                            float(np.float32(v)) for v in (-0.24, -0.02, 0.12, -0.05)
                        ],
                    ),
                )

    env.configure_rgb_camera_specs = configure

    def update_pose(self, rig, env_id):
        angle = env_id * 0.23
        rig["cameras"]["mono"].set_world_poses(
            positions=torch.tensor(
                [[env_id * 64.0 + 0.1, 0.2, 3.0]], device=args.device, dtype=torch.float32
            ),
            orientations=torch.tensor(
                [[np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]],
                device=args.device,
                dtype=torch.float32,
            ),
            convention="opengl",
        )

    env._update_rgb_camera_world_poses = MethodType(update_pose, env)
    # The legacy backend uses two app updates; the synchronized backend uses
    # the same production methods with only their render barrier changed.
    if args.legacy:
        for name in ("render_stereo_rgb_camera_rigs", "render_stereo_rgb_camera_rigs_batch"):
            text = (source / "envs/manip_loco/manip_loco.py").read_text()
            if "self._render_rgb_camera_frame(" in text:
                tree = ast.parse(text)
                method = next(
                    n
                    for c in tree.body
                    if isinstance(c, ast.ClassDef)
                    for n in c.body
                    if isinstance(n, ast.FunctionDef) and n.name == name
                )

                class LegacyBarrier(ast.NodeTransformer):
                    def visit_Expr(self, node):
                        if (
                            isinstance(node.value, ast.Call)
                            and isinstance(node.value.func, ast.Attribute)
                            and node.value.func.attr == "_render_rgb_camera_frame"
                        ):
                            return ast.parse(
                                "self.sim.forward()\nself.sim.render()\nself.sim.render()"
                            ).body
                        return node

                method = ast.fix_missing_locations(LegacyBarrier().visit(method))
                exec(
                    compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
                    namespace,
                )
                setattr(env, name, MethodType(namespace[name], env))
    sim.reset()
    renderer_module.apply_renderer_feature_settings()
    initial_time = sim.current_time
    initial_index = sim.current_time_step_index
    stage = sim_utils.get_current_stage()

    def product_count():
        return sum(prim.GetTypeName() == "RenderProduct" for prim in stage.Traverse())

    initial_products = product_count()
    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    samples = []
    snapshots = []
    encoders = {
        (name, slot): StreamingVideoEncoder(
            args.output / f"{name}_slot{slot}.mp4",
            (args.height, args.resolution, 3),
        )
        for name in env._rgb_camera_rigs
        for slot in range(args.pool_size)
    }
    started = time.perf_counter()
    for switch in range(args.switches):
        group = switch % 3
        rows = [
            ((switch // (slot + 1)) % 3 if args.staggered else group) * args.pool_size + slot
            for slot in range(args.pool_size)
        ]
        try:
            if args.single:
                images = {row: manager.render_images(row, update=False) for row in rows}
            else:
                images = manager.render_images_batch(rows)
        except RuntimeError:
            for rig in env._rgb_camera_rigs.values():
                for params in rig.get("render_sync_annotators", {}).values():
                    print("render metadata:", params.get_data(), flush=True)
            raise
        for row, rigs in images.items():
            for name, frames in rigs.items():
                image = frames[0]
                roi = image[
                    args.height // 4 : args.height * 3 // 4,
                    args.resolution // 4 : args.resolution * 3 // 4,
                ].astype(np.float32)
                mean = roi.mean(axis=(0, 1))
                expected = (row // args.pool_size) % 3
                correct = (
                    mean[expected] > 50 and mean[expected] > max(np.delete(mean, expected)) + 50
                )
                sample = dict(
                    switch=switch,
                    env_id=row,
                    camera=name,
                    mean_rgb=mean.tolist(),
                    correct=bool(correct),
                )
                samples.append(sample)
                encoders[name, row % args.pool_size].append(image)
                if not correct:
                    failures.append(sample)
                if row == rows[0] and name == "base_0_rgb" and switch < 12:
                    snapshots.append(Image.fromarray(image.copy()))
        assert sim.current_time == initial_time, (sim.current_time, initial_time)
        assert sim.current_time_step_index == initial_index
        assert product_count() == initial_products
        if switch % 10 == 0:
            print(f"switch={switch} samples={len(samples)} failures={len(failures)}", flush=True)
    decoded_samples = 0
    for key, encoder in encoders.items():
        encoder.close()
        with av.open(str(encoder.path)) as container:
            decoded = list(container.decode(video=0))
        assert len(decoded) == args.switches, (key, len(decoded), args.switches)
        for frame_index, frame in enumerate(decoded):
            image = frame.to_ndarray(format="rgb24")
            mean = image[
                args.height // 4 : args.height * 3 // 4,
                args.resolution // 4 : args.resolution * 3 // 4,
            ].mean(axis=(0, 1))
            group = ((frame_index // (key[1] + 1)) if args.staggered else frame_index) % 3
            if not (mean[group] > 50 and mean[group] > max(np.delete(mean, group)) + 50):
                failures.append(
                    dict(video=str(encoder.path), frame=frame_index, mean_rgb=mean.tolist())
                )
            decoded_samples += 1
    sheet = Image.new("RGB", (args.resolution * 4, args.height * 3))
    for index, image in enumerate(snapshots):
        sheet.paste(image, (index % 4 * args.resolution, index // 4 * args.height))
    sheet.save(args.output / "switch_first_frames.png")
    report = dict(
        samples=len(samples),
        failures=failures,
        legacy=args.legacy,
        fisheye=args.fisheye,
        single=args.single,
        elapsed_s=time.perf_counter() - started,
        physics_time_unchanged=True,
        decoded_samples=decoded_samples,
        active_render_products=product_count(),
        pool_size=args.pool_size,
        resolution=[args.resolution, args.height],
        results=samples,
    )
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in ("results", "failures")}
            | {"failure_count": len(failures)}
        ),
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1 if failures else 0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
