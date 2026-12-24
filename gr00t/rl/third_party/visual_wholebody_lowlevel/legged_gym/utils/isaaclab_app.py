from __future__ import annotations
from gr00t.rl.startup_timing import startup_methods, enabled, get_startup_timing

import os
import sys
import argparse

import torch

_simulation_app = None

_VIEWPORT_DISPLAY_FPS = 1 << 0
_VIEWPORT_DISPLAY_RESOLUTION = 1 << 3
_VIEWPORT_DISPLAY_MESH = 1 << 10
_VIEWPORT_DISPLAY_DEV_MEM = 1 << 13
_VIEWPORT_DISPLAY_HOST_MEM = 1 << 14
_VIEWPORT_PERFORMANCE_HUD_OPTIONS = (
    _VIEWPORT_DISPLAY_FPS
    | _VIEWPORT_DISPLAY_RESOLUTION
    | _VIEWPORT_DISPLAY_MESH
    | _VIEWPORT_DISPLAY_DEV_MEM
    | _VIEWPORT_DISPLAY_HOST_MEM
)
_RENDERER_MULTI_GPU_KIT_ARGS = (
    "--/renderer/multiGpu/enabled=true",
    "--/renderer/multiGPU/enabled=true",
    "--/renderer/multiGpu/autoEnable=true",
    "--/renderer/multiGPU/autoEnable=true",
)
_ISAACSIM_CAMERA_EXTENSION = "isaacsim.sensors.camera"
_renderer_feature_settings = None
# The balanced replay profile is shared by online, DAgger and camera replay.
# Pin the image-quality settings too, so SDK fallback cannot silently add noise.
_REPLAY_IMAGE_QUALITY_SETTINGS = {
    "/rtx/post/aa/op": 3,  # DLSS, the SDK's default anti-aliasing mode.
    "/rtx/post/dlss/execMode": 1,
    "/rtx-transient/dldenoiser/enabled": True,
    "/rtx-transient/dlssg/enabled": False,
    "/rtx/reflections/denoiser/enabled": True,
    "/rtx/indirectDiffuse/denoiser/enabled": True,
    "/rtx/ambientOcclusion/denoiserMode": 1,
}


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {value!r}")


def add_app_launcher_args(parser):
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True)
    if "--no-headless" not in parser._option_string_actions:
        parser.add_argument("--no-headless", dest="headless", action="store_false", default=argparse.SUPPRESS)
    renderer_group = parser.add_argument_group("RTX renderer features")
    # Match visual_wholebody's teleop and VLA launcher profile for every task.
    renderer_group.add_argument("--rtx_reflections", type=_parse_bool, default=True)
    renderer_group.add_argument("--rtx_translucency", type=_parse_bool, default=True)
    renderer_group.add_argument("--rtx_subsurface_scattering", type=_parse_bool, default=True)
    renderer_group.add_argument("--rtx_caustics", type=_parse_bool, default=True)
    renderer_group.add_argument("--rtx_indirect_diffuse", type=_parse_bool, default=True)
    renderer_group.add_argument("--rtx_ambient_occlusion", type=_parse_bool, default=True)
    renderer_group.add_argument("--rtx_direct_lighting_spp", type=int, default=2)
    renderer_group.add_argument("--rtx_reflections_spp", type=int, default=2)


def load_rgb_camera_specs(config_path):
    if not config_path:
        return None
    from legged_gym.scripts.rgb_camera_debug import (
        load_rgb_camera_config,
        rgb_camera_specs_from_config,
    )

    return rgb_camera_specs_from_config(load_rgb_camera_config(config_path))


def _rgb_camera_config_requires_isaacsim_camera_extension(config_path: str) -> bool:
    try:
        parsed = load_rgb_camera_specs(config_path)
    except Exception:
        return False
    return bool(
        parsed
        and parsed["enabled"]
        and any(camera.get("projection_type") == "opencvFisheye" for camera in parsed["cameras"])
    )


def _enable_viewport_performance_hud(args):
    if bool(args.headless):
        return
    args.display_options = _VIEWPORT_PERFORMANCE_HUD_OPTIONS


def _enable_renderer_multi_gpu(args):
    visible_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    renderer_gpu_count = max(int(visible_gpu_count), 1)
    device = str(args.device)
    active_gpu = int(device.split(":")[-1]) if device.startswith("cuda:") else 0
    args.multi_gpu = True
    for setting_arg in _RENDERER_MULTI_GPU_KIT_ARGS:
        if setting_arg not in sys.argv:
            sys.argv.append(setting_arg)
    for setting_arg in (
        f"--/renderer/multiGpu/maxGpuCount={renderer_gpu_count}",
        f"--/renderer/multiGPU/maxGpuCount={renderer_gpu_count}",
        f"--/renderer/activeGpu={active_gpu}",
    ):
        if setting_arg not in sys.argv:
            sys.argv.append(setting_arg)


def _kit_extension_enabled_in_argv(extension_name: str) -> bool:
    for idx, arg in enumerate(sys.argv):
        if arg == "--enable" and idx + 1 < len(sys.argv) and sys.argv[idx + 1] == extension_name:
            return True
        if arg == f"--enable={extension_name}":
            return True
    return False


def _enable_required_camera_extension(args):
    if (
        _rgb_camera_config_requires_isaacsim_camera_extension(args.rgb_camera_config)
        and not _kit_extension_enabled_in_argv(_ISAACSIM_CAMERA_EXTENSION)
    ):
        sys.argv.extend(["--enable", _ISAACSIM_CAMERA_EXTENSION])


def _sync_headless_env(args):
    os.environ["HEADLESS"] = "1" if bool(args.headless) else "0"


def _show_viewport_performance_hud():
    try:
        import carb.settings

        settings = carb.settings.get_settings()
        settings.set("/persistent/app/viewport/displayOptions", _VIEWPORT_PERFORMANCE_HUD_OPTIONS)
        settings.set("/app/viewport/displayOptions", _VIEWPORT_PERFORMANCE_HUD_OPTIONS)
    except Exception as exc:
        print(f"[viewer][warn] failed to set viewport display options: {exc}")


def _disable_viewport_updates_in_headless(args):
    if not bool(args.headless):
        return

    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
    except Exception as exc:
        print(f"[viewer][warn] failed to disable viewport updates in headless mode: {exc}")


def _apply_renderer_multi_gpu_settings():
    try:
        import carb.settings

        settings = carb.settings.get_settings()
        visible_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
        renderer_gpu_count = max(int(visible_gpu_count), 1)
        for setting_path in (
            "/renderer/multiGpu/enabled",
            "/renderer/multiGpu/autoEnable",
            "/renderer/multiGPU/enabled",
            "/renderer/multiGPU/autoEnable",
        ):
            settings.set(setting_path, True)
        for setting_path in (
            "/renderer/multiGpu/maxGpuCount",
            "/renderer/multiGPU/maxGpuCount",
        ):
            settings.set(setting_path, renderer_gpu_count)
        print(f"[renderer] requested multi-GPU rendering with maxGpuCount={renderer_gpu_count}")
    except Exception as exc:
        print(f"[renderer][warn] failed to enable renderer multi-GPU: {exc}")


def _capture_renderer_feature_settings(args):
    global _renderer_feature_settings
    direct_spp = int(args.rtx_direct_lighting_spp)
    reflections_spp = int(args.rtx_reflections_spp)
    if direct_spp < 1 or reflections_spp < 1:
        raise ValueError("RTX samples per pixel must be at least 1")
    _renderer_feature_settings = {
        **_REPLAY_IMAGE_QUALITY_SETTINGS,
        "/rtx/reflections/enabled": bool(args.rtx_reflections),
        "/rtx/translucency/enabled": bool(args.rtx_translucency),
        "/rtx/raytracing/subsurface/enabled": bool(args.rtx_subsurface_scattering),
        "/rtx/caustics/enabled": bool(args.rtx_caustics),
        "/rtx/indirectDiffuse/enabled": bool(args.rtx_indirect_diffuse),
        "/rtx/ambientOcclusion/enabled": bool(args.rtx_ambient_occlusion),
        "/rtx/directLighting/sampledLighting/samplesPerPixel": direct_spp,
        "/rtx/reflections/sampledLighting/samplesPerPixel": reflections_spp,
    }


def apply_renderer_feature_settings():
    """Reapply requested RTX features after SimulationContext loads its preset."""
    if _renderer_feature_settings is None:
        return
    try:
        import carb.settings

        settings = carb.settings.get_settings()
        for setting_path, value in _renderer_feature_settings.items():
            settings.set(setting_path, value)
        for setting_path, value in _renderer_feature_settings.items():
            if settings.get(setting_path) != value:
                raise RuntimeError(f"RTX setting did not persist: {setting_path}")
        labels = {
            "/rtx/reflections/enabled": "reflections",
            "/rtx/translucency/enabled": "translucency",
            "/rtx/raytracing/subsurface/enabled": "subsurface_scattering",
            "/rtx/caustics/enabled": "caustics",
            "/rtx/indirectDiffuse/enabled": "indirect_diffuse",
            "/rtx/ambientOcclusion/enabled": "ambient_occlusion",
            "/rtx/directLighting/sampledLighting/samplesPerPixel": "direct_lighting_spp",
            "/rtx/reflections/sampledLighting/samplesPerPixel": "reflections_spp",
        }
        summary = ", ".join(f"{labels.get(path, path)}={value}" for path, value in _renderer_feature_settings.items())
        print(f"[renderer] applied RTX camera settings: {summary}")
    except Exception as exc:
        raise RuntimeError("Failed to apply required RTX camera settings") from exc


def renderer_feature_settings_snapshot():
    """Record the same effective quality settings for replay and online data."""
    if _renderer_feature_settings is None:
        return {}
    import carb.settings
    settings = carb.settings.get_settings()
    actual = {path: settings.get(path) for path in _renderer_feature_settings}
    if actual != _renderer_feature_settings:
        raise RuntimeError('RTX camera settings changed after shared replay profile was applied')
    return actual


def _rgb_camera_config_has_enabled_cameras(config_path: str) -> bool:
    try:
        parsed = load_rgb_camera_specs(config_path)
    except Exception:
        return bool(config_path)
    return bool(parsed and parsed["enabled"] and len(parsed["cameras"]) > 0)


def _configure_render_diagnostic_backend(args):
    """Route native scopes to CPU as well as the existing profiling backend."""
    if not enabled() or os.environ.get('AUTO_OPEN_RENDER_DIAGNOSTICS', '1') != '1':
        return
    tokens = str(getattr(args, 'kit_args', '') or '').split()
    prefix = '--/app/profilerBackend='
    supplied = [value[len(prefix):] for value in list(sys.argv)+tokens if value.startswith(prefix)]
    backends = supplied[-1].strip('[]').replace('"', '').replace("'", '').split(',') if supplied else ['nvtx']
    backends = list(dict.fromkeys(['cpu']+[name for name in backends if name]))
    tokens = [value for value in tokens if not value.startswith(prefix)]
    tokens.append(prefix+'['+','.join(backends)+']')
    for name in ('/app/profileFromStart', '/profiler/enabled', '/profiler/gpu'):
        key='--'+name+'='
        if not any(value.startswith(key) for value in list(sys.argv)+tokens):
            tokens.append(key+'true')
    args.kit_args = ' '.join(tokens)
    get_startup_timing().mark('render_profiler_launch', backends=backends, kit_args=args.kit_args)


def launch_app(args):
    global _simulation_app
    if _simulation_app is None:
        from isaaclab.app import AppLauncher

        needs_cameras = (
            _rgb_camera_config_has_enabled_cameras(args.rgb_camera_config)
            or bool(args.record_video)
            or bool(args.xr_publish_rgb_camera)
        )
        from gr00t.rl.apps.graphics_runtime import prepare_graphics_runtime
        prepare_graphics_runtime(needs_cameras=needs_cameras or bool(getattr(args, 'enable_cameras', False)))
        if needs_cameras and hasattr(args, "enable_cameras"):
            args.enable_cameras = True
        _capture_renderer_feature_settings(args)
        _sync_headless_env(args)
        _enable_required_camera_extension(args)
        _enable_viewport_performance_hud(args)
        _enable_renderer_multi_gpu(args)
        _configure_render_diagnostic_backend(args)
        with startup_methods(((AppLauncher, ('_config_resolution','_create_app','_load_extensions',
                                '_set_rendering_mode_settings'), 'kit.launcher'),)):
            _simulation_app = AppLauncher(args).app
        _apply_renderer_multi_gpu_settings()
        _disable_viewport_updates_in_headless(args)
        if not bool(args.headless):
            _show_viewport_performance_hud()
    return _simulation_app
