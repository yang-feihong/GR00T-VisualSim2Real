"""Camera readback must wait for rendered poses, not just updated USD poses."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace

import numpy as np
import pytest
from gr00t.rl.startup_timing import startup_phase, timed_call, get_startup_timing
from gr00t.rl.render_diagnostics import startup_render_diagnostics

SOURCE = Path(__file__).resolve().parents[1] / (
    "third_party/visual_wholebody_lowlevel/legged_gym/envs/base/legged_robot.py"
)


def test_reset_waits_for_native_readback_metadata_before_updating_shared_sensor():
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name == 'synchronize_rgb_cameras_after_reset')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    events, ready = [], {'value': False}

    def synchronized(rows):
        assert events[-1] == ('pose', 0)
        ready['value'] = True
        events.append(('blocking_render', rows))

    def update(*args, **kwargs):
        if not ready['value']:
            raise TypeError('Native overscan metadata is still None after asynchronous render')
        events.append(('readback',))

    sensor = SimpleNamespace(update=update)
    rig = {'backend': 'camera', 'cameras': {'mono': sensor}}
    env = SimpleNamespace(
        _rgb_camera_rigs={'body': rig, 'shared': rig}, _rgb_camera_requires_reset_sync=True,
        _rgb_camera_reset_sync_count=0, body_names_to_idx={'base_link': 0},
        sim=SimpleNamespace(forward=lambda: events.append(('forward',)),
                            render=lambda: events.append(('asynchronous_render',))),
        _update_rgb_camera_poses_for_env=lambda env_id: events.append(('pose', env_id)),
        _render_rgb_camera_frame=synchronized,
    )
    synchronize = MethodType(namespace['synchronize_rgb_cameras_after_reset'], env)
    synchronize()
    assert events == [('forward',), ('pose', 0), ('blocking_render', [0]), ('readback',)]
    assert env._rgb_camera_reset_sync_count == 1 and not env._rgb_camera_requires_reset_sync
    synchronize()
    assert events[-1] == ('readback',) and env._rgb_camera_reset_sync_count == 1


@pytest.fixture
def renderer(monkeypatch):
    tree = ast.parse(SOURCE.read_text())
    node = next(
        n
        for c in tree.body
        if isinstance(c, ast.ClassDef)
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "_render_rgb_camera_frame"
    )
    namespace = dict(np=np, startup_phase=startup_phase, timed_call=timed_call,
                     startup_render_diagnostics=startup_render_diagnostics,
                     get_startup_timing=get_startup_timing)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    calls = []
    world = np.eye(4)
    world[3, 0] = 64.0
    state = {"block": False, "renders": 0, "lag": 2}
    calibration = {"cameraFocalLength": 24.0, "cameraAperture": [20.0, 20.0]}
    params = SimpleNamespace(
        detach=lambda: calls.append(("detach_params",)),
        attach=lambda paths: calls.append(("attach", paths)),
        get_data=lambda: {
            **calibration,
            "cameraViewTransform": (
                np.linalg.inv(world) if state["renders"] > state["lag"] else np.eye(4)
            ),
        },
    )
    rep = ModuleType("omni.replicator.core")
    rep.AnnotatorRegistry = SimpleNamespace(get_annotator=lambda name: params)
    omni = ModuleType("omni")
    replicator = ModuleType("omni.replicator")
    omni.replicator = replicator
    replicator.core = rep
    pxr = ModuleType("pxr")
    pxr.Usd = SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda: None))
    pxr.UsdGeom = SimpleNamespace(
        Xformable=lambda prim: SimpleNamespace(ComputeLocalToWorldTransform=lambda time: world),
        Camera=lambda prim: SimpleNamespace(
            GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 24.0),
            GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 20.0),
            GetVerticalApertureAttr=lambda: SimpleNamespace(Get=lambda: 20.0),
        ),
    )
    for name, module in (
        ("omni", omni),
        ("omni.replicator", replicator),
        ("omni.replicator.core", rep),
        ("pxr", pxr),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def block(value):
        state["block"] = value
        calls.append(("block", value))

    def render():
        assert state["block"]
        state["renders"] += 1
        calls.append(("render",))

    camera = SimpleNamespace(
        render_product_paths=["/Render/Camera"], _view=SimpleNamespace(prims=[object()])
    )
    rig = {"backend": "camera", "cameras_by_env": [{"mono": camera}] * 2}
    env = SimpleNamespace(
        _rgb_camera_rigs={"wrist": rig},
        _reset_rgb_camera_history=lambda camera: calls.append(("reset",)),
        sim=SimpleNamespace(
            get_block_on_render=lambda: state["block"],
            set_block_on_render=block,
            forward=lambda: calls.append(("forward",)),
            render=render,
        ),
    )
    env.render = MethodType(namespace["_render_rgb_camera_frame"], env)
    return env, rig, calls, state, params, world


def test_stale_render_is_actively_flushed_before_readback(renderer):
    env, _, calls, state, _, _ = renderer
    env._initial_camera_capture_pending = True
    env.render([0])
    assert not env._initial_camera_capture_pending
    assert state["renders"] == 36
    assert not state["block"]
    assert calls[1:3] == [("block", True), ("forward",)]
    assert calls[-1] == ("block", False)


def test_rgb_capture_follows_current_camera_configuration(renderer):
    env, _, calls, state, _, _ = renderer
    state["lag"] = 0
    env.render([0])
    env.render([1])
    assert state["renders"] == 68
    assert len([call for call in calls if call[0] == "attach"]) == 1


def test_unsynchronized_camera_cannot_escape_to_encoder(renderer):
    env, _, _, state, _, _ = renderer
    env._initial_camera_capture_pending = True
    state["lag"] = 100
    with pytest.raises(RuntimeError, match="did not synchronize"):
        env.render([0])
    assert state["renders"] == 8
    assert not state["block"]
    assert env._initial_camera_capture_pending


def test_failed_capture_restores_renderer_setting(renderer):
    env, _, _, state, _, _ = renderer

    def fail():
        raise RuntimeError("render failed")

    env.sim.render = fail
    with pytest.raises(RuntimeError, match="render failed"):
        env.render([0])
    assert not state["block"]


def test_aliasing_slots_is_rejected_before_render(renderer):
    env, _, calls, _, _, _ = renderer
    with pytest.raises(ValueError, match="aliases"):
        env.render([0, 1])
    assert not any(call[0] == "render" for call in calls)


def test_existing_block_on_render_setting_is_preserved(renderer):
    env, _, _, state, _, _ = renderer
    state["block"] = True
    env.render([0])
    assert state["block"]


def test_missing_metadata_waits_for_actual_render(renderer):
    env, _, _, state, params, world = renderer
    params.get_data = lambda: (
        {}
        if state["renders"] < 3
        else {
            "cameraViewTransform": np.linalg.inv(world),
            "cameraFocalLength": 24.0,
            "cameraAperture": [20.0, 20.0],
        }
    )
    env.render([0])
    assert state["renders"] == 36


def test_only_selected_rigs_are_synchronized(renderer):
    env, _, _, _, _, _ = renderer
    env._rgb_camera_rigs["base"] = {"backend": "camera"}
    env.render([0], rig_names=["wrist"])


def test_old_lens_parameters_are_flushed_even_if_pose_is_correct(renderer):
    env, _, _, state, params, world = renderer
    params.get_data = lambda: {
        "cameraViewTransform": np.linalg.inv(world),
        "cameraFocalLength": 24.0 if state["renders"] >= 3 else 20.0,
        "cameraAperture": [20.0, 20.0],
    }
    env.render([0])
    assert state["renders"] == 36


def test_single_camera_slot_switch_forces_render_even_for_cached_read():
    path = SOURCE.parents[2] / "scripts/rgb_camera_debug.py"
    spec = importlib.util.spec_from_file_location("rgb_slot_switch_manager", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manager = module.SimRgbCameraManager.__new__(module.SimRgbCameraManager)
    manager.enabled = True
    manager._episode_specs = {0: [], 1: []}
    manager._configured_env_by_slot = {}
    calls = []
    manager.env = SimpleNamespace(
        num_envs=2,
        _rgb_camera_rigs={"wrist": {"sidecar_pool_size": 1}},
        configure_rgb_camera_specs=lambda specs, env_id: None,
        render_stereo_rgb_camera_rigs=lambda **kwargs: (calls.append(kwargs) or {}),
    )
    for row in (0, 0, 1, 1, 0):
        manager.render_images(row, update=False)
    assert [call["update"] for call in calls] == [True, False, True, False, True]


def test_history_is_rebuilt_only_on_reassignment_or_calibration_change(renderer):
    env, rig, calls, state, _, _ = renderer
    state["lag"] = 0
    for row in (0, 0, 1, 1):
        env.render([row])
    assert [call for call in calls if call[0] == "reset"] == [("reset",)]
    rig["render_configuration_dirty"] = True
    env.render([1])
    assert len([call for call in calls if call[0] == "reset"]) == 2
    assert not rig["render_configuration_dirty"]


def test_history_reset_preserves_render_products_and_readers(renderer):
    camera = SimpleNamespace(
        render_product_paths=["/Render/Existing"],
        _rep_registry={"rgb": [object()]},
        reset=lambda: calls.append("reset"),
    )
    products = camera.render_product_paths
    readers = camera._rep_registry
    calls = []
    tree = ast.parse(SOURCE.read_text())
    node = next(n for c in tree.body if isinstance(c, ast.ClassDef)
                for n in c.body if isinstance(n, ast.FunctionDef)
                and n.name == "_reset_rgb_camera_history")
    node.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    namespace[node.name](camera)
    assert calls == ["reset"]
    assert camera.render_product_paths is products
    assert camera._rep_registry is readers



def test_empty_rgb_waits_even_when_camera_metadata_is_current(renderer):
    env, rig, _, state, _, _ = renderer
    camera = rig["cameras_by_env"][0]["mono"]
    camera.cfg = SimpleNamespace(height=4, width=6, prim_path="/World/Slot/Camera")
    camera._rep_registry = {"rgb": [SimpleNamespace(
        get_data=lambda: np.zeros((4, 6, 3) if state["renders"] >= 6 else (0,), dtype=np.uint8)
    )]}
    env.render([0])
    assert state["renders"] == 36
    assert not state["block"]


def test_permanently_empty_rgb_fails_with_bounded_wait(renderer):
    env, rig, _, state, _, _ = renderer
    camera = rig["cameras_by_env"][0]["mono"]
    camera.cfg = SimpleNamespace(height=4, width=6, prim_path="/World/Slot/Camera")
    camera._rep_registry = {"rgb": [SimpleNamespace(get_data=lambda: np.zeros((0,)))]}
    with pytest.raises(RuntimeError, match="RGB render readback remained empty"):
        env.render([0])
    assert state["renders"] == 44
    assert not state["block"]


def test_slot_change_flushes_history_without_rebinding_metadata(renderer):
    env, rig, calls, state, _, _ = renderer
    env.render([0])
    before = state["renders"]
    calls.clear()
    rig["render_configuration_dirty"] = True
    env.render([0])
    assert ("reset",) in calls
    assert not any(c[0] in ("detach_params", "attach") for c in calls)
    assert state["renders"] - before == 34


def test_first_use_warms_history_without_resetting_or_warming_each_frame(renderer):
    env, _, calls, state, _, _ = renderer
    state["lag"] = 0
    env.render([0])
    assert state["renders"] == 34
    assert not any(call[0] == "reset" for call in calls)
    env.render([0])
    assert state["renders"] == 36


def test_online_resets_defer_both_render_and_sensor_readback_until_capture():
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name == 'synchronize_rgb_cameras_after_reset')
    marks = []
    namespace = {'get_startup_timing': lambda: SimpleNamespace(mark=marks.append)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    env = SimpleNamespace(cfg=SimpleNamespace(defer_rgb_reset_sync=True),
        _rgb_camera_rigs={'base': {}, 'wrist': {}}, _rgb_camera_requires_reset_sync=True)
    synchronize = MethodType(namespace['synchronize_rgb_cameras_after_reset'], env)
    # No sim.forward/render or Camera.update API is exposed: either eager call fails.
    synchronize()
    synchronize()
    assert marks == ['camera.reset_sync_deferred'] * 2
    assert env._rgb_camera_requires_reset_sync
    assert all(rig['render_configuration_dirty'] for rig in env._rgb_camera_rigs.values())
