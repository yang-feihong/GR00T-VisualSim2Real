"""A finalized headless rank must bypass stalled native exit handlers."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("failed", [False, True])
def test_headless_exit_preserves_task_outcome_without_running_finalizers(tmp_path, failed):
    source = Path(__file__).resolve().parents[1] / "apps/manipulation.py"
    main = next(
        node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    program = """
import atexit, os, sys, time, traceback
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from gr00t.rl.data_collection.cancellation import CollectionCancelled, collection_stop_signals, get_stop_request
from gr00t.rl.startup_timing import get_startup_timing, timed_call

def module(name, **values):
    value = ModuleType(name)
    value.__dict__.update(values)
    sys.modules[name] = value

for package in ['gr00t', 'gr00t.rl', 'gr00t.rl.pick', 'gr00t.rl.auto_open']:
    module(package, __path__=[])
module('gr00t.rl.batch_workflow', bind_rank_parent_lifetime=lambda: None, configure_output_paths=lambda args: None)
module('gr00t.rl.auto_open.persistent', requested_handoff=lambda *args: None)
module('gr00t.rl.resource_trace', get_trace=lambda: None, resource_phase=lambda *a, **k: nullcontext())
module('gr00t.rl.apps.runtime_cache', configure_derived_cache=lambda args: None)
module('gr00t.rl.data_collection.recording', prepare_recording_runtime=lambda **kwargs: (OUTPUT / 'io_ready').touch() or {})

def collect(args):
    if FAILED:
        raise RuntimeError('camera replay failed')
    (args.output_dir / 'finalized').write_text('all writers finalized')

module('gr00t.rl.pick.scene', prepare_shared_rank=lambda args: True, run_shared_rank=collect)
args = SimpleNamespace(
    target_noise=[], max_steps=1, task_kind='pick_basket', ckpt_path=None,
    run_metadata_path=None, robot_usd_path=None, rgb_camera_config=None,
    batched_envs=1, episode_seeds=[1], replay_source_dataset_dir=None,
    camera_mount_position_noise_m=0, camera_mount_rotation_noise_deg=0,
    camera_focal_scale_noise_fraction=0, camera_principal_point_noise_px=0,
    camera_distortion_noise_fraction=0, output_dir=OUTPUT, headless=True,
)
_parser = lambda: SimpleNamespace(parse_args=lambda: args)
_default_paths = lambda args: None
prepare_arguments = lambda: args
SemanticTargetNoiseConfig = SimpleNamespace(from_assignments=lambda values: {})
def launch_app(args):
    assert (OUTPUT / 'io_ready').is_file(), 'Native I/O must load before Kit'
    return SimpleNamespace(close=lambda: (OUTPUT / 'app_closed').touch())
# Model the observed Kit plugin teardown hang, rather than mocking os._exit.
atexit.register(lambda: time.sleep(30))
"""
    program = (
        f"from pathlib import Path\nFAILED = {failed!r}\nOUTPUT = Path({str(tmp_path)!r})\n"
        + program
        + "\n" + ast.unparse(main) + "\nmain()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=5
    )
    assert result.returncode == (1 if failed else 0), result.stderr
    assert (tmp_path / "finalized").exists() is not failed
    assert not (tmp_path / "app_closed").exists()
    if failed:
        assert "camera replay failed" in result.stderr
