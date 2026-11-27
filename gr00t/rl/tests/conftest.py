"""Real Isaac Sim dependencies for tests that exercise simulator adapters."""

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture(scope='session')
def physx_schema():
    """Load the installed USD schema without replacing any physics APIs."""
    try:
        from pxr import PhysxSchema
        return PhysxSchema
    except ImportError:
        pass
    import pxr
    from pxr import Plug, Usd

    roots = [Path(os.environ.get('ISAACSIM_PATH','/isaac-sim')),
             Path('/workspace/isaaclab/_isaac_sim')]
    candidates = sorted({p.resolve() for root in roots
                         for p in root.glob('extscache/omni.usd.schema.physx-*')})
    if not candidates:
        pytest.skip('Real Isaac Sim PhysxSchema installation is required')
    extension = candidates[-1]
    library = ctypes.CDLL(str(extension/'bin/libphysxSchema.so'),mode=ctypes.RTLD_GLOBAL)
    for info in extension.glob('plugins/*/resources/plugInfo.json'):
        Plug.Registry().RegisterPlugins(str(info))
    pxr.__path__.append(str(extension/'pxr'))
    from pxr import PhysxSchema

    # Keep the schema library alive for the complete test session.
    PhysxSchema._test_library = library
    return PhysxSchema


@pytest.fixture(scope='session')
def isaacsim_imports(tmp_path_factory):
    """Kit owns argv/shutdown: isolate its real import smoke from pytest itself."""
    def verify(modules, probe=None):
        folder = tmp_path_factory.mktemp('isaacsim_imports')
        result = folder/'result.json'
        program = '''
import importlib,json,os,traceback
from pathlib import Path
app=None
result={"ok":False}
try:
    from isaacsim import SimulationApp
    gpu=int(os.environ.get("ISAACSIM_TEST_GPU","0"))
    app=SimulationApp({"headless":True,"hide_ui":True,"active_gpu":gpu,"physics_gpu":gpu})
    for name in json.loads(os.environ["GR00T_TEST_MODULES"]):
        importlib.import_module(name)
    probe=os.environ.get("GR00T_TEST_PROBE")
    if probe:
        exec(probe)
    result={"ok":True}
except BaseException:
    result["error"]=traceback.format_exc()
finally:
    Path(os.environ["GR00T_TEST_RESULT"]).write_text(json.dumps(result))
    if app is not None:
        app.close()
'''
        env = dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES',
                   GR00T_TEST_MODULES=json.dumps(modules),GR00T_TEST_RESULT=str(result))
        if probe is not None:
            env['GR00T_TEST_PROBE']=probe
        else:
            env.pop('GR00T_TEST_PROBE',None)
        # active_gpu is a physical Kit adapter index; do not remap it through
        # the unit suite's CUDA visibility setting in the isolated process.
        env.pop('CUDA_VISIBLE_DEVICES',None)
        process = subprocess.run([sys.executable,'-c',program],
                                 cwd=Path(__file__).resolve().parents[3],env=env,
                                 capture_output=True,text=True,timeout=180)
        log = process.stdout+process.stderr
        (folder/'kit.log').write_text(log)
        assert result.exists(), 'Kit exited before validating imports:\n'+log[-5000:]
        report = json.loads(result.read_text())
        assert report['ok'], report.get('error','')+'\n'+log[-5000:]
        assert process.returncode==0, log[-5000:]
    return verify
