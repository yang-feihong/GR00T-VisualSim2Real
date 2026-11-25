"""The cached ground must preserve the deployed IsaacLab plane's spawn contract."""
import ast
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('scene', ['doorman', 'vlnverse'])
def test_plane_environment_uses_the_identical_local_asset_for_both_scenes(monkeypatch, scene):
    from gr00t.rl.auto_open.environment import create_door_environment

    class NativeEnvironment:
        def __init__(self, cfg):
            self.cfg = cfg

    class RoomEnvironment(NativeEnvironment):
        pass

    class LocalImporter:
        pass

    cfg = SimpleNamespace(env=SimpleNamespace(teleop_mode=False),
                          terrain=SimpleNamespace(terrain_type='plane', class_type=object))
    modules = {
        'legged_gym.envs.manip_loco.manip_loco': {'ManipLocoIsaacLab': NativeEnvironment},
        'legged_gym.utils.helpers': {'build_env_cfg': lambda args, for_play: cfg},
        'gr00t.rl.auto_open.local_ground': {'LocalGroundPlaneImporter': LocalImporter},
        'gr00t.rl.vlnverse_doors.environment': {'VlnverseDoorEnvironment': RoomEnvironment},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    env, result = create_door_environment(SimpleNamespace(door_scene=scene, seed=None))
    assert type(env) is (RoomEnvironment if scene == 'vlnverse' else NativeEnvironment)
    assert result.terrain.class_type is LocalImporter


def test_bundled_ground_files_have_the_recorded_source_hashes():
    root=ROOT/'auto_open/assets/isaac_ground'
    manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest


@pytest.mark.parametrize('color',[None,(.2,.4,.6)])
def test_local_plane_changes_only_asset_location_from_isaaclab(monkeypatch,color):
    original=Path('/workspace/isaaclab/source/isaaclab/isaaclab/terrains/terrain_importer.py')
    if not original.exists():pytest.skip('deployed IsaacLab source is unavailable')
    calls=[]
    def config(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(func=lambda path,cfg:calls.append(path))
    package=ModuleType('isaaclab');sim=ModuleType('isaaclab.sim');terrains=ModuleType('isaaclab.terrains')
    sim.GroundPlaneCfg=config;terrains.TerrainImporter=object
    package.sim=sim;package.terrains=terrains
    for name,value in [('isaaclab',package),('isaaclab.sim',sim),('isaaclab.terrains',terrains)]:
        monkeypatch.setitem(sys.modules,name,value)
    spec=importlib.util.spec_from_file_location('local_ground_probe',ROOT/'auto_open/local_ground.py')
    local=importlib.util.module_from_spec(spec);spec.loader.exec_module(local)
    source=ast.parse(original.read_text())
    method=next(node for node in ast.walk(source) if isinstance(node,ast.FunctionDef) and node.name=='import_ground_plane')
    namespace=dict(sim_utils=sim,logger=logging.getLogger(__name__))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(original),'exec'),namespace)
    material=object()
    cfg=SimpleNamespace(prim_path='/World/ground',physics_material=material,
        visual_material=None if color is None else SimpleNamespace(to_dict=lambda:dict(diffuse_color=color)))
    for implementation in (namespace['import_ground_plane'],local.LocalGroundPlaneImporter.import_ground_plane):
        importer=SimpleNamespace(cfg=cfg,terrain_prim_paths=[])
        implementation(importer,'terrain',size=(123.,456.))
        assert importer.terrain_prim_paths==['/World/ground/terrain']
    old,path,new,new_path=calls
    assert new.pop('usd_path')==str(local.GROUND_USD)
    assert new==old and path==new_path=='/World/ground/terrain'
    assert new['physics_material'] is material
