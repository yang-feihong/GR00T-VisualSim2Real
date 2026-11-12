"""Dependency direction and passive replay contracts across manipulation tasks."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from gr00t.rl.data_collection.replay import restore_robot_state, refresh_restored_scene

ROOT = Path(__file__).parents[1]


def imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            yield node.module or ''
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_common_control_and_transport_do_not_import_tasks():
    paths = list((ROOT / 'robot_control').glob('*.py'))
    paths += [ROOT / 'data_collection' / f'{name}.py' for name in (
        'schema', 'recording', 'robot_frames', 'robot_targets', 'replay', 'progress',
    )]
    for path in paths:
        for module in imports(path):
            assert not module.startswith((
                'gr00t.rl.pick', 'gr00t.rl.auto_open', 'gr00t.rl.vlnverse_doors',
                'gr00t.rl.envs.door',
            )), (path, module)


def test_tasks_cannot_import_each_other_for_shared_facilities():
    for task, other in [('pick', 'auto_open'), ('auto_open', 'pick')]:
        for path in (ROOT / task).rglob('*.py'):
            assert not any(module.startswith(f'gr00t.rl.{other}') for module in imports(path)), path
    for path in (ROOT / 'pick').rglob('*.py'):
        assert not any(module.startswith((
            'gr00t.rl.data_collection.auto_open_', 'gr00t.rl.envs.door',
        )) for module in imports(path)), path


@pytest.mark.parametrize('packed', [True, False])
def test_replay_writes_then_refreshes_without_a_physics_step(packed):
    calls = []
    robot = SimpleNamespace(**{
        name: lambda *args, name=name: calls.append((name, args))
        for name in ('write_root_state_to_sim', 'write_root_pose_to_sim',
                     'write_root_velocity_to_sim', 'write_joint_state_to_sim', 'update')
    })
    root = {'root_state': 'state'} if packed else {'root_pose': 'pose', 'root_velocity': 'velocity'}
    restore_robot_state(robot, 'q', 'qd', **root)
    actor = SimpleNamespace(update=lambda dt: calls.append(('actor_update', dt)))
    env = SimpleNamespace(robot=robot, dt=.02,
                          sim=SimpleNamespace(forward=lambda: calls.append(('forward', ()))))
    refresh_restored_scene(env, [actor])
    expected = (['write_root_state_to_sim'] if packed else
                ['write_root_pose_to_sim', 'write_root_velocity_to_sim'])
    assert [item[0] for item in calls] == expected + [
        'write_joint_state_to_sim', 'forward', 'update', 'actor_update',
    ]


def test_replay_rejects_ambiguous_root_format_before_writing():
    with pytest.raises(ValueError):
        restore_robot_state(None, None, None, root_state='s', root_pose='p')
    with pytest.raises(ValueError):
        restore_robot_state(None, None, None, root_pose='p')


def test_shared_modules_have_no_unbound_global_references():
    import builtins
    import symtable

    paths = list((ROOT / 'robot_control').glob('*.py')) + list((ROOT / 'apps').glob('*.py'))
    paths += [ROOT / 'data_collection' / f'{name}.py' for name in (
        'schema', 'recording', 'robot_frames', 'robot_targets', 'replay', 'progress',
    )]
    unresolved = []
    for path in paths:
        table = symtable.symtable(path.read_text(), str(path), 'exec')
        bindings = {s.get_name() for s in table.get_symbols()
                    if s.is_imported() or s.is_assigned() or s.is_namespace()}
        references = set()

        def collect(scope):
            references.update(s.get_name() for s in scope.get_symbols()
                              if s.is_referenced() and (scope.get_type() == 'module' or s.is_global()))
            for child in scope.get_children():
                collect(child)

        collect(table)
        unresolved.extend((str(path.relative_to(ROOT)), name)
                          for name in references - bindings - set(dir(builtins)) - {'__file__', '__name__'})
    assert unresolved == []
