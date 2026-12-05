"""Entry defaults are independent of cwd and shared across tasks/supervisors."""
import os
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys

import pytest

from gr00t.rl.data_collection.output_layout import default_output_root, data_root
from gr00t.rl.batch_workflow import main


@pytest.mark.parametrize('task,family', [('door','auto_open'),('pick_external','pick'),('pick_basket','pick')])
def test_shared_layout_and_cli_agree(tmp_path, monkeypatch, task, family):
    monkeypatch.chdir(tmp_path)
    options=dict(task=task, seeds=[0, 2], scene='vlnverse', motion='pull',
                 phase='canonical', stamp='20261127T120000', repository=tmp_path)
    root=default_output_root(**options)
    assert root.parent == tmp_path/'datasets'/family/'canonical'
    assert 'seeds0-2_selected' in root.name
    assert 'vlnverse_pull' in root.name if task=='door' else task in root.name
    result=subprocess.check_output([sys.executable,'-m','gr00t.rl.data_collection.output_layout',
        '--task',task,'--repository',str(tmp_path),'--phase','canonical','--seeds','0','2',
        '--scene','vlnverse','--motion','pull','--stamp','20261127T120000'],text=True)
    assert Path(result.strip()) == root
    assert default_output_root(**{**options,'seeds':[0,1,2]}) != root
    assert not root.exists()  # Resolving/help must never create a run.


def test_supervisor_resolves_one_root_for_all_ranks(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import gr00t.rl.batch_workflow as batch
    run=Mock();monkeypatch.setattr(batch,'run_rank_batches',run)
    monkeypatch.setattr(sys,'argv',['batch','--entry','entry.py','--gpu-ids','0,1',
        '--seeds','3','9','--','--task_kind','pick_basket'])
    main()
    root=run.call_args.args[0]
    assert root.parent == data_root('pick_basket')/'canonical'
    assert 'seeds3-9_selected' in root.name
    assert run.call_args.kwargs['arguments']==['--task_kind','pick_basket']
    monkeypatch.setattr(sys,'argv',['batch','--root',str(tmp_path),'--entry','entry.py',
        '--gpu-ids','0','--seeds','3'])
    main()
    assert run.call_args.args[0] == tmp_path


def test_shell_uses_shared_defaults_without_simulator(tmp_path):
    launcher=Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    source=launcher.read_text()
    resolver=source.split('output_path() {',1)[1].split('\n}',1)[0]
    program='output_path() {'+resolver+'\n}\noutput_path canonical\n'
    env=dict(os.environ,AUTO_OPEN_TASK='door',DOOR_SCENE='vlnverse',DOOR_MOTION='pull',
             RELEASE_STAMP='20261127T120000',REPO_ROOT=str(tmp_path))
    result=subprocess.check_output(['bash','-c','ALL_SEEDS=(0 2);\n'+program],env=env,text=True)
    assert Path(result.strip()) == default_output_root(task='door',scene='vlnverse',
        motion='pull',seeds=[0,2],stamp='20261127T120000',repository=tmp_path)


def test_invalid_identity_cannot_escape_root():
    with pytest.raises(ValueError):default_output_root(scene='../../elsewhere')
    with pytest.raises(ValueError):default_output_root(seeds=[])


def test_configured_storage_is_shared_across_tasks(tmp_path, monkeypatch):
    import json
    monkeypatch.delenv('GR00T_DATASETS_ROOT', raising=False)
    destination = tmp_path / 'data2' / 'datasets'
    (tmp_path / '.collection-storage.json').write_text(
        json.dumps({'datasets_root': str(destination)}))
    for task, family in [('door', 'auto_open'), ('pick_external', 'pick'), ('pick_basket', 'pick')]:
        assert data_root(task, repository=tmp_path) == destination / family
    assert not destination.exists()
    monkeypatch.setenv('GR00T_DATASETS_ROOT', str(tmp_path / 'override'))
    assert data_root('door', repository=tmp_path) == tmp_path / 'override' / 'auto_open'


def test_configured_storage_rejects_cwd_dependent_paths(tmp_path, monkeypatch):
    monkeypatch.setenv('GR00T_DATASETS_ROOT', 'relative/datasets')
    with pytest.raises(ValueError, match='absolute path'):
        data_root('door', repository=tmp_path)


@pytest.mark.parametrize('mode,phase', [('none','canonical'),('six','debug'),('dual','work')])
def test_camera_defaults_do_not_publish_unvalidated_releases(mode, phase):
    from gr00t.rl.data_collection.output_layout import resolve_arguments_output
    args=SimpleNamespace(task_kind='door',door_scene='doorman',door_motion='push',
                         collection_camera_mode=mode)
    assert resolve_arguments_output(args).parent == data_root('door')/phase
