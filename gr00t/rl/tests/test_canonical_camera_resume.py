"""Exercise the real official-workflow tail without launching a simulator."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest


@pytest.mark.parametrize('wrong_seed', [False, True])
def test_camera_resume_never_runs_physics_or_rewrites_canonical(tmp_path, wrong_seed):
    canonical = tmp_path/'canonical'
    manifest = canonical/'shards/episode-seed12/episodes/episode_000000/manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'status':'complete','acceptance':{'accepted':True},
                                     'task':{'kind':'object_pick','variant':'external'}}))
    (canonical/'acceptance_report.json').write_text(json.dumps({
        'requested_seeds':[13 if wrong_seed else 12], 'total_episodes':1,
        'accepted_episodes':1,'quarantined_episodes':0,'ee_recording_mode':'physical',
        'exceptions':[],'episodes':[{'seed':12,'accepted':True}]}))
    (canonical/'workflow_source.json').write_text(json.dumps({'source_fingerprint_sha256':'original'}))
    before = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in canonical.rglob('*') if p.is_file()}
    output=tmp_path/'datasets/pick'
    (output/'releases').mkdir(parents=True)
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    source=launcher.read_text()
    tail = 'canonical_root='+source.split('\ncanonical_root=',1)[1]
    resolver = 'output_path() {'+source.split('output_path() {',1)[1].split('\n}',1)[0]+'\n}\n'
    script = tmp_path/'run.sh'
    script.write_text('''set -euo pipefail
range_tag=seeds12-12
RELEASE_STAMP=stub
ALL_SEEDS=(12)
AUTO_OPEN_MODE=official
AUTO_OPEN_TASK=pick_external
TASK_LABEL=pick_external
STOP_AFTER_STAGE=SUCCESS
FULL_TERMINAL_STAGE=SUCCESS
DOOR_MOTION=push
EE_RECORDING_MODE=physical
SOURCE_FINGERPRINT=new-camera-source
SEED_START=12
SEED_END=12
run_phase() {
  echo "$2" >> "$CALLS"
  [[ "$2" == dual ]] || exit 99
  mkdir -p "$1"
  cp "$3/acceptance_report.json" "$1/acceptance_report.json"
}
'''+resolver+tail)
    env=dict(os.environ, REUSE_CANONICAL_ROOT=str(canonical), FORMAL_DATA_ROOT=str(output),REPO_ROOT=str(tmp_path),
             CALLS=str(tmp_path/'calls'))
    run=subprocess.run(['bash',str(script)],env=env,capture_output=True,text=True,timeout=20)
    if wrong_seed:
        assert run.returncode != 0 and not (tmp_path/'calls').exists()
    else:
        assert run.returncode == 0,run.stdout+run.stderr
        assert (tmp_path/'calls').read_text().splitlines()==['dual']
        workflow=json.loads(next((output/'releases').glob('*/workflow.json')).read_text())
        assert workflow['canonical_reused'] is True
        assert workflow['canonical_source_fingerprint_sha256']=='original'
        assert workflow['control_or_physics_rerun_for_images'] is False
    assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in canonical.rglob('*') if p.is_file()}
