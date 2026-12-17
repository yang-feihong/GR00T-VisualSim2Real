"""Exercise the real official-workflow tail without launching a simulator."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest


@pytest.mark.parametrize('mode,camera,expected', [
    ('dagger', 'none', ['--replay_render_batch_size', '1']),
    ('canonical', 'none', ['--disable_rgb_cameras']),
    ('dagger', 'dual', ['--replay_source_dataset_dir', '/canonical',
                        '--replay_render_batch_size', '8']),
])
def test_inference_camera_pool_is_independent_of_replay_pool(mode, camera, expected):
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    text = launcher.read_text()
    anchor = '    collection_args=(\n        --camera_mount_position_noise_m'
    block = anchor + text.split(anchor, 1)[1].split('\n    phase_start=', 1)[0]
    script = ('set -euo pipefail\n' +
              f'AUTO_OPEN_MODE={mode}\ncamera_mode={camera}\n' +
              'DAGGER_RENDER_BATCH_SIZE=1\nREPLAY_RENDER_BATCH_SIZE=8\n' +
              'replay_source=/canonical\n' + block +
              '\nprintf "%s\\n" "${collection_args[@]}"\n')
    run = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True)
    actual = run.stdout.splitlines()
    assert actual[-len(expected):] == expected
    if mode == 'dagger' or camera != 'none':
        assert actual[:10] == [
            '--camera_mount_position_noise_m', '0.02',
            '--camera_mount_rotation_noise_deg', '15.0',
            '--camera_focal_scale_noise_fraction', '0.08',
            '--camera_principal_point_noise_px', '5.0',
            '--camera_distortion_noise_fraction', '0.10',
        ]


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
             GR00T_DATASETS_ROOT=str(tmp_path/'datasets'), CALLS=str(tmp_path/'calls'))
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


@pytest.mark.parametrize('dagger', [False, True])
@pytest.mark.parametrize('scheduling', ['SYNC', 'RTC'])
def test_online_uses_live_dual_recording_with_optional_dagger(tmp_path, dagger, scheduling):
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    source = launcher.read_text()
    function = 'run_phase() {' + source.split('run_phase() {', 1)[1].split('    phase_start=', 1)[0]
    function += '\n    printf "%s\\n" "${common_args[@]}" "${collection_args[@]}"\n}\n'
    script = """set -euo pipefail
AUTO_OPEN_MODE=online
AUTO_OPEN_TASK=door
DOOR_MOTION=push
DOOR_OPEN_IO=in
DOOR_SCENE=vlnverse
MAX_STEPS=6250
EE_RECORDING_MODE=physical
STOP_AFTER_STAGE=PASS_THROUGH_DOORWAY
DAGGER_RENDER_BATCH_SIZE=8
REPLAY_RENDER_BATCH_SIZE=8
ALL_SEEDS=(0 1 2 3 4 5 6 7)
""" + f'DAGGER_ENABLED={int(dagger)}\nDAGGER_MODE={scheduling}\n' + function
    script += 'run_phase ' + shlex.quote(str(tmp_path/'dataset')) + ' dual "" ALL_SEEDS\n'
    run = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True)
    args = run.stdout.splitlines()
    assert args[args.index('--collection_camera_mode')+1] == 'dual'
    assert ('--dagger' in args) == dagger
    assert '--disable_rgb_cameras' not in args
    assert '--debug_trace' not in args
    assert '--replay_source_dataset_dir' not in args
    if dagger:
        assert args[args.index('--dagger_mode')+1] == scheduling
