"""Exercise the real official-workflow tail without launching a simulator."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest


@pytest.mark.parametrize('mode,camera,expected', [
    ('canonical', 'none', ['--disable_rgb_cameras']),
    ('official', 'dual', ['--replay_source_dataset_dir', '/canonical',
                        '--replay_render_batch_size', '8']),
])
def test_canonical_disables_cameras_and_replay_uses_its_camera_pool(mode, camera, expected):
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    text = launcher.read_text()
    anchor = '    collection_args=(\n        --camera_mount_position_noise_m'
    block = anchor + text.split(anchor, 1)[1].split('\n    phase_start=', 1)[0]
    script = ('set -euo pipefail\n' +
              f'AUTO_OPEN_MODE={mode}\ncamera_mode={camera}\n' +
              'REPLAY_RENDER_BATCH_SIZE=8\n' +
              'replay_source=/canonical\n' + block +
              '\nprintf "%s\\n" "${collection_args[@]}"\n')
    run = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True)
    actual = run.stdout.splitlines()
    assert actual[-len(expected):] == expected
    if camera != 'none':
        assert actual[:10] == [
            '--camera_mount_position_noise_m', '0.005',
            '--camera_mount_rotation_noise_deg', '3.0',
            '--camera_focal_scale_noise_fraction', '0.02',
            '--camera_principal_point_noise_px', '1.0',
            '--camera_distortion_noise_fraction', '0.0',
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
def test_online_and_dagger_use_live_dual_recording(tmp_path, dagger, scheduling):
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    source = launcher.read_text()
    function = 'run_phase() {' + source.split('run_phase() {', 1)[1].split('    phase_start=', 1)[0]
    function += '\n    printf "%s\\n" "${common_args[@]}" "${collection_args[@]}"\n}\n'
    script = """set -euo pipefail
AUTO_OPEN_TASK=door
DOOR_MOTION=push
DOOR_OPEN_IO=in
DOOR_SCENE=vlnverse
MAX_STEPS=6250
EE_RECORDING_MODE=physical
STOP_AFTER_STAGE=PASS_THROUGH_DOORWAY
REPLAY_RENDER_BATCH_SIZE=8
ALL_SEEDS=(0 1 2 3 4 5 6 7)
""" + f'AUTO_OPEN_MODE={"dagger" if dagger else "online"}\nDAGGER_MODE={scheduling}\n' + function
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


def test_invalid_mode_is_rejected_before_launching_any_runtime(tmp_path):
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    result = subprocess.run(['bash', str(launcher)], cwd=tmp_path,
        env=dict(os.environ, AUTO_OPEN_MODE='invalid'),
        capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert 'AUTO_OPEN_MODE must be' in result.stderr
    assert not result.stdout


@pytest.mark.parametrize('mode', ['online', 'dagger'])
@pytest.mark.parametrize('reuse', ['0', '1'])
def test_online_manual_scene_reuse_is_available_with_or_without_dagger(mode, reuse):
    launcher = Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh'
    source = launcher.read_text()
    anchor = 'if [[ "${DOOR_SCENE:-doorman}" == manual && "${AUTO_OPEN_PERSISTENT_SCENE:-1}" == 1 ]]; then'
    block = anchor + source.split(anchor, 1)[1].split('\nfi', 1)[0] + '\nfi\n'
    result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block +
        'printf "%s %s\\n" "${AUTO_OPEN_PERSISTENT_WORKER_ROOT-unset}" "${AUTO_OPEN_PERSISTENT_DERIVED_CACHE-unset}"'],
        env=dict(os.environ, AUTO_OPEN_MODE=mode, DOOR_SCENE='manual', AUTO_OPEN_PERSISTENT_SCENE=reuse,
                 AUTO_OPEN_PERSISTENT_WORKER_ROOT='/inherited/worker', AUTO_OPEN_PERSISTENT_DERIVED_CACHE='1'),
        capture_output=True, text=True, check=True)
    assert result.stdout.strip() == ('/inherited/worker 1' if reuse == '1' else 'unset unset')


@pytest.mark.parametrize('mode,expected', [('online',8),('dagger',8),('canonical',48),('official',48),('debug',48)])
def test_mode_environment_defaults(mode, expected):
    source=(Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh').read_text()
    anchor='if [[ "${AUTO_OPEN_MODE}" == online || "${AUTO_OPEN_MODE}" == dagger ]]; then'
    block=anchor+source.split(anchor,1)[1].split('\nfi',1)[0]+'\nfi\n'
    result=subprocess.run(['bash','-c', 'set -euo pipefail\n'+f'AUTO_OPEN_MODE={mode}\n'+block+
                           'printf "%s" "$MAX_ENVS_PER_RANK"'],capture_output=True,text=True,check=True)
    assert result.stdout == str(expected)


@pytest.mark.parametrize('mode', ['online','dagger'])
def test_both_online_modes_finish_without_entering_canonical_or_replay(mode):
    source=(Path(__file__).resolve().parents[1]/'scripts/run_auto_open.sh').read_text()
    anchor='if [[ "${AUTO_OPEN_MODE}" == online || "${AUTO_OPEN_MODE}" == dagger ]]; then'
    block=anchor+source.split(anchor,2)[2].split('\nfi',1)[0]+'\nfi\n'
    script='''set -euo pipefail
ALL_SEEDS=(1000 1001)
output_path() { printf '/work/%s' "$2"; }
run_phase() { printf 'PHASE:%s:%s:%s\\n' "$1" "$2" "$3"; }
'''+f'AUTO_OPEN_MODE={mode}\n'+block+'echo UNREACHED\n'
    result=subprocess.run(['bash','-c',script],capture_output=True,text=True,check=True)
    assert f'PHASE:/work/{mode}:dual:' in result.stdout
    assert 'UNREACHED' not in result.stdout
