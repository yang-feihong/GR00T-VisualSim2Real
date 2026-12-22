import os
from pathlib import Path
import subprocess

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run_shell(script, parent):
    return subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "CACHE_PARENT": str(parent), "SCRIPTS": str(SCRIPTS)},
        text=True,
        capture_output=True,
        timeout=10,
    )


@pytest.mark.parametrize("status", [0, 17])
def test_batch_cleanup_on_success_and_failure_preserves_other_caches(tmp_path, status):
    other = tmp_path / "existing" / "largecachedata_0"
    other.parent.mkdir()
    other.write_text("other batch")
    result = run_shell(
        f'''
set -euo pipefail
source "$SCRIPTS/batch_derived_cache.sh"
trap remove_batch_derived_cache EXIT
create_batch_derived_cache "$CACHE_PARENT"
batch="$AUTO_OPEN_DERIVED_CACHE_ROOT"
mkdir -p "$batch/pick_external/gpu0"
touch "$batch/pick_external/gpu0/largecachedata_0"
# Canonical and replay children inherit the same root until the batch exits.
bash -c 'test -f "$AUTO_OPEN_DERIVED_CACHE_ROOT/pick_external/gpu0/largecachedata_0"'
test -d "$batch"
exit {status}
''',
        tmp_path,
    )
    assert result.returncode == status, result.stderr
    assert other.read_text() == "other batch"
    assert list(tmp_path.iterdir()) == [other.parent]


def test_concurrent_batches_have_independent_roots(tmp_path):
    result = run_shell(
        '''
set -euo pipefail
source "$SCRIPTS/batch_derived_cache.sh"
create_batch_derived_cache "$CACHE_PARENT"
first="$BATCH_DERIVED_CACHE_DIR"
create_batch_derived_cache "$CACHE_PARENT"
second="$BATCH_DERIVED_CACHE_DIR"
test "$first" != "$second"
remove_batch_derived_cache
test -d "$first"
test ! -e "$second"
BATCH_DERIVED_CACHE_DIR="$first"
remove_batch_derived_cache
remove_batch_derived_cache
''',
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


def test_opt_in_persistent_cache_survives_cleanup_and_relaunch(tmp_path):
    result = run_shell(
        '''
set -euo pipefail
source "$SCRIPTS/batch_derived_cache.sh"
export AUTO_OPEN_PERSISTENT_DERIVED_CACHE=1
create_batch_derived_cache "$CACHE_PARENT"
first="$AUTO_OPEN_DERIVED_CACHE_ROOT"
touch "$first/verified-derivative"
remove_batch_derived_cache
create_batch_derived_cache "$CACHE_PARENT"
test "$first" = "$AUTO_OPEN_DERIVED_CACHE_ROOT"
test -f "$AUTO_OPEN_DERIVED_CACHE_ROOT/verified-derivative"
remove_batch_derived_cache
''', tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'verified-derivative').is_file()


def test_shared_entry_keeps_exit_cleanup_for_all_collection_modes():
    launcher = (SCRIPTS / "run_auto_open.sh").read_text()
    container_entry = launcher[launcher.index('export AUTO_OPEN_FIXED_ENTRY='):]
    assert "trap cleanup EXIT" in container_entry
    assert "trap - INT TERM EXIT" not in container_entry
    assert container_entry.count('create_batch_derived_cache "') == 1
    assert container_entry.index('create_batch_derived_cache "') < container_entry.index("run_phase()")
    cleanup = container_entry[:container_entry.index("trap cleanup EXIT")]
    assert cleanup.index('wait "${pid}"') < cleanup.index("remove_batch_derived_cache")
