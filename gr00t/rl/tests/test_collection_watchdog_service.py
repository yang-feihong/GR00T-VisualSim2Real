"""Official service retries a timed-out attempt without changing its seed range."""

import os
from pathlib import Path
import shutil
import subprocess
import json
import runpy

import pytest


SERVICE = Path(__file__).resolve().parents[4] / "operations/official_collection/service_current.sh"


@pytest.mark.skipif(not SERVICE.is_file(), reason="deployment tooling is in the parent workspace")
def test_official_service_retries_timeout_same_seeds_then_releases(tmp_path):
    shutil.copyfile(SERVICE, tmp_path / "service_current.sh")
    source = tmp_path / "source"
    entry = source / "gr00t/rl/scripts/run_auto_open.sh"
    entry.parent.mkdir(parents=True)
    entry.write_text('''#!/usr/bin/env bash
echo "$SEED_START $SEED_END" >> "$TEST_ROOT/seeds.txt"
if [[ ! -f "$TEST_ROOT/first_attempt" ]]; then
    touch "$TEST_ROOT/first_attempt"
    sleep 60
fi
touch "$TEST_ROOT/external_continuous/STOP"
echo '[workflow] official release completed: /verified/release'
''')
    (tmp_path / "commit.txt").write_text("test-commit")
    (tmp_path / "source.sha256").write_text("")
    binary = tmp_path / "bin"
    binary.mkdir()
    for name, script in {
        "python": "#!/bin/sh\nexit 0\n",
        "sha256sum": "#!/bin/sh\nexit 0\n",
        "df": "#!/bin/sh\nprintf 'Filesystem 1024-blocks Used Available Capacity Mounted\\nnone 999999999 0 999999999 0 /\\n'\n",
        "sleep": "#!/bin/sh\nif [ \"$1\" = 60 ]; then exec /bin/sleep 60; fi\nexit 0\n",
    }.items():
        path = binary / name
        path.write_text(script)
        path.chmod(0o755)
    process = subprocess.run(
        ["bash", str(tmp_path / "service_current.sh"), "external"],
        env=dict(os.environ, TEST_ROOT=str(tmp_path), AUTO_OPEN_ATTEMPT_TIMEOUT_S="1",
                 PATH=f"{binary}:{os.environ['PATH']}"),
        capture_output=True, text=True, timeout=15,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    batch = tmp_path / "external_continuous/batches/00000000"
    assert (batch / "attempt1.exit_code").read_text().strip() == "124"
    assert (batch / "attempt2.exit_code").read_text().strip() == "0"
    assert (batch / "COMPLETED").exists()
    assert not (batch / "FAILED").exists()
    assert (tmp_path / "seeds.txt").read_text().splitlines() == ["420000 420099"] * 2
    assert "official release completed" in (batch / "release.txt").read_text()


@pytest.mark.skipif(not SERVICE.is_file(), reason="deployment tooling is in the parent workspace")
@pytest.mark.parametrize("docker_timeout", [False, True])
def test_host_watchdog_does_not_restart_on_unknown_container_state(tmp_path, monkeypatch, docker_timeout):
    script = tmp_path / "supervise_current.py"
    shutil.copyfile(SERVICE.with_name("supervise_current.py"), script)
    (tmp_path / "deployment.json").write_text(json.dumps({
        "container_root": "/service/test", "commit": "test", "tasks": ["external"],
    }))
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[:2] == ["docker", "top"]
        assert kwargs["timeout"] == 30
        if docker_timeout:
            raise subprocess.TimeoutExpired(command, 30)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="daemon unavailable")

    class EndIteration(Exception):
        pass

    def sleep(seconds):
        raise EndIteration

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("time.sleep", sleep)
    with pytest.raises(EndIteration):
        runpy.run_path(str(script))
    assert len(calls) == 1
    task = json.loads((tmp_path / "status.json").read_text())["tasks"]["external"]
    assert task["service_observed"] is None
    assert task["inspection_error"]
