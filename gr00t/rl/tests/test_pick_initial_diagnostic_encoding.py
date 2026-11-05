"""Lossless compact initialization JSON avoids Python's indented encoder."""

import json
import os
import time
from pathlib import Path

import pytest


@pytest.mark.skipif(
    not os.environ.get("PICK_DIAGNOSTIC_ENCODING_ROOT"), reason="Actual diagnostics required"
)
def test_actual_diagnostic_compact_encoding_is_lossless_and_faster(tmp_path):
    root = Path(os.environ["PICK_DIAGNOSTIC_ENCODING_ROOT"])
    source = root / "logs/rank0-control/seed_0/initial_acceptance.json"
    payload = json.loads(source.read_text())
    before = time.perf_counter()
    original = json.dumps(payload, indent=2)
    indented_s = time.perf_counter() - before
    before = time.perf_counter()
    compact = json.dumps(payload, separators=(",", ":"))
    compact_s = time.perf_counter() - before
    assert json.dumps(json.loads(original), separators=(",", ":")) == compact
    report = {
        "source": str(source),
        "indented_s": indented_s,
        "compact_s": compact_s,
        "indented_bytes": len(original),
        "compact_bytes": len(compact),
        "lossless": True,
    }
    (tmp_path / "diagnostic_encoding_timing.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    assert compact_s < indented_s / 2
