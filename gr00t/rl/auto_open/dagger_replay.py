"""Carry recorded DAgger attribution through the formal image-only replay."""
import json
from pathlib import Path
import shutil


def load_dagger_diagnostics(source_shard):
    path = Path(source_shard)/'episodes/episode_000000/diagnostics.json'
    diagnostics = json.loads(path.read_text())
    if 'dagger' not in diagnostics:
        raise ValueError(f'DAgger canonical diagnostics missing: {path}')
    return diagnostics


def copy_dagger_control_log(source_shard, output_shard):
    source = Path(source_shard)/'meta/dagger_control.jsonl'
    output = Path(output_shard)/'meta/dagger_control.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output)
