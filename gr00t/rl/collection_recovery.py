"""Classify infrastructure startup failures without changing seed ownership."""

import json
from pathlib import Path
import re


def initialization_retry_plan(log_text, seeds, task):
    """Only a recorded initialization watchdog permits an automatic retry.

    Completed canonical physics is reused through the official launcher's own
    validation. Execution failures, GPU errors and missing geometry do not
    become retryable merely because a process returned a nonzero exit code.
    """
    paths = re.findall(r"see (\S+/logs/rank\d+\.console\.log)", log_text)
    if not paths:
        return None
    console = Path(paths[-1])
    fault_path = console.with_name(console.name.replace('.console.log', '.watchdog_error.json'))
    try:
        fault = json.loads(fault_path.read_text())
    except (OSError, ValueError):
        # Kit may crash natively before the first simulation/replay tick.
        # Require both an explicit native crash and the supervisor's startup
        # state; a generic nonzero exit must never authorize a retry.
        if not re.search(r'\bexit=-(?:6|11);', log_text):
            return None
        try:
            health = json.loads((console.parent.parent / 'rank_health.json').read_text())
            rank = re.search(r'rank(\d+)\.console', console.name).group(1)
            state = health['ranks'][rank]
            native_log = console.read_text(errors='replace')
        except (OSError, ValueError, KeyError, AttributeError):
            return None
        if '[Fatal]' not in native_log and 'Fatal Python error:' not in native_log:
            return None
        fault = dict(state, reason='native_startup_crash')
        fault_path = console.parent.parent / 'rank_health.json'
    if (fault.get('reason') not in ('rank_stalled', 'native_startup_crash')
            or fault.get('phase') != 'initialization'):
        return None
    if fault.get('progress_token') is not None:
        return None
    data = next((p.parent for p in console.parents if p.name in ('canonical', 'work')), None)
    if data is None:
        return None
    expected = sorted(seeds)
    # The maintained launcher writes auto_open_v1_seeds..., not
    # auto_open_<task>_v1_seeds.... Prefer the completed physics named by this
    # attempt; another historical run of the same seeds is not its provenance.
    completed = re.findall(
        r'(?:AutoOpen none phase completed: (\S+)/manifest\.json|'
        r'\[workflow\] canonical reused without physics: (\S+))', log_text
    )
    if completed:
        candidates = [Path(next(value for value in completed[-1] if value))]
    else:
        prefixes = (f'auto_open_v1_seeds{min(seeds)}-{max(seeds)}_',
                    f'auto_open_{task}_v1_seeds{min(seeds)}-{max(seeds)}_')
        candidates = list({p for prefix in prefixes
                           for p in (data / 'canonical').glob(prefix + '*')})
    canonicals = []
    for path in candidates:
        if path.parent != data / 'canonical':
            continue
        try:
            report = json.loads((path / 'acceptance_report.json').read_text())
        except (OSError, ValueError):
            continue
        if (sorted(report.get('requested_seeds', [])) == expected
                and report.get('total_episodes') == len(expected)
                and not report.get('exceptions')
                and (path / 'workflow_source.json').is_file()):
            canonicals.append(path)
    # Ambiguous physics histories must be reviewed, never chosen by timestamp.
    if len(canonicals) > 1:
        return None
    if not canonicals and 'work' in [p.name for p in console.parents]:
        return None
    return dict(reason=fault['reason'], watchdog=str(fault_path),
                reuse_canonical=str(canonicals[0]) if canonicals else None)
