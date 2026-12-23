"""Fixed executable entry for rule-based door opening and collection."""
from __future__ import annotations

import faulthandler
import os
import signal

from gr00t.rl.startup_timing import get_startup_timing

_startup_imports = get_startup_timing().begin('entry.imports')

if __name__ == "__main__" and os.environ.get("AUTO_OPEN_FIXED_ENTRY") != "run_auto_open.sh":
    raise SystemExit(
        "Direct AutoOpen invocation is disabled. Use a maintained entry in gr00t/rl/scripts/."
    )

faulthandler.enable()
if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads=True)

# Retain the historical script imports as aliases to the shared definitions.
with get_startup_timing().phase('entry.import_controller'):
    from gr00t.rl.auto_open.controller import (
        DoorController,
        Stage,
        STAGE_SPECS,
        THROUGH_ENTRY_STABILITY_FRAMES,
        THROUGH_ENTRY_UPRIGHT_COS,
    )


def main():
    from gr00t.rl.apps.manipulation import main as run_manipulation

    return run_manipulation()


get_startup_timing().end(_startup_imports)


if __name__ == "__main__":
    main()
