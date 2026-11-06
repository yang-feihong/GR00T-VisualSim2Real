"""Optional workflow-owned derived caches, isolated from the shared Kit cache."""

import os
import shlex
from pathlib import Path


def configure_derived_cache(args):
    root = os.environ.get("AUTO_OPEN_DERIVED_CACHE_ROOT")
    if not root:
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", str(args.device)).replace(",", "_").replace(":", "_")
    directory = Path(root).expanduser().resolve() / args.task_kind / f"gpu{visible}"
    directory.mkdir(parents=True, exist_ok=True)
    option = f"--/UJITSO/datastore/localCachePath={directory}"
    args.kit_args = " ".join(filter(None, (getattr(args, "kit_args", ""), shlex.quote(option))))
    print(f"[runtime] isolated derived cache: {directory}", flush=True)
