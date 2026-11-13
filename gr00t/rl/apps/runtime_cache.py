"""Optional workflow-owned derived caches, isolated from the shared Kit cache."""

import os
import shlex
import tempfile
from pathlib import Path

_local_cache = None


def derived_cache_directory(name):
    """Keep scene derivatives inside the launcher's disposable batch cache."""
    global _local_cache
    root = os.environ.get('AUTO_OPEN_DERIVED_CACHE_ROOT')
    if root is None:
        # Direct diagnostic callers still get a process-owned temporary cache;
        # they must not create a permanent task/log directory as a side effect.
        if _local_cache is None:
            _local_cache = tempfile.TemporaryDirectory(prefix='manipulation-derived-')
        root = _local_cache.name
    directory = Path(root).expanduser().resolve() / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def configure_derived_cache(args):
    root = os.environ.get("AUTO_OPEN_DERIVED_CACHE_ROOT")
    if not root:
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", str(args.device)).replace(",", "_").replace(":", "_")
    directory = Path(root).expanduser().resolve() / f"gpu{visible}"
    directory.mkdir(parents=True, exist_ok=True)
    option = f"--/UJITSO/datastore/localCachePath={directory}"
    args.kit_args = " ".join(filter(None, (getattr(args, "kit_args", ""), shlex.quote(option))))
    print(f"[runtime] isolated derived cache: {directory}", flush=True)
