from __future__ import annotations

import json
import os
from pathlib import Path


RUN_METADATA_FILENAME = "run_metadata.json"


def get_log_root(args) -> Path:
    from legged_gym.envs.manip_loco.b2z1_config import B2Z1IsaacLabCfg

    cfg = B2Z1IsaacLabCfg()
    return Path(args.log_root or os.environ.get("LEGGED_GYM_LOG_ROOT", cfg.paths.log_root))


def get_run_log_dir(args) -> Path:
    proj_name = args.proj_name or f"{args.task}-low"
    if not args.exptid:
        raise ValueError("--exptid is required when --ckpt_path is not set.")
    return get_log_root(args) / proj_name / args.exptid


def get_run_metadata_filename(filename=None):
    if filename is not None:
        return filename
    return os.environ.get("LEGGED_GYM_RUN_METADATA_FILENAME", RUN_METADATA_FILENAME)


def get_run_metadata_path(log_dir, filename=None) -> Path:
    return Path(log_dir) / get_run_metadata_filename(filename)


def load_run_metadata(log_dir, filename=None):
    log_dir = Path(log_dir)
    preferred_path = get_run_metadata_path(log_dir, filename=filename)
    metadata_candidates = []
    if preferred_path.is_file():
        metadata_candidates.append(preferred_path)

    extra_candidates = [
        path for path in log_dir.glob("run_metadata*.json")
        if path.is_file() and path not in metadata_candidates
    ]
    extra_candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    metadata_candidates.extend(extra_candidates)

    if not metadata_candidates:
        return None

    metadata_path = metadata_candidates[0]
    with metadata_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["_source"] = str(metadata_path)
    return data


def checkpoint_model_path(args) -> Path:
    if args.ckpt_path:
        return Path(args.ckpt_path).resolve()
    run_dir = get_run_log_dir(args)
    ckpt = str(args.checkpoint or "-1")
    if ckpt == "-1":
        candidates = []
        for path in run_dir.glob("model_*.pt"):
            stem = path.stem.replace("model_", "", 1)
            try:
                candidates.append((int(stem), path))
            except ValueError:
                continue
        if not candidates:
            raise FileNotFoundError(f"No model_*.pt checkpoints found in {run_dir}")
        return max(candidates, key=lambda item: item[0])[1].resolve()
    return (run_dir / f"model_{ckpt}.pt").resolve()


def checkpoint_number_from_path(path) -> int:
    stem = Path(path).stem
    if stem.startswith("model_"):
        stem = stem.replace("model_", "", 1)
    return int(stem)


def resolved_checkpoint_number(args) -> int:
    ckpt = str(args.checkpoint or "-1")
    if ckpt != "-1":
        return int(ckpt)
    return checkpoint_number_from_path(checkpoint_model_path(args))


def load_checkpoint_metadata(args) -> dict | None:
    if args.run_metadata_path:
        metadata_path = Path(args.run_metadata_path)
        if not metadata_path.exists():
            print(f"[metadata] run metadata not found: {metadata_path}; use CLI args/defaults.")
            return None
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[metadata] failed to parse run metadata {metadata_path}: {exc}; use CLI args/defaults.")
            return None
        metadata["_source"] = str(metadata_path)
    else:
        ckpt_path = checkpoint_model_path(args)
        metadata = load_run_metadata(ckpt_path.parent)
    if metadata is None:
        print(f"[metadata] no run_metadata*.json found; use CLI args/defaults.")
        return None
    return metadata
