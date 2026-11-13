"""VLNVerse asset discovery and occupancy clearance; no simulation entry."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from gr00t.rl.simulator.isaacsim.vlnverse_corrections import corrected_scene_path


@dataclass(frozen=True)
class VlnverseSceneRecord:
    scene_id: str
    scene_dir: Path
    usd_path: Path
    occupancy_path: Path | None
    occupancy_metadata_path: Path | None
    rooms_path: Path | None

    @property
    def has_navigation_metadata(self) -> bool:
        return (
            self.occupancy_path is not None
            and self.occupancy_metadata_path is not None
        )


def read_occupancy_metadata(path):
    """Read the provider's map extent shared by sampling and map compilation."""
    metadata = json.loads(Path(path).read_text())
    lower = np.asarray(metadata['lower'][:2], dtype=float)
    upper = np.asarray(metadata['upper'][:2], dtype=float)
    scale = float(metadata['scale'])
    if (not np.isfinite([*lower, *upper, scale]).all()
            or scale <= 0 or not (upper > lower).all()):
        raise ValueError('Invalid VLNVerse occupancy metadata: ' + str(path))
    return metadata


def discover_vlnverse_scenes(
    root_dir: str | Path,
    *,
    require_navigation_metadata: bool = True,
    scene_ids: Sequence[str] | None = None,
) -> list[VlnverseSceneRecord]:
    """Return sorted, loadable scene records under a VLNVerse asset root."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"VLNVerse scene root does not exist: {root}")

    allowed = set(scene_ids or ())
    records: list[VlnverseSceneRecord] = []
    for scene_dir in sorted(root.glob("kujiale_*")):
        if not scene_dir.is_dir() or (allowed and scene_dir.name not in allowed):
            continue
        usd_path = scene_dir / "start_result_navigation.usd"
        if not usd_path.is_file():
            continue
        occupancy_path = scene_dir / "occupancy.png"
        occupancy_metadata_path = scene_dir / "occupancy.json"
        rooms_path = scene_dir / "rooms.json"
        record = VlnverseSceneRecord(
            scene_id=scene_dir.name,
            scene_dir=scene_dir,
            usd_path=usd_path,
            occupancy_path=occupancy_path if occupancy_path.is_file() else None,
            occupancy_metadata_path=(
                occupancy_metadata_path if occupancy_metadata_path.is_file() else None
            ),
            rooms_path=rooms_path if rooms_path.is_file() else None,
        )
        if require_navigation_metadata and not record.has_navigation_metadata:
            continue
        record = replace(record, usd_path=corrected_scene_path(record.usd_path))
        records.append(record)

    if not records:
        qualifier = " with navigation metadata" if require_navigation_metadata else ""
        raise RuntimeError(f"No VLNVerse scenes{qualifier} found under {root}")
    missing = allowed.difference(record.scene_id for record in records)
    if missing:
        raise ValueError(f"Requested VLNVerse scenes are unavailable: {sorted(missing)}")
    return records


def _clearance_mask(free_mask: np.ndarray, radius_pixels: int) -> np.ndarray:
    if radius_pixels <= 0:
        return free_mask.copy()
    blocked = (~free_mask).astype(np.int32)
    padded = np.pad(blocked, radius_pixels, constant_values=1)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    width = 2 * radius_pixels + 1
    window_sum = (
        integral[width:, width:]
        - integral[:-width, width:]
        - integral[width:, :-width]
        + integral[:-width, :-width]
    )
    return free_mask & (window_sum == 0)
