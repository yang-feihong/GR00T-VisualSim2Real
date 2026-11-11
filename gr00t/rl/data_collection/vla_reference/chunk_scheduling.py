"""Shared action-chunk scheduling semantics for VLA deployment clients."""

from __future__ import annotations

from enum import Enum


class ChunkSchedulingMode(str, Enum):
    RTC = "RTC"
    SYNC = "SYNC"

    @classmethod
    def parse(cls, value: str) -> "ChunkSchedulingMode":
        try:
            return cls(str(value).strip().upper())
        except ValueError as exc:
            choices = ", ".join(mode.value for mode in cls)
            raise ValueError(f"chunk scheduling mode must be one of: {choices}") from exc


def chunk_install_start_index(
    mode: ChunkSchedulingMode,
    *,
    current_step: int,
    source_step: int,
    execution_started: bool,
) -> int:
    """Return the first executable row when a newly inferred chunk is installed."""
    if mode is ChunkSchedulingMode.SYNC or not execution_started:
        return 0
    return max(0, int(current_step) - int(source_step))


def observation_due(step: int, high_hz: float, low_hz: float) -> bool:
    if step <= 0:
        return step == 0
    return int(step * high_hz // low_hz) > int((step - 1) * high_hz // low_hz)


def may_install_chunk(
    mode: ChunkSchedulingMode,
    *,
    execution_enabled: bool,
    current_chunk_exhausted: bool,
) -> bool:
    """Whether consuming the latest network result may replace the current chunk."""
    return bool(
        mode is ChunkSchedulingMode.RTC
        or not execution_enabled
        or current_chunk_exhausted
    )


def should_submit_observation(
    mode: ChunkSchedulingMode,
    *,
    step: int,
    high_hz: float,
    low_hz: float,
    execution_enabled: bool,
    completed_chunk: bool,
) -> bool:
    """Choose between periodic RTC replanning and stop-and-wait chunk scheduling."""
    if mode is ChunkSchedulingMode.SYNC and execution_enabled:
        return bool(completed_chunk)
    return observation_due(step, high_hz, low_hz)


def should_submit_camera_observation(
    mode: ChunkSchedulingMode,
    *,
    image_generation: int,
    last_submitted_generation: int,
    execution_enabled: bool,
    completed_chunk: bool,
    sync_wait_after_generation: int | None,
) -> tuple[bool, int | None]:
    """Schedule inference from an independent camera clock.

    RTC consumes every new camera tick. SYNC records the camera generation at
    chunk completion and consumes the first strictly newer tick, so it never
    reuses an image captured while the previous chunk was executing.
    """
    if mode is ChunkSchedulingMode.RTC or not execution_enabled:
        return image_generation > last_submitted_generation, None
    if sync_wait_after_generation is not None:
        submit = image_generation > sync_wait_after_generation
        return submit, None if submit else sync_wait_after_generation
    if completed_chunk:
        return False, image_generation
    return False, None
