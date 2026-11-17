"""Shared stage execution vocabulary; task mappings stay in each task."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class BaseMode(str, Enum):
    STOP = "stop"
    TARGET = "target"
    TRAJECTORY = "trajectory"


class ArmMode(str, Enum):
    TARGET = "ee_target"
    TRAJECTORY = "ee_trajectory"
    JOINT = "joint_target"


class GoalSource(str, Enum):
    DIRECT = "direct"
    CANDIDATES = "candidates"


@dataclass(frozen=True)
class StageInterface:
    base: BaseMode
    arm: ArmMode | None
    goal_source: GoalSource = GoalSource.DIRECT
