"""Common passive trajectory-planning interfaces for base, EE and joints.

Base planners vary x/y/yaw with a fixed joint snapshot. EE/joint planners hold
root_states fixed; no gait, body bounce or crouch simulation is performed.
Collision adapters and task targets are supplied by callers, never imported
from tasks. These are sampled geometric predictions, not real contact tests.
"""

from gr00t.rl.robot_control.pose_collision import (
    RobotPoseCollision, plan_pose_routes, sample_pose_routes, search_pose_routes,
)
from gr00t.rl.robot_control.ee_planning import plan_ee_path
from gr00t.rl.robot_control.joint_planning import plan_joint_path

__all__ = [
    "RobotPoseCollision", "plan_pose_routes", "sample_pose_routes", "search_pose_routes",
    "plan_ee_path", "plan_joint_path",
]
