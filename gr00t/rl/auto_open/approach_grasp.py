"""Qualify sampled approach stances with the execution grasp planner."""
import torch
from gr00t.rl.auto_open.joint_grasp_precheck import qualify_pregrasp
from gr00t.rl.robot_control.motion_math import _quat_multiply, _yaw_quat, _yaw_from_wxyz


class ApproachGraspAcceptance:
    """Evaluate the planned arrival, never teleport or mutate the live state.

    The published stance distribution only proposes tuples. Admission uses the
    same complete grasp search as the stage boundary, including strict contact
    geometry, scene clearance, path IK and press/turn/return IK. At actual arrival
    the same search runs on measured state to account for execution error.
    """

    def __init__(self, planner, fsm, state):
        self.planner, self.fsm, self.state = planner, fsm, state

    def __call__(self, rows, timeline, commands, local_rows, positions, orientations):
        state = self.state
        keys = ('root_states', 'dof_pos', 'ee_pos', 'ee_orn',
                'ee_goal_cart_world', 'ee_goal_orn_quat_world',
                'gripper_position', 'gripper_command')
        predicted = dict(state)
        predicted.update({key: state[key].clone() for key in keys})
        tick = timeline.length[local_rows] - 1
        goal = timeline.poses[local_rows, tick]
        root = predicted['root_states']
        yaw = _yaw_from_wxyz(root[rows, 3:7])
        root[rows, :2] = goal[:, :2].to(root)
        root[rows, 3:7] = _quat_multiply(
            _yaw_quat(goal[:, 2] - yaw), root[rows, 3:7]).to(root)
        root[rows, 7:] = 0
        predicted['dof_pos'][rows[:, None], self.planner.arm_joint_ids[None]] = commands[local_rows, tick].to(predicted['dof_pos'])
        for key in ('ee_pos', 'ee_goal_cart_world'):
            predicted[key][rows] = positions[local_rows, tick].to(predicted[key])
        for key in ('ee_orn', 'ee_goal_orn_quat_world'):
            predicted[key][rows] = orientations[local_rows, tick].to(predicted[key])
        # Approach commands the closed aperture throughout its base/arm route.
        for key in ('gripper_position', 'gripper_command'):
            predicted[key][rows] = self.fsm.q_closed[rows, None].to(predicted[key])
        try:
            result = qualify_pregrasp(self.planner, self.fsm, predicted, rows)
            journal = getattr(self.fsm.env, 'planning_journal', None)
            if journal is not None:
                journal.diagnostics(rows, 'approach_grasp_qualification', {
                    'root_states': predicted['root_states'][rows],
                    'dof_pos': predicted['dof_pos'][rows],
                    'ee_goal_cart_world': predicted['ee_goal_cart_world'][rows],
                    'ee_goal_orn_quat_world': predicted['ee_goal_orn_quat_world'][rows],
                    'joint_checked': result['joint_checked'],
                    'joint_ok': result['joint_ok'],
                    'followup_ok': result['followup_ok'],
                    'failed_samples': result['failed_samples'],
                    **result['diagnostics']})
            return result['valid'].any(-1)
        finally:
            self.planner.joint_grasp_scene.update(state)
            self.planner.joint_grasp_lever.update(state)
