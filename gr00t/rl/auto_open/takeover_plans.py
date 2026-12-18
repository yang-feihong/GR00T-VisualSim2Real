"""Per-row motion lifetime at an expert re-entry boundary.

Geometry, randomization and command history survive; admitted motion does not.
Ordinary expert stage transitions deliberately do not call this function.
"""

# Every path bank owned by TensorDoorFSM/runtime, including coupled base/arm
# motion. Keep optional pull banks here too; push is the current DAgger task.
MOTION_BANKS = (
    'approach_trajectory', 'coupled_approach_ee', 'grasp_path', 'turn_path',
    'release_restore_path', 'panel_arrival_path', 'panel_station_trajectory',
    'through_trajectory', 'pull_base_trajectory', 'pull_insert_path', 'pull_open_path',
)
PLAN_FLAGS = (
    'release_restore_ready', 'panel_contact_plan_valid',
    'panel_ee_recovery_valid', 'panel_contact_orientation_seed_valid',
    'through_motion_ready', 'through_reset_started', 'through_arm_only', 'reset_handle_command_complete',
)


def invalidate_expert_motion(fsm, planner, rows):
    """Discard all prior admitted paths for these rows before choosing a stage.

    In particular RELEASE_HANDLE may hand its trajectory to normal expert
    stowing, but that permission cannot survive an intervening model visit.
    Never clear EE references, gripper commands or actuator limiter history:
    the new planner must start at the last command, with current measured
    geometry used for physical validation.
    """
    for name in MOTION_BANKS:
        bank = getattr(fsm, name, None)
        if bank is not None:
            bank.clear(rows)
    for name in PLAN_FLAGS:
        flag = getattr(fsm, name, None)
        if flag is not None:
            flag[rows] = False
    handoff = getattr(fsm, 'release_handoff', None)
    if handoff is not None:
        handoff[rows] = 0
    recovery = getattr(fsm, 'handle_command_recovery', None)
    if recovery is not None:
        recovery.active[rows] = False
        recovery.first[rows] = False
        recovery.streak[rows] = 0
    feedback = getattr(fsm, 'grasp_feedback', None)
    if feedback is not None:
        feedback.begin(rows)
    cache = getattr(planner, 'pull_open_cache', None)
    if cache is not None:
        cache['valid'][rows] = False
