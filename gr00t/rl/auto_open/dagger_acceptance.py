"""Mixed-policy outcome over the shared dataset and formal door diagnostics."""

import math


def evaluate_push_dagger_episode(episode, *, ee_recording_mode):
    from gr00t.rl.data_collection.door_acceptance import evaluate_door_episode
    from gr00t.rl.robot_control.acceptance import MIDDLE_PRESET_POSITION_TOLERANCE_RAD
    reference_reasons, _, reference_metrics = evaluate_door_episode(
        episode, ee_recording_mode=ee_recording_mode)
    terminal = episode.diagnostics.get('dagger', {}).get('terminal', {})
    sources = episode.diagnostics.get('dagger', {}).get('control_sources', [])
    clearance = terminal.get('tail_clearance_m', float('-inf'))
    reasons = []
    if not episode.outcome.get('terminal_success'):
        reasons.append('dagger_task_incomplete')
    if not math.isfinite(clearance) or clearance < 0 or not terminal.get('door_open'):
        reasons.append('dagger_whole_robot_not_through')
    middle_error = terminal.get('middle_joint_error_rad', float('inf'))
    if not math.isfinite(middle_error) or not 0 <= middle_error < MIDDLE_PRESET_POSITION_TOLERANCE_RAD:
        reasons.append('dagger_middle_preset_not_reached')
    if len(sources) != len(episode.action) or any(s not in ('model', 'expert') for s in sources):
        reasons.append('dagger_control_sources_missing_or_misaligned')
    # The shared DatasetWriter still validates all shapes, finite values,
    # command/audit alignment and camera frames. Formal sequential stage and
    # terminal-settling diagnostics are retained as evidence for this mixed
    # trajectory; its task outcome requires whole-robot crossing and measured
    # middle preset at the same recorded terminal boundary.
    # Batch reports consume the shared physical/contact metric fields directly.
    # Preserve those observations even though mixed-policy acceptance uses its
    # own outcome rules rather than the formal expert's sequential checks.
    return reasons, None, dict(reference_metrics, dagger_terminal=terminal,
        dagger_source_frames={name:sources.count(name) for name in ('model', 'expert')},
        formal_expert_reference_reasons=reference_reasons,
        formal_expert_reference_metrics=reference_metrics)
