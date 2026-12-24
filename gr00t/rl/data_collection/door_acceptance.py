"""Door acceptance predicates. Recording is exclusively in data_collection.episode."""
from __future__ import annotations
import numpy as np
from gr00t.rl.simulator.isaacsim.scene_semantics import is_walkable_ground_path
from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
from .schema import CONTROL_HZ
from .auto_open_standard import (TERMINAL_ARM_JOINT_SPEED_RAD_S,
    TERMINAL_BASE_ANGULAR_SPEED_RAD_S, TERMINAL_BASE_LINEAR_SPEED_M_S,
    TERMINAL_DOOR_SPEED_RAD_S, TERMINAL_GRIPPER_SPEED_RAD_S,
    TERMINAL_STABILITY_FRAMES, derive_stage_boundaries)

ROUND_TRIP_WINDOW_FRAMES = 5
BASE_ROUND_TRIP_JUMP = 0.15
BASE_ROUND_TRIP_RETURN_TOLERANCE = 0.03
ARM_ROUND_TRIP_JUMP = 0.05
ARM_ROUND_TRIP_RETURN_TOLERANCE = 0.015
# Zero-command tolerance only; an opening has no prescribed peak aperture.
GRIPPER_CLOSED_TOLERANCE_RAD = 1.0e-4
HANDLE_STOW_CONTACT_GRACE_FRAMES = CONTROL_HZ  # First second of each stow visit.
CONTACT_PENETRATION_LIMITS_M = {
    "foot_ground": None,  # Foot sphere penetration is recorded but exempt from rejection.
    "gripper_handle": 0.0035,
    "gripper_panel": 0.003,
    "door_internal": 0.001,
}
HANDLE_CONTACT_STAGES = frozenset(
    {
        "GRASP_HANDLE",
        "PRESS_HANDLE",
        "OPEN_DOOR_WITH_HANDLE",
        "RESET_HANDLE",
        "RELEASE_HANDLE",  # Legacy recordings; no longer an execution state.
    }
)

DOOR_AUDIT_WIDTHS = {
    "sim_time_ns": None, "base_image_capture_time_ns": None,
    "wrist_image_capture_time_ns": None, "handle_position": None,
    "door_edge_gap_m": None, "arm_joint_position": 6, "arm_joint_velocity": 6,
    "root_linear_velocity_world": 3, "root_angular_velocity_world": 3,
    "door_hinge_velocity": None, "gripper_feedback": None,
    "gripper_target_dispatched": None, "arm_joint_target_dispatched": 6,
    "robot_clear_of_door": None,
}


def _audit_layout_reasons(episode):
    frames = len(episode.observation_state)
    audit = episode.raw_audit
    required = dict(DOOR_AUDIT_WIDTHS)
    required['task_stage' if 'task_stage' in audit else 'autoopen_stage'] = None
    missing = [name for name in required if name not in audit]
    reasons = ["missing_raw_audit_fields:" + ','.join(missing)] if missing else []
    for name, width in required.items():
        if name in audit:
            expected = (frames,) if width is None else (frames, width)
            if np.asarray(audit[name]).shape != expected:
                reasons.append("raw_audit_shape_mismatch:" + name)
    return reasons


def _true_runs(mask):
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask.astype(np.int8), (1, 1))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return tuple((int(start), int(stop)) for start, stop in zip(starts, stops))


def _gripper_open_runs(gripper):
    """Negative commands increase aperture; each run ends on return to zero."""
    return _true_runs(np.asarray(gripper, dtype=np.float64) < -GRIPPER_CLOSED_TOLERANCE_RAD)


def _grasp_hold_targets_valid(stages, targets):
    """Allow only the existing closing slew to finish when pressing begins."""
    holding = np.isin(stages, ("PRESS_HANDLE", "OPEN_DOOR_WITH_HANDLE"))
    step = GRIPPER_COMMAND_MAX_SPEED_RAD_S / CONTROL_HZ
    for start, stop in _true_runs(holding):
        values = targets[start:stop]
        expected = np.zeros(stop - start)
        if start > 0 and stages[start - 1] == "GRASP_HANDLE" and stages[start] == "PRESS_HANDLE":
            previous = targets[start - 1]
            if not np.isfinite(previous) or previous > 1.0e-6:
                return False
            expected = np.minimum(previous + step * np.arange(1, stop - start + 1), 0.0)
        if (
            not np.all(np.isfinite(values))
            or not np.allclose(values, expected, atol=1.0e-6, rtol=0.0)
            or abs(values[-1]) > 1.0e-6
        ):
            return False
    return True


def _grasp_reopens_after_closure(stages,targets):
    """A grasp run may open once during approach, then close without reopening."""
    for start,stop in _true_runs(np.asarray(stages)=='GRASP_HANDLE'):
        delta=np.diff(targets[start:stop])
        closing=np.flatnonzero(delta>1e-6)
        if len(closing) and np.any(delta[closing[0]+1:] < -1e-6):
            return True
    return False


def _gripper_release_start(gripper):
    """Second opening's first command, after the first opening returns to zero."""
    runs = _gripper_open_runs(gripper)
    return runs[1][0] if len(runs) >= 2 else None


def legacy_expert_sources_allowed(provenance, diagnostics):
    """Only unmarked historical pure-expert data may omit attribution entirely."""
    return ("control_source_annotation_version" not in provenance
            and not provenance.get("dagger") and "dagger" not in diagnostics
            and "control_sources" not in diagnostics)


def episode_control_sources(episode):
    """Read the shared annotation, including existing mixed-control recordings."""
    diagnostics = getattr(episode, "diagnostics", {}) or {}
    if legacy_expert_sources_allowed(getattr(episode, "provenance", {}) or {}, diagnostics):
        return np.full(len(episode.action), "expert", dtype=object)
    return np.asarray(diagnostics.get("control_sources",
        diagnostics.get("dagger", {}).get("control_sources", ())), dtype=object)


def episode_expert_command_mask(episode, sources):
    """Ownership can already be expert while a recorded handoff holds model targets."""
    expert = sources == "expert"
    diagnostics = getattr(episode, "diagnostics", {}) or {}
    for event in diagnostics.get("dagger", {}).get("switches", ()):
        frame = event.get("step")
        if event.get("event") == "ee_handoff" and isinstance(frame, int) and 0 <= frame < len(expert):
            expert[frame] = False
    return expert


def _expert_contact_frames(sources):
    """Only model-to-expert handoffs get a one-second abnormal-contact grace."""
    expert = sources == "expert"
    checked = expert.copy()
    starts = np.flatnonzero(expert[1:] & (sources[:-1] == "model")) + 1
    for start in starts:
        checked[start:start + CONTROL_HZ] = False
    return checked


def _short_round_trips(
    values,
    *,
    jump_threshold,
    return_tolerance,
    require_sign_reversal=False,
    require_isolated_jump=False,
):
    """Find a large dispatched-target jump that returns within 100 ms."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    events = []
    for frame in range(1, len(values)):
        jump = values[frame] - values[frame - 1]
        for component in np.flatnonzero(np.abs(jump) >= jump_threshold):
            if require_isolated_jump and frame >= 2:
                previous_jump = values[frame - 1, component] - values[frame - 2, component]
                if previous_jump * jump[component] > 0.0 and abs(previous_jump) >= 0.5 * abs(
                    jump[component]
                ):
                    continue
            if require_sign_reversal and not (
                values[frame - 1, component] * values[frame, component] < 0.0
            ):
                continue
            stop = min(frame + ROUND_TRIP_WINDOW_FRAMES + 1, len(values))
            returned = np.flatnonzero(
                np.abs(values[frame + 1 : stop, component] - values[frame - 1, component])
                <= return_tolerance
            )
            if len(returned) == 0:
                continue
            return_frame = frame + 1 + int(returned[0])
            events.append(
                {
                    "frame": int(frame),
                    "return_frame": int(return_frame),
                    "component": int(component),
                    "jump": float(jump[component]),
                }
            )
    return events


def _expert_arm_round_trips(targets, expert):
    """Inspect each uninterrupted expert segment without stitching across handoffs."""
    events = []
    for start, stop in _true_runs(expert):
        for event in _short_round_trips(
                targets[start:stop], jump_threshold=ARM_ROUND_TRIP_JUMP,
                return_tolerance=ARM_ROUND_TRIP_RETURN_TOLERANCE,
                require_isolated_jump=True):
            events.append(dict(event, frame=event['frame'] + start,
                               return_frame=event['return_frame'] + start))
    return events


def _panel_release_contact_frames(episode, stages):
    """Only inherit an existing push contact until its first separation while stowing."""
    contact_frames = set()
    for row in episode.raw_contacts:
        leaves = {str(row.get(name, "")).rsplit("/", 1)[-1]
                  for name in ("body_a_path", "body_b_path")}
        if ("door_panel" in leaves and leaves & {"link06", "gripperMover"}
                and any(float(row.get(name, 0.0)) != 0.0 for name in
                        ("max_contact_force", "max_normal_impulse", "max_penetration_depth"))):
            contact_frames.add(int(row.get("frame_index", -1)))
    reset = np.asarray(episode.raw_audit.get("arm_reset_dispatched", []), dtype=bool)
    allowed = set()
    for frame in range(1, len(stages)):
        if stages[frame] != "PASS_THROUGH_DOORWAY" or stages[frame - 1] != "PUSH_PANEL_OPEN":
            continue
        if frame - 1 not in contact_frames:
            continue
        while (frame < len(stages) and stages[frame] == "PASS_THROUGH_DOORWAY"
               and frame in contact_frames and frame < len(reset) and reset[frame]):
            allowed.add(frame)
            frame += 1
    return allowed


def _handle_stow_contact_frames(stages, opening=None):
    """Keep stationary release and the following one-second departure clock.

    Old recordings without the prefix flag already have separate release rows.
    """
    allowed = set()
    for start, stop in _true_runs(np.asarray(stages) == "STOW_ARM_AND_CLOSE_GRIPPER"):
        departure = start
        if opening is not None:
            while departure < stop and departure < len(opening) and opening[departure]:
                departure += 1
        allowed.update(range(start, min(stop, departure + HANDLE_STOW_CONTACT_GRACE_FRAMES)))
    return allowed



def _foot_frame_contact(path_a, path_b):
    robot, scene = (path_a, path_b) if '/Robot/' in path_a else (path_b, path_a)
    return ('/Robot/' in robot and robot.rsplit('/', 1)[-1].endswith('_foot')
            and '/Robot/' not in scene
            and bool({'source_frame', 'door_frame'} & set(scene.split('/'))))


def _native_door_ground_support(episode,row,path_a,path_b):
    """VLN collision meshes can include horizontal floor faces at ground level.

    Only foot support below the measured closed leaf bottom (+2mm) qualifies;
    side impacts and raised wall/furniture surfaces retain normal rejection.
    """
    provenance=getattr(episode,'provenance',None) or {}
    record=provenance.get('vlnverse_doorway')
    if record is None:
        return False
    robot=path_a if '/Robot/' in path_a else path_b
    scene=path_b if robot==path_a else path_a
    if not robot.rsplit('/',1)[-1].endswith('_foot'):
        return False
    if '/VlnverseScene/' not in scene:
        return False
    target=(provenance.get('door_asset') or {}).get('stage_prim_path')
    if target and (scene==target or scene.startswith(target+'/')):
        return False
    point=row.get('contact_point_world');normal=row.get('contact_normal_world')
    if point is None or normal is None:
        return False
    support_top=max(.005,float(record['center'][2])+.002)
    # Native convex-mesh edge contacts can blend a horizontal floor normal
    # with an adjacent side face. A <=20deg support normal at ground height
    # is walkable; vertical obstacle contacts remain abnormal.
    return -.005<=float(point[2])<=support_top and abs(float(normal[2]))>=float(np.cos(np.deg2rad(20.)))


def _contact_acceptance_summary(episode, stages, *, abnormal_frames=None):
    abnormal = []
    release_frames = _panel_release_contact_frames(episode, stages)
    release_contacts = []
    handle_stow_frames = _handle_stow_contact_frames(stages, episode.raw_audit.get("release_opening"))
    handle_stow_contacts = []
    penetration_violations = []
    class_maxima = {
        name: {"rows": 0, "max_penetration_m": 0.0} for name in CONTACT_PENETRATION_LIMITS_M
    }
    for row in episode.raw_contacts:
        force = float(row.get("max_contact_force", 0.0))
        impulse = float(row.get("max_normal_impulse", 0.0))
        penetration = float(row.get("max_penetration_depth", 0.0))
        if force == 0.0 and impulse == 0.0 and penetration == 0.0:
            continue
        frame = int(row.get("frame_index", -1))
        stage = str(stages[frame]) if 0 <= frame < len(stages) else "UNKNOWN"
        path_a = str(row.get("body_a_path", ""))
        path_b = str(row.get("body_b_path", ""))
        leaf_a = path_a.rsplit("/", 1)[-1]
        leaf_b = path_b.rsplit("/", 1)[-1]
        leaves = {leaf_a, leaf_b}
        joined = path_a + "|" + path_b
        contact_class = None
        if is_walkable_ground_path(path_a) or is_walkable_ground_path(path_b):
            robot_leaf = leaf_b if is_walkable_ground_path(path_a) else leaf_a
            if robot_leaf.endswith("_foot"):
                contact_class = "foot_ground"
            else:
                abnormal.append(
                    {
                        "frame": frame,
                        "stage": stage,
                        "pair": [leaf_a, leaf_b],
                        "force_n": force,
                        "impulse_ns": impulse,
                        "reason": "non_foot_robot_ground_contact",
                    }
                )
        elif _foot_frame_contact(path_a, path_b) or _native_door_ground_support(episode,row,path_a,path_b):
            contact_class = "foot_ground"
        elif "door_handle" in leaves and leaves & {"link06", "gripperMover"}:
            contact_class = "gripper_handle"
            stow_grace = frame in handle_stow_frames
            if stage in HANDLE_CONTACT_STAGES or stow_grace:
                if stow_grace:
                    handle_stow_contacts.append({"frame": frame, "pair": [leaf_a, leaf_b],
                                                    "force_n": force, "impulse_ns": impulse})
            else:
                abnormal.append(
                    {
                        "frame": frame,
                        "stage": stage,
                        "pair": [leaf_a, leaf_b],
                        "force_n": force,
                        "impulse_ns": impulse,
                        "reason": "handle_contact_outside_allowed_stage",
                    }
                )
        elif "door_panel" in leaves and leaves & {"link06", "gripperMover"}:
            contact_class = "gripper_panel"
            if frame in release_frames:
                release_contacts.append({"frame": frame, "pair": [leaf_a, leaf_b],
                                         "force_n": force, "impulse_ns": impulse})
        elif "/Robot/" not in joined and "ground" not in joined.lower():
            contact_class = "door_internal"
        else:
            abnormal.append(
                {
                    "frame": frame,
                    "stage": stage,
                    "pair": [leaf_a, leaf_b],
                    "force_n": force,
                    "impulse_ns": impulse,
                    "reason": "unclassified_robot_environment_contact",
                }
            )
        if contact_class is None:
            continue
        metrics = class_maxima[contact_class]
        metrics["rows"] += 1
        metrics["max_penetration_m"] = max(float(metrics["max_penetration_m"]), penetration)
        limit = CONTACT_PENETRATION_LIMITS_M[contact_class]
        if limit is not None and penetration > limit:
            penetration_violations.append(
                {
                    "frame": frame,
                    "stage": stage,
                    "pair": [leaf_a, leaf_b],
                    "class": contact_class,
                    "penetration_m": penetration,
                    "limit_m": limit,
                }
            )
    ignored_abnormal = []
    if abnormal_frames is not None:
        ignored_abnormal = [row for row in abnormal
            if 0 <= row["frame"] < len(abnormal_frames) and not abnormal_frames[row["frame"]]]
        abnormal = [row for row in abnormal
            if not 0 <= row["frame"] < len(abnormal_frames) or abnormal_frames[row["frame"]]]
    return {
        "abnormal": abnormal,
        "ignored_abnormal": ignored_abnormal,
        "penetration_violations": penetration_violations,
        "class_maxima": class_maxima,
        "penetration_limits_m": dict(CONTACT_PENETRATION_LIMITS_M),
        "push_to_through_release_contacts": release_contacts,
        "handle_stow_grace_contacts": handle_stow_contacts,
    }


def _physical_acceptance_reasons(episode, boundary, *, control_sources=None):
    """Validate physical requirements that are not boundary-only checks."""
    audit = episode.raw_audit
    reasons = []
    frames = len(episode.observation_state)
    sources = (np.full(frames, "expert", dtype=object) if control_sources is None
               else np.asarray(control_sources, dtype=object))
    expert = episode_expert_command_mask(episode, sources)
    layout_reasons = _audit_layout_reasons(episode)
    if layout_reasons:
        return layout_reasons

    expected_ns = np.arange(frames, dtype=np.int64) * 20_000_000
    sim_time_ns = np.asarray(audit["sim_time_ns"], dtype=np.int64)
    if sim_time_ns.shape != (frames,) or not np.array_equal(sim_time_ns, expected_ns):
        reasons.append("invalid_50hz_sim_timestamps")
    if bool(episode.provenance.get("images_enabled", True)):
        base_camera_ns = np.asarray(audit["base_image_capture_time_ns"], dtype=np.int64)
        wrist_camera_ns = np.asarray(audit["wrist_image_capture_time_ns"], dtype=np.int64)
        if (
            base_camera_ns.shape != (frames,)
            or wrist_camera_ns.shape != (frames,)
            or np.any(np.abs(base_camera_ns - expected_ns) > 10_000_000)
            or np.any(np.abs(wrist_camera_ns - expected_ns) > 10_000_000)
            or np.any(np.abs(base_camera_ns - wrist_camera_ns) > 10_000_000)
        ):
            reasons.append("camera_timestamps_outside_10ms_tolerance")

    action = np.asarray(episode.action, dtype=np.float32)
    stages = np.asarray(audit.get("task_stage", audit.get("autoopen_stage", ())), dtype=str)
    # Passage admission belongs to the FSM. Do not impose a second fixed
    # projection margin on recorded transitions; actual contacts remain audited.
    arm_targets = np.asarray(audit["arm_joint_target_dispatched"], dtype=np.float64)
    gripper_dispatched = np.asarray(audit["gripper_target_dispatched"], dtype=np.float64)
    base_round_trips = _short_round_trips(
        action[:, :3],
        jump_threshold=BASE_ROUND_TRIP_JUMP,
        return_tolerance=BASE_ROUND_TRIP_RETURN_TOLERANCE,
        require_sign_reversal=True,
    )
    arm_round_trips = _expert_arm_round_trips(arm_targets, expert)
    if base_round_trips:
        first = base_round_trips[0]
        reasons.append(
            "base_command_short_round_trip:"
            f"count={len(base_round_trips)},frame={first['frame']},"
            f"component={first['component']},jump={first['jump']:.6f}"
        )
    if arm_round_trips:
        first = arm_round_trips[0]
        reasons.append(
            "arm_target_short_round_trip:"
            f"count={len(arm_round_trips)},frame={first['frame']},"
            f"joint={first['component'] + 1},jump={first['jump']:.6f}"
        )
    for start, stop in _true_runs(expert):
        expert_stages = stages[start:stop]
        targets = gripper_dispatched[start:stop]
        if _grasp_reopens_after_closure(expert_stages, targets):
            reasons.append("grasp_high_level_target_reopening")
        if not _grasp_hold_targets_valid(expert_stages, targets):
            reasons.append("grasp_hold_high_level_target_not_zero")
    if action.shape == (frames, 25):
        inactive = action[:, 3] > 0.5
        reset = action[:, 4] > 0.5
        if np.any(inactive & reset):
            reasons.append("illegal_arm_mode_1_1")

    handle_angle = np.asarray(audit["handle_position"], dtype=np.float64)
    if len(handle_angle) == 0 or not np.all(np.isfinite(handle_angle)) or np.max(np.abs(handle_angle)) < np.deg2rad(20.0):
        reasons.append("handle_never_reached_20deg")
    if episode.event_frames.get("handle_unlocked") is None:
        reasons.append("handle_never_unlocked_latch")
    from .auto_open_standard import physical_phase_for_autoopen_stage
    traversal_expert = expert & np.asarray([
        physical_phase_for_autoopen_stage(stage) == "traversal" for stage in stages])
    for start, stop in _true_runs(traversal_expert):
        reset_runs = _true_runs(action[start:stop, 4] > 0.5)
        if len(reset_runs) > 1:
            reasons.append(f"stage3_reset_reentered:run_count={len(reset_runs)}")
    if episode.event_frames.get("robot_clear") is None:
        reasons.append("robot_never_cleared_door_plane")

    contact_summary = _contact_acceptance_summary(episode, stages,
        abnormal_frames=_expert_contact_frames(sources) & expert)
    if contact_summary["abnormal"]:
        first = contact_summary["abnormal"][0]
        reasons.append(
            "abnormal_environment_contact:"
            f"count={len(contact_summary['abnormal'])},frame={first['frame']},"
            f"pair={'|'.join(first['pair'])},reason={first['reason']}"
        )
    if contact_summary["penetration_violations"]:
        first = contact_summary["penetration_violations"][0]
        reasons.append(
            "contact_penetration_limit_exceeded:"
            f"count={len(contact_summary['penetration_violations'])},"
            f"frame={first['frame']},class={first['class']},"
            f"depth={first['penetration_m']:.6f},limit={first['limit_m']:.6f}"
        )

    contact_keys = set()
    zero_contact_rows = 0
    duplicate_contact_rows = 0
    noncanonical_contact_rows = 0
    for row in episode.raw_contacts:
        values = (
            float(row.get("max_contact_force", 0.0)),
            float(row.get("max_normal_impulse", 0.0)),
            float(row.get("max_penetration_depth", 0.0)),
        )
        if values == (0.0, 0.0, 0.0):
            zero_contact_rows += 1
        directed_pair = (
            str(row.get("body_a_path", "")),
            str(row.get("body_b_path", "")),
        )
        pair = tuple(sorted(directed_pair))
        if directed_pair != pair:
            noncanonical_contact_rows += 1
        key = (int(row.get("frame_index", -1)), pair)
        if key in contact_keys:
            duplicate_contact_rows += 1
        contact_keys.add(key)
    if zero_contact_rows:
        reasons.append(f"raw_contact_zero_rows:{zero_contact_rows}")
    if duplicate_contact_rows:
        reasons.append(f"raw_contact_duplicate_frame_pairs:{duplicate_contact_rows}")
    if noncanonical_contact_rows:
        reasons.append(f"raw_contact_noncanonical_pairs:{noncanonical_contact_rows}")

    arm_position = np.asarray(audit["arm_joint_position"], dtype=np.float64)
    arm_velocity = np.asarray(audit["arm_joint_velocity"], dtype=np.float64)
    if frames > 1:
        causal_velocity = np.diff(arm_position, axis=0) * CONTROL_HZ
        velocity_error = float(np.max(np.abs(arm_velocity[1:] - causal_velocity)))
        if velocity_error > 1.0e-4:
            reasons.append(f"arm_velocity_position_inconsistent:{velocity_error:.6f}")

    if frames < TERMINAL_STABILITY_FRAMES:
        reasons.append("terminal_actual_stability_window_missing")
    else:
        terminal = slice(frames - TERMINAL_STABILITY_FRAMES, frames)
        terminal_base_command = action[terminal, :3]
        root_linear = np.asarray(audit["root_linear_velocity_world"], dtype=np.float64)[terminal]
        root_angular = np.asarray(audit["root_angular_velocity_world"], dtype=np.float64)[terminal]
        arm_velocity = np.asarray(audit["arm_joint_velocity"], dtype=np.float64)[terminal]
        hinge_velocity = np.asarray(audit["door_hinge_velocity"], dtype=np.float64)[terminal]
        gripper_feedback = np.asarray(audit["gripper_feedback"], dtype=np.float64)[terminal]
        gripper_velocity = (
            np.abs(np.diff(gripper_feedback, prepend=gripper_feedback[0])) * CONTROL_HZ
        )
        if np.max(np.abs(terminal_base_command)) > 1.0e-7:
            reasons.append("terminal_base_command_not_zero")
        if np.max(np.linalg.norm(root_linear, axis=1)) >= TERMINAL_BASE_LINEAR_SPEED_M_S:
            reasons.append("terminal_base_linear_velocity_not_stable")
        if np.max(np.linalg.norm(root_angular, axis=1)) >= TERMINAL_BASE_ANGULAR_SPEED_RAD_S:
            reasons.append("terminal_base_angular_velocity_not_stable")
        if np.max(np.abs(arm_velocity)) >= TERMINAL_ARM_JOINT_SPEED_RAD_S:
            reasons.append("terminal_arm_velocity_not_stable")
        if np.max(np.abs(hinge_velocity)) >= TERMINAL_DOOR_SPEED_RAD_S:
            reasons.append("terminal_door_velocity_not_stable")
        if np.max(gripper_velocity) >= TERMINAL_GRIPPER_SPEED_RAD_S:
            reasons.append("terminal_gripper_velocity_not_stable")
    return reasons


def _episode_acceptance_metrics(episode, boundary, reasons):
    audit = episode.raw_audit
    frames = len(episode.observation_state)

    def array(name, width=None):
        default = np.zeros((frames, width), dtype=np.float64) if width else np.zeros(frames)
        value = np.asarray(audit.get(name, default), dtype=np.float64)
        return value if value.shape == default.shape else default

    sim_ns = array("sim_time_ns")
    base_ns = array("base_image_capture_time_ns")
    wrist_ns = array("wrist_image_capture_time_ns")
    arm_targets = array("arm_joint_target_dispatched", 6)
    arm_position = array("arm_joint_position", 6)
    arm_velocity = array("arm_joint_velocity", 6)
    base_command = array("base_command_dispatched", 3)
    root_linear = array("root_linear_velocity_world", 3)
    root_angular = array("root_angular_velocity_world", 3)
    stages = np.asarray(audit.get("task_stage", audit.get("autoopen_stage", [""] * frames)), dtype=str)
    if stages.shape != (frames,):
        stages = np.full(frames, "UNKNOWN", dtype=object)
    door_gap = array("door_edge_gap_m")
    contacts = list(episode.raw_contacts)
    sources = episode_control_sources(episode)
    expert = (episode_expert_command_mask(episode, sources) if sources.shape == (frames,)
              else np.ones(frames, dtype=bool))
    base_round_trips = _short_round_trips(
        base_command,
        jump_threshold=BASE_ROUND_TRIP_JUMP,
        return_tolerance=BASE_ROUND_TRIP_RETURN_TOLERANCE,
        require_sign_reversal=True,
    )
    arm_round_trips = _expert_arm_round_trips(arm_targets, expert)
    checked = (_expert_contact_frames(sources) & expert
               if sources.shape == (frames,)
               else np.ones(frames, dtype=bool))
    contact_summary = _contact_acceptance_summary(episode, stages, abnormal_frames=checked)
    handle_contacts = [
        row
        for row in contacts
        if "door_handle" in str(row.get("body_a_path", ""))
        or "door_handle" in str(row.get("body_b_path", ""))
    ]
    nonzero_handle_contacts = [
        row
        for row in handle_contacts
        if float(row.get("max_contact_force", 0.0)) > 1.0e-6
        or float(row.get("max_normal_impulse", 0.0)) > 1.0e-9
    ]
    from .auto_open_standard import physical_phase_for_autoopen_stage
    phases = np.asarray([physical_phase_for_autoopen_stage(stage) for stage in stages])
    stage_durations = {name: int(np.count_nonzero(expert & (phases == name))) / CONTROL_HZ
                       for name in ("approach", "handle_press", "traversal")}
    target_steps = np.abs(np.diff(arm_targets, axis=0)) if frames > 1 else np.zeros((0, 6))
    stage2_entries = (
        np.flatnonzero((stages[1:] == "GRASP_HANDLE") & (stages[:-1] == "APPROACH_HANDLE")) + 1
    )
    stage2_entry = int(stage2_entries[0]) if len(stage2_entries) == 1 else None
    terminal_slice = slice(max(0, frames - CONTROL_HZ), frames)
    handle_boundary = None if boundary is None else boundary.boundaries.get("handle_press")
    traversal_boundary = None if boundary is None else boundary.boundaries.get("traversal")
    gripper = np.asarray(episode.action[:, 14], dtype=np.float64)
    release_start = _gripper_release_start(gripper)
    before_release_stop = frames if release_start is None else release_start
    before_release_start = 0 if handle_boundary is None else handle_boundary.start_frame
    if handle_boundary is None:
        stage2_gap = np.zeros(0, dtype=np.float64)
        stage2_end_gap = None
    else:
        stage2_gap = door_gap[handle_boundary.start_frame : handle_boundary.stop_frame]
        stage2_end_gap = (
            float(door_gap[handle_boundary.stop_frame - 1])
            if handle_boundary.stop_frame > handle_boundary.start_frame
            else None
        )
    reset_runs = ()
    if traversal_boundary is not None:
        reset_runs = tuple(
            (
                start + traversal_boundary.start_frame,
                stop + traversal_boundary.start_frame,
            )
            for start, stop in _true_runs(
                episode.action[traversal_boundary.start_frame : traversal_boundary.stop_frame, 4]
                > 0.5
            )
        )
    velocity_position_error = (
        float(np.max(np.abs(arm_velocity[1:] - np.diff(arm_position, axis=0) * CONTROL_HZ)))
        if frames > 1
        else 0.0
    )
    return {
        "episode_index": int(episode.episode_index),
        "seed": int(episode.seed),
        "accepted": not bool(reasons),
        "frames": int(frames),
        "duration_s": frames / CONTROL_HZ,
        "stage_duration_s": stage_durations,
        "timing": {
            "nominal_hz": CONTROL_HZ,
            "max_sim_tick_jitter_ns": int(
                np.max(np.abs(np.diff(sim_ns) - 20_000_000)) if frames > 1 else 0
            ),
            "max_camera_source_time_skew_ns": int(np.max(np.abs(base_ns - wrist_ns)) if frames else 0),
        },
        "control": {
            "max_arm_target_step_rad": (
                np.max(target_steps, axis=0).tolist() if len(target_steps) else [0.0] * 6
            ),
            "max_q5_target_step_rad": float(
                np.max(target_steps[:, 4]) if len(target_steps) else 0.0
            ),
            "stage2_entry_q5_target_step_rad": (
                float(abs(arm_targets[stage2_entry, 4] - arm_targets[stage2_entry - 1, 4]))
                if stage2_entry is not None
                else None
            ),
            "stage2_entry_q5_actual_speed_rad_s": (
                float(abs(arm_velocity[stage2_entry, 4])) if stage2_entry is not None else None
            ),
            "max_arm_actual_speed_rad_s": float(np.max(np.abs(arm_velocity))) if frames else 0.0,
            "max_base_command_abs": np.max(np.abs(base_command), axis=0).tolist()
            if frames
            else [0.0] * 3,
            "base_short_round_trip_count": len(base_round_trips),
            "base_short_round_trips": base_round_trips,
            "arm_short_round_trip_count": len(arm_round_trips),
            "arm_short_round_trips": arm_round_trips,
            "stage3_reset_run_count": len(reset_runs),
            "stage3_reset_runs": [list(run) for run in reset_runs],
            "max_arm_velocity_position_error_rad_s": velocity_position_error,
        },
        "physical_result": {
            "max_handle_angle_deg": float(np.rad2deg(np.max(np.abs(array("handle_position")))))
            if frames
            else 0.0,
            "max_door_gap_before_release_m": (
                float(np.max(door_gap[before_release_start:before_release_stop]))
                if before_release_stop > before_release_start
                else 0.0
            ),
            "max_door_gap_stage2_m": (float(np.max(stage2_gap)) if len(stage2_gap) else 0.0),
            "door_gap_at_stage2_end_m": stage2_end_gap,
            "max_door_gap_episode_m": float(np.max(door_gap)) if frames else 0.0,
            "final_door_angle_deg": float(np.rad2deg(array("door_hinge_position")[-1]))
            if frames
            else 0.0,
            "robot_clear_frame": episode.event_frames.get("robot_clear"),
        },
        "contacts": {
            "unique_frame_pair_rows": len(contacts),
            "handle_unique_frame_pair_rows": len(handle_contacts),
            "nonzero_handle_unique_frame_pair_rows": len(nonzero_handle_contacts),
            "max_force_n": max(
                (float(row.get("max_contact_force", 0.0)) for row in contacts), default=0.0
            ),
            "max_normal_impulse_ns": max(
                (float(row.get("max_normal_impulse", 0.0)) for row in contacts), default=0.0
            ),
            "max_penetration_m": max(
                (float(row.get("max_penetration_depth", 0.0)) for row in contacts), default=0.0
            ),
            "allowed_class_maxima": contact_summary["class_maxima"],
            "penetration_limits_m": contact_summary["penetration_limits_m"],
            "abnormal_contact_count": len(contact_summary["abnormal"]),
            "abnormal_contacts": contact_summary["abnormal"],
            "ignored_abnormal_contacts": contact_summary["ignored_abnormal"],
            "push_to_through_release_contacts": contact_summary["push_to_through_release_contacts"],
            "handle_stow_grace_contacts": contact_summary["handle_stow_grace_contacts"],
            "penetration_violation_count": len(contact_summary["penetration_violations"]),
            "penetration_violations": contact_summary["penetration_violations"],
        },
        "terminal_actual": {
            "window_frames": min(frames, CONTROL_HZ),
            "max_base_command_abs": np.max(np.abs(base_command[terminal_slice]), axis=0).tolist()
            if frames
            else [0.0] * 3,
            "max_base_linear_speed_m_s": float(
                np.max(np.linalg.norm(root_linear[terminal_slice], axis=1))
            )
            if frames
            else 0.0,
            "max_base_angular_speed_rad_s": float(
                np.max(np.linalg.norm(root_angular[terminal_slice], axis=1))
            )
            if frames
            else 0.0,
            "max_arm_speed_rad_s": float(np.max(np.abs(arm_velocity[terminal_slice])))
            if frames
            else 0.0,
        },
        "control_source_frames": {name: int(np.count_nonzero(sources == name))
                                  for name in ("model", "expert")},
        "expert_handoff_hold_frames": (np.flatnonzero((sources == "expert") & ~expert).tolist()
                                        if sources.shape == (frames,) else []),
        "events": dict(episode.event_frames),
        "reasons": list(reasons),
        "exceptions": [],
    }


def evaluate_door_episode(episode, *, ee_recording_mode):
    """Door acceptance policy; no filesystem access or recording format."""
    state = np.asarray(episode.observation_state, dtype=np.float32)
    action = np.asarray(episode.action, dtype=np.float32)
    frames = len(state)
    reasons = []
    boundary = None
    if not episode.outcome.get("terminal_success"):
        reasons.append("task_incomplete")
    sources = episode_control_sources(episode)
    sources_valid = (sources.shape == (frames,) and np.all(np.isin(sources, ("model", "expert"))))
    if not sources_valid:
        reasons.append("control_sources_missing_or_misaligned")
        sources = np.full(frames, "unknown", dtype=object)
    audit_reasons = _audit_layout_reasons(episode)
    reasons.extend(audit_reasons)
    if state.shape == (frames, 58) and action.shape == (frames, 25) and not audit_reasons:
        root_linear = np.asarray(
            episode.raw_audit.get("root_linear_velocity_world", np.zeros((frames, 3)))
        )
        root_angular = np.asarray(
            episode.raw_audit.get("root_angular_velocity_world", np.zeros((frames, 3)))
        )
        arm_velocity = np.asarray(
            episode.raw_audit.get("arm_joint_velocity", np.zeros((frames, 6)))
        )
        hinge_velocity = np.asarray(
            episode.raw_audit.get("door_hinge_velocity", np.zeros(frames))
        )
        actual_stable = (
            (np.linalg.norm(root_linear, axis=1) < TERMINAL_BASE_LINEAR_SPEED_M_S)
            & (np.linalg.norm(root_angular, axis=1) < TERMINAL_BASE_ANGULAR_SPEED_RAD_S)
            & (np.max(np.abs(arm_velocity), axis=1) < TERMINAL_ARM_JOINT_SPEED_RAD_S)
            & (np.abs(hinge_velocity) < TERMINAL_DOOR_SPEED_RAD_S)
        )
        stages = np.asarray(episode.raw_audit.get("task_stage",
                            episode.raw_audit.get("autoopen_stage", ())), dtype=object)
        if stages.shape != (frames,):
            reasons.append("missing_or_misaligned_task_stages")
            stages = np.full(frames, "UNKNOWN", dtype=object)
        boundary = derive_stage_boundaries(
            autoopen_stages=stages,
            base_commands=action[:, :3],
            arm_teleop_inactive=action[:, 3].astype(bool),
            arm_reset=action[:, 4].astype(bool),
            gripper_targets=action[:, 14],
            terminal_robot_clear=np.asarray(
                episode.raw_audit.get("robot_clear_of_door", np.zeros(frames)), dtype=bool
            ),
            terminal_actual_stable=actual_stable,
            control_sources=sources,
            expert_command_mask=episode_expert_command_mask(episode, sources),
        )
        reasons.extend(boundary.quarantine_reasons)
        reasons.extend(_physical_acceptance_reasons(episode, boundary, control_sources=sources))
    if episode.provenance.get("self_collisions_enabled") is True:
        reasons.append("self_collision_dynamics_changed")
    reasons = list(dict.fromkeys(reasons))
    metrics = _episode_acceptance_metrics(episode, boundary, reasons)
    for key in ("accepted", "reasons", "seed", "episode_index", "frames", "exceptions", "stage_duration_s"):
        metrics.pop(key, None)
    return reasons, boundary, metrics

