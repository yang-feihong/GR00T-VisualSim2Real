"""Separate physical sample time from synchronous renderer readback clocks."""

TIMING_SEMANTICS = {
    "version": 1,
    "observation": "state at interval start t[k]",
    "action": "command applied during [t[k], t[k+1])",
    "post_state": "state at interval end t[k+1]",
    "contacts": "substep maxima over [interval_start_sim_time_ns, interval_end_sim_time_ns)",
    "contact_sim_time_ns": "interval start when explicit bounds exist; legacy records retain source convention",
    "camera_timing": "camera_timing/chunk-*/episode_*.jsonl",
    "camera_source_sim_time_ns": "physical state restored or observed before rendering",
    "camera_readback": "measured synchronous render/readback interval; not sensor exposure time",
    "legacy_image_capture_time_ns": "source simulation time only, not actual readback wall time",
    "ik_input_ee_jacobian_arm": "pre-step IK input, not post-step feedback",
}


def camera_frame_timing(manager, env_id, frame_index, source_sim_time_ns, streams):
    spans = getattr(manager, "last_capture_timing", {}).get(int(env_id), {})
    missing = set(streams) - set(spans)
    if missing:
        raise RuntimeError(f"Missing measured camera readback timing: {sorted(missing)}")
    return [
        {"frame_index": int(frame_index), "camera": stream["key"],
         "source_sim_time_ns": int(source_sim_time_ns), **spans[name]}
        for name, stream in streams.items() if name in spans
    ]
