"""Collection integration fixture; production exposes only the shared writer."""
from gr00t.rl.data_collection.dataset import DatasetWriter
from gr00t.rl.pick.dataset import build_episode


def export_pick_episode(root, episode, record, summary, checks, **kwargs):
    data = build_episode(episode, record, summary, checks, **kwargs)
    writer = DatasetWriter(root, camera_calibration={}, simulation_provenance={
        "camera_mode": "none", **{key: data.provenance[key] for key in
        ("ee_recording_mode", "action_semantics_version")}})
    writer.write_episode(data)
    return writer.finalize()


def export_rejection(root, *, seed, task_type, reason, details, ee_recording_mode="physical"):
    from gr00t.rl.data_collection.episode import EpisodeData
    writer = DatasetWriter(root, simulation_provenance={"physics_started": False, "camera_mode": "none",
                                                        "ee_recording_mode": ee_recording_mode})
    writer.write_episode(EpisodeData(episode_index=0, seed=seed, task={"kind": task_type},
        acceptance_reasons=(reason,), diagnostics={"initialization": details},
        provenance={"images_enabled": False, "ee_recording_mode": ee_recording_mode}))
    return writer.finalize()
