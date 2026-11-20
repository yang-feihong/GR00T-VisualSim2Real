"""Minimal recorded bank for selector and failed-route unit tests."""
from gr00t.rl.pick import pregrasp_search


def install_pose_bank(monkeypatch, positions, orientations, allowed):
    def candidates(state, *args, diagnostics, **kwargs):
        diagnostics.update(
            pregrasp_search_bases_wxyz=orientations[:, :1],
            pregrasp_target_center_world_m=positions.new_zeros(len(positions), 3),
            pregrasp_candidate_axial_gap_m=positions.new_full(allowed.shape, .05),
        )
        return positions, orientations, allowed
    monkeypatch.setattr(pregrasp_search, 'pose_candidates', candidates)
