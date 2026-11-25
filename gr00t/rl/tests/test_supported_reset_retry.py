import torch

from gr00t.rl.envs.door.reset_sampling import reset_candidate_is_new, sample_door_resets


def test_retry_preserves_other_seeds_and_original_partial_batch_sampling():
    class Geometry:
        def local_boxes(self, joints):
            return None
        def collision_free(self, roots, yaw, owners, boxes, obstacles):
            return torch.ones(len(roots), dtype=torch.bool, device=roots.device)
    seeds = torch.tensor([17, 31])
    joints, widths = torch.zeros(2, 19), torch.ones(2)
    def sample(seeds, joints, widths, rejected=None, valid=None):
        accept = None if rejected is None else lambda roots, yaw, owners: reset_candidate_is_new(
            roots, yaw, owners, rejected, valid)
        return sample_door_resets(seeds, joints, Geometry(), None, widths, 1., (.46, 0.),
                                 .545, extra_acceptance=accept)
    first = sample(seeds, joints, widths)
    rejected = first[:, None].clone()
    valid = torch.tensor([[True], [False]])
    retried = sample(seeds, joints, widths, rejected, valid)
    assert not torch.equal(retried[0], first[0])
    assert torch.equal(retried[1], first[1])
    partial = sample(seeds[:1], joints[:1], widths[:1], rejected[:1], valid[:1])
    assert torch.equal(partial[0], retried[0])
    # A genuinely different nearby position remains eligible: no spawn buffer.
    nearby = first[:1].clone()
    nearby[:, 0] += .001
    assert reset_candidate_is_new(nearby[:, :3], nearby[:, 3], torch.tensor([0]),
                                  rejected, valid).item()
