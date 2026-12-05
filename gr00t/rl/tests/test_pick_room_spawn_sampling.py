import pytest
import torch
from gr00t.rl.pick.room_spawn_sampling import RoomSpawnSampler


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_room_annulus_never_draws_neighbor_room_or_consumes_rejected_positions(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    a = torch.tensor([[1., 0.], [2., 0.], [.5, 0.], [4., 0.]], device=device)
    b = torch.tensor([[-1., 0.], [-2., 0.]], device=device)
    sampler = RoomSpawnSampler([a, b], torch.tensor([0, 1], device=device))
    target = torch.zeros(2, 1000, 2, device=device)
    region = torch.arange(2, device=device)[:, None].expand(2, 1000)
    draws = torch.linspace(0, .99999, 1000, device=device).expand(2, 1000)
    start, valid = sampler.sample(target, region, draws, 1., 3.2)
    assert valid.all()
    assert (start[0, :, 0] > 0).all() and (start[1, :, 0] < 0).all()
    assert (start.norm(dim=-1) >= 1.).all() and (start.norm(dim=-1) <= 3.2).all()
    assert torch.equal(start[0].unique(dim=0), a[:2])
    other, mask = sampler.sample(target, region, draws, 1., 3.2, batch_size=73)
    assert torch.equal(other, start) and torch.equal(mask, valid)


def test_empty_room_annulus_never_falls_back_to_neighbor_room():
    sampler = RoomSpawnSampler([torch.tensor([[.5, 0.]]), torch.tensor([[2., 0.]]),
                                torch.empty(0, 2)], torch.tensor([0, 1, 2]))
    _, found = sampler.sample(torch.zeros(3, 1, 2), torch.arange(3)[:, None],
                              torch.zeros(3, 1), 1., 3.2)
    assert found[:, 0].tolist() == [False, True, False]
