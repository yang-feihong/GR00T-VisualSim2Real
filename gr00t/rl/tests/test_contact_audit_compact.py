from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from gr00t.rl.data_collection.contact_audit import SubstepContactAudit, compact_contact_substep


def test_device_reduction_matches_raw_physx_extrema_and_first_strongest_point():
    counts = torch.tensor([[2,0],[1,2]])
    starts = torch.tensor([[3,0],[0,1]])  # Pair order need not match packed contact order.
    impulses = torch.tensor([2.,-3.,3.,1.,4.,999.,999.])[:,None]
    points = torch.arange(21.).reshape(-1,3)
    normals = points/10
    separations = torch.tensor([-.02,-.01,-.03,.04,-.05,-10.,-10.])
    forces = torch.arange(12.).reshape(2,2,3)
    tensors = (impulses,points,normals,separations,counts,starts,forces)
    old = SubstepContactAudit.__new__(SubstepContactAudit)
    old._maxima = defaultdict(lambda: [0.,0.,0.,None,None])
    old._peak_contact_data_count = 0
    group = (SimpleNamespace(sensor_count=2, filter_count=2, max_contact_data_count=7),
             ('a','b'), (('c','d'), ('c','d')))
    old._accumulate_substep(tensors, group)
    compact = compact_contact_substep(tensors).numpy()
    assert compact[0,1] == old._peak_contact_data_count == 5
    for record in compact[1:]:
        i,j = map(int, record[:2])
        expected = old._maxima[(group[1][i],group[2][i][j])]
        np.testing.assert_allclose(record[2:5], expected[:3], rtol=1e-6)
        np.testing.assert_array_equal(record[5:8], expected[3])
        np.testing.assert_array_equal(record[8:11], expected[4])


def test_empty_contacts_ignore_uninitialized_capacity():
    result = compact_contact_substep((torch.ones(8,1),torch.ones(8,3),torch.ones(8,3),
              torch.ones(8),torch.zeros(2,2,dtype=torch.int), torch.zeros(2,2,dtype=torch.int),
              torch.zeros(2,2,3)))
    assert result.shape == (1,11)
    assert result[0,1] == 0
