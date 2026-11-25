import itertools
import numpy as np
from gr00t.rl.auto_open.gripper_paired_fields import build_paired_field,convex_part_triangles


def box(low,high):
    return np.array(list(itertools.product(*zip(low,high))))


def test_model_only_field_preserves_outer_margin_and_opens_inner_contact_side():
    # A drive, connected lower jaw, and shorter tips at the lateral edges.
    xy=np.array([[.002,-.008],[.014,-.008],[.020,0.],[.014,.008],[.002,.008]])
    jaw=np.concatenate((np.column_stack((xy,np.zeros(5))),
                        np.column_stack((xy,np.full(5,-.004)))))
    drive=box([-.01,-.01,-.01],[.003,.01,.01])
    data=build_paired_field([drive,jaw],convex_part_triangles([jaw]),moving=False)
    def index(p):
        return tuple(np.rint((np.asarray(p)-data['lower'])/.001).astype(int))
    # Inner contact side is open and continues through certified original
    # solid cubes; the original solid itself is never part of a removable mask.
    assert data['protected'][index([.012,0.,.003])]
    assert data['fully_inside_solid'][index([.012,0.,-.002])]
    # A contact wall is NOT a cavity boundary. The auxiliary cavity distance
    # continues through metal while the independent signed physical query
    # still rejects penetration. Whole-cube-only extension left a false band.
    assert data['cavity_distance'][index([.012,0.,0.])]>.002
    # Nine millimetres below the bottom and outside a shorter lateral tip
    # remain forbidden. A central-tip ray previously opened the first case.
    for point in [[.012,0.,-.013],[.013,.007,-.013],[.022,0.,-.002]]:
        idx=index(point)
        assert data['guard'][idx]
        assert data['guard_distance'][idx]<0
        assert data['cavity_distance'][idx]<0
    assert data['minimum_guard_domain_padding_m']>=.02
