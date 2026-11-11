"""Side corrections align the entire installation, not only the rotating lever."""
import numpy as np
import pytest
from gr00t.rl.tests.test_vlnverse_internal_handle import fixture
from gr00t.rl.vlnverse_doors.side_alignment import infer_side_alignment


@pytest.mark.parametrize('yaw',[0.,.7,2.4])
def test_opposing_installations_center_with_their_backplates_and_keep_normal_spacing(yaw):
    clouds,faces=fixture();panel=clouds[0];unit=(panel-panel.min(0))/np.ptp(panel,axis=0)
    for side in (-1,1):
        a,b=sorted([side*.02,side*.03]);clouds.append(np.array([a,.875,.85])+unit*np.array([b-a,.05,.3]))
    # Entire positive-side installation starts 7 mm too far along tangent.
    for i in (3,4,6):clouds[i]=clouds[i]+[0,.007,0]
    basis=np.array([[np.cos(yaw),np.sin(yaw),0],[-np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    offset=np.array([2.,-3.,4.5]);world=[p@basis+offset for p in clouds]
    roots={str(s):dict(radial_center_m=(np.array([0,.9+(.007 if s==1 else 0),1.])@basis+offset)@basis.T) for s in (-1,1)}
    for e in roots.values():e['radial_center_m']=e['radial_center_m'][1:].tolist()
    proposal=dict(internal_root_evidence=roots,handle_face_partitions={str(i):[dict(side=s)] for i,s in ((1,-1),(2,-1),(3,1),(4,1))})
    result=infer_side_alignment(world,basis,proposal);assert result['status']=='side_installations_aligned'
    assert result['before_axis_offset_m']==pytest.approx(.007)
    assert set(result['translations_by_mesh_index'])=={'1','2','3','4','5','6'}
    for side in (-1,1):
        delta=np.array(result['sides'][str(side)]['translation_world_m']);local=delta@basis.T
        np.testing.assert_allclose(local,[0,-side*.0035,0],atol=1e-10)
    np.testing.assert_allclose(result['sides']['-1']['root_after_t_z_m'],result['sides']['1']['root_after_t_z_m'])


def test_legacy_separate_shaft_pairs_receive_the_same_complete_side_correction():
    clouds,_=fixture();panel=clouds[0];unit=(panel-panel.min(0))/np.ptp(panel,axis=0)
    for side in (-1,1):
        a,b=sorted([side*.02,side*.03]);clouds.append(np.array([a,.875,.85])+unit*np.array([b-a,.05,.3]))
    for i in (3,4,6):clouds[i]=clouds[i]+[0,.003,0]
    proposal=dict(shaft_pair=[2,4],handle_mesh_indices=[1,2,3,4])
    fit=infer_side_alignment(clouds,np.eye(3),proposal)
    assert fit['status']=='side_installations_aligned'
    assert fit['before_axis_offset_m']==pytest.approx(.003)
    assert fit['sides']['-1']['mesh_indices']==[1,2,5]
    assert fit['sides']['1']['mesh_indices']==[3,4,6]
