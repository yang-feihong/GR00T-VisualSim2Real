"""Internal geometry supplies a root axis without a separate shaft Mesh."""
import numpy as np
import pytest
from gr00t.rl.tests.test_vlnverse_plot_geometry import slab
from gr00t.rl.vlnverse_doors.internal_handle import infer_internal_handle_binding


def fixture():
    panel,faces=slab();clouds=[panel];polygons=[faces]
    def add(lo,hi):
        p=panel.copy();unit=(p-p.min(0))/np.ptp(p,axis=0);clouds.append(np.array(lo)+unit*(np.array(hi)-lo));polygons.append(faces)
    for side in (-1,1):
        # A lever and separate shaft. Only the lever is in the original review
        # evidence, so the internal parser must inspect nearby axis geometry.
        a,b=sorted([side*.06,side*.08]);add([a,.7,.99],[b,.92,1.01])
        a,b=sorted([side*.025,side*.075]);add([a,.89,.99],[b,.91,1.01])
    return clouds,polygons


@pytest.mark.parametrize('yaw',[0.,.7,2.4])
def test_thin_levers_use_nearby_roots_and_choose_downward_rotation(yaw):
    clouds,faces=fixture();basis=np.array([[np.cos(yaw),np.sin(yaw),0],[-np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    offset=np.array([2.,-3.,4.5]);world=[p@basis+offset for p in clouds]
    result=infer_internal_handle_binding(world,faces,basis,offset,[1,3])
    assert result['status']=='geometry_binding_proposal'
    np.testing.assert_allclose(result['handle_pivot_world_m'],np.array([0,.9,1.])@basis+offset,atol=1e-10)
    axis=np.array(result['handle_axis_world']);r=np.array([0,-.1,0.])@basis
    assert np.cross(axis,r)[2]<0
    assert set(result['handle_mesh_indices'])=={1,2,3,4}
    for i,partitions in result['handle_face_partitions'].items():
        assert sorted(j for p in partitions for j in p['face_indices'])==list(range(len(faces[int(i)])))


def test_genuine_single_sided_handle_is_recorded_without_inventing_a_second_side():
    clouds,faces=fixture()
    r=infer_internal_handle_binding(clouds[:3],faces[:3],np.eye(3),[0,0,0],[1])
    assert r['status']=='geometry_binding_proposal'
    assert r['available_handle_sides']==[-1]
    assert not r['has_bilateral_handles']


def test_same_mesh_backplate_is_separated_and_never_rotates_with_the_lever():
    clouds,faces=fixture();panel=clouds[0];unit=(panel-panel.min(0))/np.ptp(panel,axis=0);merged=[panel];merged_faces=[faces[0]]
    for side,li,si in ((-1,1,2),(1,3,4)):
        a,b=sorted([side*.02,side*.03]);plate=np.array([a,.875,.85])+unit*np.array([b-a,.05,.3]);pieces=[clouds[li],clouds[si],plate];p=np.concatenate(pieces);fs=[]
        for k in range(3):fs.extend([[v+8*k for v in f] for f in faces[0]])
        # A bridge face forces actual topological connectivity, rather than
        # relying on separate components already stored in one Mesh.
        p=np.vstack([p,[side*.03,.9,1.]])
        fs.append([16,18,24]);fs.append([0,8,24]);merged.append(p);merged_faces.append(fs)
    r=infer_internal_handle_binding(merged,merged_faces,np.eye(3),[0,0,0],[1,2])
    assert r['status']=='geometry_binding_proposal'
    for i in (1,2):
        partitions=r['handle_face_partitions'][str(i)];fixed={j for p in partitions if p['body']=='door_panel' for j in p['face_indices']};active={j for p in partitions if p['body']=='door_handle' for j in p['face_indices']}
        assert set(range(12,18)).issubset(fixed)
        assert set(range(6)).issubset(active)
        assert sorted(fixed|active)==list(range(20)) and not fixed&active
