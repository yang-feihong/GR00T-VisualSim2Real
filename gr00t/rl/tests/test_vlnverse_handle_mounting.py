"""Both handle sides receive one normal translation; mismatches remain explicit."""
import numpy as np
import pytest
from gr00t.rl.tests.test_vlnverse_plot_geometry import slab
from gr00t.rl.vlnverse_doors.handle_mounting import infer_mount_correction


def fixture(shift=.022,extra_spacing=0.):
    panel,faces=slab();clouds=[panel]
    for side in (-1,1):
        low,high=sorted([side*(.02+extra_spacing),side*(.03+extra_spacing)])
        p=panel.copy();p[:,0]=np.where(p[:,0]<0,low,high)+shift;p[:,1]=.87+p[:,1]*.06;p[:,2]=.85+p[:,2]*.15;clouds.append(p)
    return clouds,[faces]*3


@pytest.mark.parametrize('yaw',[0.,.7,2.1])
def test_pair_translation_preserves_spacing_and_has_no_tangent_or_height_motion(yaw):
    clouds,faces=fixture();basis=np.array([[np.cos(yaw),np.sin(yaw),0],[-np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    offset=np.array([2.,-3.,4.5]);world=[p@basis+offset for p in clouds]
    result=infer_mount_correction(world,faces,basis,np.array([.022,.9,1])@basis+offset,[1,2])
    assert result['status']=='normal_translation_accepted'
    assert result['hardware_mesh_indices']==[1,2]
    np.testing.assert_allclose(result['translation_world_m'],basis[0]*-.022,atol=1e-10)
    assert result['residual_max_m']<1e-10
    assert result['relative_handle_placement_preserved']
    assert not result['panel_geometry_changed']


def test_spacing_error_cannot_be_hidden_as_a_common_offset():
    clouds,faces=fixture(extra_spacing=.008)
    result=infer_mount_correction(clouds,faces,np.eye(3),[.022,.9,1],[1,2])
    assert result['status']=='normal_translation_best_fit'
    assert result['normal_shift_m']==pytest.approx(-.022)
    assert result['source_gap_max_m']==pytest.approx(.008)
    assert result['residual_p95_m']>.007
    assert result['source_spacing_unchanged']
    shifts=np.array([[s['required_low_shift_m'],s['required_high_shift_m']] for s in result['samples']])
    optimum=result['normal_shift_m']
    for perturbation in (-.001,.001):
        assert np.mean((shifts-optimum)**2)<np.mean((shifts-optimum-perturbation)**2)


def test_aligned_pair_stays_exactly_in_place():
    clouds,faces=fixture(shift=0.)
    result=infer_mount_correction(clouds,faces,np.eye(3),[0,.9,1],[1,2])
    assert result['status']=='already_aligned'
    assert result['normal_shift_m']==0.


def test_one_sided_evidence_does_not_invent_opposed_mount():
    clouds,faces=fixture()
    r=infer_mount_correction(clouds[:2],faces[:2],np.eye(3),[.022,.9,1],[1])
    assert r['status']=='exception'


@pytest.mark.parametrize('yaw',[0.,.7])
def test_saved_correction_preserves_original_checkpoint_and_every_nonhandle_mesh(tmp_path,yaw):
    import json,hashlib
    from pathlib import Path
    from pxr import Usd
    from gr00t.rl.tests.test_vlnverse_native_articulation import native_fixture
    from gr00t.rl.vlnverse_doors.handle_mounting import save_mount_corrected_checkpoint,audit_mount_translation
    record,_=native_fixture(tmp_path,yaw)
    original=tmp_path/'source.json';original.write_text(json.dumps(record))
    geometry=Path(record['geometry_usd']);before=hashlib.sha256(geometry.read_bytes()).hexdigest()
    n=np.array([np.sin(yaw),-np.cos(yaw),0.]);t=np.cross([0,0,1],n)
    moving=[r for r in record['meshes'] if r['role']=='moving_leaf_including_hardware'];index=next(i for i,r in enumerate(moving) if r['source_prim'].endswith('/lever'))
    fit=dict(status='normal_translation_accepted',hardware_mesh_indices=[index],translation_world_m=(n*.006).tolist(),basis_world=np.array([n,t,[0,0,1]]).tolist())
    corrected,path=save_mount_corrected_checkpoint(record,original,fit,tmp_path/'corrected')
    audit=audit_mount_translation(Usd.Stage.Open(corrected['geometry_usd']),corrected)
    assert audit['moved_meshes']==1 and audit['max_nonhandle_displacement_m']<1e-10
    assert audit['local_geometry_hashes_unchanged']
    assert abs(audit['tangent_translation_m'])<1e-10 and abs(audit['height_translation_m'])<1e-10
    assert path.exists() and original.read_text()==json.dumps(record)
    assert hashlib.sha256(geometry.read_bytes()).hexdigest()==before


def test_common_offset_can_be_removed_without_hiding_source_symmetric_inset():
    clouds,faces=fixture(extra_spacing=-.0025)
    r=infer_mount_correction(clouds,faces,np.eye(3),[.022,.9,1],[1,2])
    assert r['status']=='normal_translation_best_fit'
    assert r['normal_shift_m']==pytest.approx(-.022)
    assert not r['fully_seated'] and r['residual_requires_review']
    assert r['source_inset_max_m']==pytest.approx(.0025)
    assert r['relative_handle_placement_preserved']


def test_spacing_mismatch_is_centered_without_changing_source_span():
    clouds,faces=fixture(extra_spacing=-.006)
    r=infer_mount_correction(clouds,faces,np.eye(3),[.022,.9,1],[1,2])
    assert r['status']=='normal_translation_best_fit'
    assert r['normal_shift_m']==pytest.approx(-.022)
    assert r['source_inset_max_m']==pytest.approx(.006)
    assert not r['fully_seated']


def test_one_mesh_front_and_back_are_not_assumed_to_be_two_handle_mounts():
    clouds,faces=fixture(extra_spacing=.008)
    merged=np.concatenate(clouds[1:])
    merged_faces=list(faces[1])+[[i+len(clouds[1]) for i in f] for f in faces[2]]
    result=infer_mount_correction([clouds[0],merged],[faces[0],merged_faces],np.eye(3),[.022,.9,1],[1])
    assert result['status']=='exception'
    assert result['reason']=='opposed_mounting_faces_belong_to_same_mesh'


def test_semantically_separated_sides_in_one_mesh_are_measured_independently():
    from gr00t.rl.vlnverse_doors.handle_mounting import infer_bound_mount_correction
    clouds, faces = fixture()
    merged = np.concatenate(clouds[1:])
    merged_faces = list(faces[1])+[np.asarray(f)+len(clouds[1]) for f in faces[2]]
    proposal = dict(handle_mesh_indices=[1], handle_pivot_world_m=[.022,.9,1.],
                    handle_face_partitions={'1':[
                        dict(body='door_panel',side=-1,face_indices=list(range(len(faces[1])))),
                        dict(body='door_panel',side=1,face_indices=list(range(len(faces[1]),len(merged_faces))))]})
    r=infer_bound_mount_correction([clouds[0],merged],[faces[0],merged_faces],np.eye(3),proposal)
    assert r['status']=='normal_translation_accepted'
    assert r['normal_shift_m']==pytest.approx(-.022)
    assert r['hardware_mesh_indices']==[1]
    assert r['measurement_only_partitioning']


def test_tiled_panel_is_aggregated_without_treating_it_as_hardware():
    from gr00t.rl.vlnverse_doors.handle_mounting import infer_bound_mount_correction
    clouds, faces = fixture()
    lo=clouds[0].min(0);size=np.ptp(clouds[0],axis=0);tiles=[]
    for t in range(3):
        for z in range(3):
            tile=clouds[0].copy()
            tile[:,1]=lo[1]+(tile[:,1]-lo[1])/3+t*size[1]/3
            tile[:,2]=lo[2]+(tile[:,2]-lo[2])/3+z*size[2]/3
            tiles.append(tile)
    proposal=dict(handle_mesh_indices=[9,10],handle_pivot_world_m=[.022,.9,1.])
    r=infer_bound_mount_correction(tiles+clouds[1:],[faces[0]]*9+faces[1:],np.eye(3),proposal)
    assert r['status']=='normal_translation_accepted'
    assert r['aggregated_panel_source_indices']==list(range(9))
    assert r['hardware_mesh_indices']==[9,10]
    assert r['normal_shift_m']==pytest.approx(-.022)


def test_known_opposed_backplates_can_be_centered_despite_less_than_15mm_span():
    from gr00t.rl.vlnverse_doors.handle_mounting import infer_bound_mount_correction
    clouds,faces=fixture(shift=.001,extra_spacing=-.016)
    proposal=dict(handle_mesh_indices=[1,2],handle_pivot_world_m=[.001,.9,1.])
    r=infer_bound_mount_correction(clouds,faces,np.eye(3),proposal)
    assert r['status']=='normal_translation_best_fit'
    assert r['normal_shift_m']==pytest.approx(-.001)
    assert r['source_inset_max_m']==pytest.approx(.016)
    assert r['source_spacing_unchanged']
