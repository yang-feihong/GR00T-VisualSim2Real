import torch
from gr00t.rl.pick.grasp_sampling import base_z_references, nearest_aligned_positions, grid_orientations
from gr00t.rl.pick.pregrasp_search import axial_object_gap
from gr00t.rl.pick.reference_placement import _open_fingertips
from gr00t.rl.pick.straight_insertion import plane_side_placement
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def setup_case():
    ref=torch.zeros(1,dtype=torch.float64)
    center=ref.new_tensor([[1.,0.,.6]])
    points=torch.cartesian_prod(ref.new_tensor([-.02,.02]),ref.new_tensor([-.02,.02]),ref.new_tensor([-.02,.02]))[None]
    world=points+center[:,None]
    mask=torch.ones(1,8,dtype=torch.bool)
    roots=ref.new_zeros(1,13);roots[:,3]=1
    obj=roots.clone();obj[:,:3]=center
    bases=ref.new_tensor([[[1.,0,0,0]]]).expand(1,4,4).clone()
    frames=torch.eye(3,dtype=ref.dtype)[None,None].expand(1,4,3,3).clone()
    origins=(center-ref.new_tensor([[.02,0,0]]))[:,None].expand(1,4,3).clone()
    valid=torch.tensor([[True,False,False,False]])
    return dict(root_states=roots,object_state=obj),world,mask,origins,frames,bases,center,valid


def boxes(z_intervals):
    from gr00t.rl.scene.scene_geometry import static_scene_geometry
    from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
    vertices=torch.tensor([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],dtype=torch.float64)
    faces=torch.tensor([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    p=[];f=[]
    for i,(lo,hi) in enumerate(z_intervals):
        p.append(vertices*vertices.new_tensor([1.,2.,hi-lo])+vertices.new_tensor([.5,-1.,lo]));f.append(faces+i*8)
    g=static_scene_geometry(torch.cat(p),torch.cat(f),device='cpu')
    return BatchedSceneGeometry([g],torch.zeros(1,dtype=torch.long),torch.zeros(1,3,dtype=torch.float64))


def test_no_obstacle_preserves_existing_coordinate_construction():
    state,w,m,o,f,b,c,valid=setup_case()
    z,bad,evaluated=base_z_references(state,w,m,o,f,b,c,valid)
    assert not z.any() and not bad.any() and not evaluated.any()
    grid=c.new_tensor([[0.,0.,0.,0.],[.0125,0.,0.,.1]])
    q=grid_orientations(b[:,0],f[:,0],grid)
    a=nearest_aligned_positions(o[:,0],f[:,0],c,q,w,m,c.new_full((1,2),-torch.inf),grid)
    reference=c[:,None].expand(1,2,3).clone()
    v=nearest_aligned_positions(o[:,0],f[:,0],reference,q,w,m,c.new_full((1,2),-torch.inf),grid)
    torch.testing.assert_close(a[0],v[0],atol=0,rtol=0)
    assert torch.equal(a[2],v[2])


def test_real_wall_uses_original_nominal_protocol_without_changing_sample_y():
    state,w,m,o,f,b,c,valid=setup_case();old_o=o.clone();old_f=f.clone()
    geometry=boxes([(.65,.75)])
    z,bad,evaluated=base_z_references(state,w,m,o,f,b,c,valid,geometry)
    assert evaluated.tolist()==[[True,False,False,False]] and not bad.any()
    assert z[0,0]<-.005
    probe,axis,_,_=nearest_aligned_positions(o,f,c,b,w,m,c.new_full((1,4),-torch.inf),c.new_zeros(4,4))
    adjusted,detail=plane_side_placement(state,world_points=w,points=None,mask=m,q=b[:,0],start=probe[:,0],axis=axis[:,0],obstacle_geometry=geometry)
    torch.testing.assert_close(z[:,0],((adjusted-probe[:,0])*f[:,0,:,2]).sum(-1),atol=1e-12,rtol=0)
    torch.testing.assert_close(o,old_o,atol=0,rtol=0);torch.testing.assert_close(f,old_f,atol=0,rtol=0)
    grid=c.new_tensor([[-.0125,0,0,-.1],[0.,0,0,0],[.0125,0,0,.1]])
    q=grid_orientations(b[:,0],f[:,0],grid)
    reference=(c+f[:,0,:,2]*z[:,0,None])[:,None].expand(1,3,3)
    p,d,live,info=nearest_aligned_positions(o[:,0],f[:,0],reference,q,w,m,c.new_full((1,3),.3),grid)
    assert live.all() and (p[...,2]>=.3).all()
    C=p+_quat_rotate(q,_open_fingertips().to(c).mean(0))
    local=torch.einsum('nci,nij->ncj',C-o[:,0,None],f[:,0])
    torch.testing.assert_close(local[...,1],grid[None,:,0],atol=1e-10,rtol=0)
    assert info['pregrasp_closing_alignment_error_m'].abs().max()<1e-10
    torch.testing.assert_close(axial_object_gap(p,q,d,w,m),c.new_full((1,3),.05),atol=1e-10,rtol=0)


def test_conflicting_nominal_wall_interval_does_not_fabricate_a_repair():
    state,w,m,o,f,b,c,valid=setup_case();geometry=boxes([(.625,.75),(.45,.575)])
    z,bad,evaluated=base_z_references(state,w,m,o,f,b,c,valid,geometry)
    assert evaluated[0,0] and bad[0,0] and z[0,0]==0
