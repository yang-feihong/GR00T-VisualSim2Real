"""Material subset rejection preserves sparse owner and point identities."""
from types import SimpleNamespace as NS
import torch
from gr00t.rl.auto_open.seed_material_selection import material_probe_rejections


def test_material_probes_preserve_duplicate_rows_and_masked_points():
    rows=torch.tensor([5,2,5]);n,count,modes,width=3,2,2,5
    pose=torch.zeros(7,7,dtype=torch.float64);pose[:,3]=1
    pose[:,0]=torch.arange(7,dtype=torch.float64)
    points=torch.zeros(7,40,3,dtype=torch.float64)
    points[:,:,0]=torch.linspace(0,1,40)
    length=torch.tensor([40,40,23,40,40,37,40])
    mask=torch.arange(40)[None]<length[:,None]
    mask[5,20:]=False
    lever=NS(pose=pose,points=points,length=length,mask=mask)
    p=torch.zeros(n,count,modes,width,3,dtype=torch.float64)
    p[:,:,:,0,0]=torch.tensor([[[4.8,5.4],[5.6,6.1]],[[1.9,2.3],[2.8,3.1]],[[4.8,5.4],[5.6,6.1]]])
    a=torch.zeros(n,count,modes,width,dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(n,-1)
    captured=[]
    def counts(world,active,positions,orientations,*args):
        captured.append((world.clone(),active.clone()))
        hits=((world[...,0]>positions[:,0,0,None])&active).sum(-1)
        return torch.stack((hits,hits*0),-1)
    model=NS(jaw_transit_geometry=NS(counts=counts),moving_pose=lambda a:None,jaw_transit_pivot=None)
    actual=material_probe_rejections(model,lever,rows,p,a,q)
    expected=torch.zeros_like(actual)
    full_world=[];full_mask=[]
    for row,owner in enumerate(rows.tolist()):
        ids=[i*(int(length[owner])-1)//31 for i in range(32)]
        selected=points[owner,ids]+pose[owner,:3]
        selected_mask=mask[owner,ids]
        for candidate in range(count):
            for mode in range(modes):
                full_world.append(selected);full_mask.append(selected_mask)
                expected[row,candidate,mode]=((selected[:,0]>p[row,candidate,mode,0,0])&selected_mask).any()
    assert torch.equal(actual,expected)
    torch.testing.assert_close(captured[0][0],torch.stack(full_world))
    assert torch.equal(captured[0][1],torch.stack(full_mask))
    assert actual.any() and (~actual).any()
