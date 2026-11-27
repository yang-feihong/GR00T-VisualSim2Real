"""CUDA clearance proofs preserve safety, tolerances, and bounded work.

Different valid support points at ties can change GJK convergence history.
The reference's unresolved bit is not a geometric oracle for the CUDA backend.
"""
import math
import pytest
import torch
from gr00t.rl.robot_control.convex_margin import convex_margin_certificate


def reference(delta,aa,ab,ha,hb,margin,iterations):
    def support(ids,direction):
        def box(rotation,half):
            local=(rotation[ids].transpose(-1,-2)@direction[...,None]).squeeze(-1)
            return(rotation[ids]@(half[ids]*local.sign())[...,None]).squeeze(-1)
        envelope=torch.cat((margin[0]*direction[:,:2]/direction[:,:2].norm(dim=-1,keepdim=True).clamp_min(1e-30),
                            margin[2]*direction[:,2:].sign()),-1)
        return delta[ids]+box(aa,ha)+box(ab,hb)+envelope
    return convex_margin_certificate(support,delta,0.,max_iterations=iterations)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('iterations',[0,1,2,8,64])
def test_random_rotated_boxes_preserve_proof_and_budget(iterations):
    from gr00t.rl.robot_control.box_distance_certificate import box_distance_certificate
    g=torch.Generator(device='cuda').manual_seed(2941);n=512
    aa=torch.linalg.qr(torch.randn(n,3,3,device='cuda',dtype=torch.float64,generator=g)).Q
    ab=torch.linalg.qr(torch.randn(n,3,3,device='cuda',dtype=torch.float64,generator=g)).Q
    delta=torch.randn(n,3,device='cuda',dtype=torch.float64,generator=g)*.22
    ha=.02+torch.rand(n,3,device='cuda',dtype=torch.float64,generator=g)*.15
    hb=.02+torch.rand(n,3,device='cuda',dtype=torch.float64,generator=g)*.15
    for radius in(0.,.005,.05,.08):
        margin=delta.new_tensor([radius,radius,.025])
        old=reference(delta,aa,ab,ha,hb,margin,iterations)
        new=box_distance_certificate(delta,aa,ab,ha,hb,margin,max_iterations=iterations)
        assert torch.equal(old[0],new[0])
        # A safe result must be resolved; an exhausted budget cannot admit it.
        assert not (new[0] & ~new[1]).any()
        if iterations==0:
            assert not new[0].any() and not new[1].any()


def boundary_cases():
    cases=[(angle,gap,z)for angle in(0.,15.,30.,45.,60.,90.)
           for gap in(0.,.049,.05-1e-10,.05,.05+1e-10,.05+1e-8,.06)
           for z in(0.,.125-1e-10,.125,.125+1e-10,.126)]
    n=len(cases);aa=torch.eye(3,device='cuda',dtype=torch.float64).repeat(n,1,1);ab=aa.clone()
    half=aa.new_tensor([.1,.1,.05]).expand(n,-1).clone();wall=aa.new_tensor([.02,2.,.05]).expand(n,-1).clone();delta=aa.new_zeros(n,3)
    for i,(angle,gap,z)in enumerate(cases):
        c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle));aa[i]=aa.new_tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        delta[i]=delta.new_tensor([-(abs(c)*.1+abs(s)*.1+.02+gap),0.,z])
    return cases,delta,aa,ab,half,wall,delta.new_tensor([.05,.05,.025])


def boundary_distance(cases,delta):
    # The wide wall spans every box's Y extent. Distance from the origin to
    # the margin-expanded Minkowski set is therefore analytic in X and Z.
    gaps=delta.new_tensor([gap for _,gap,_ in cases])
    heights=delta.new_tensor([z for _,_,z in cases])
    return torch.stack(((gaps-.05).clamp_min(0),
                        (heights.abs()-.125).clamp_min(0)),-1).norm(dim=-1)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_tangent_boxes_preserve_reference_safety_without_matching_convergence_history():
    from gr00t.rl.robot_control.box_distance_certificate import box_distance_certificate
    cases,delta,aa,ab,half,wall,margin=boundary_cases()
    old=reference(delta,aa,ab,half,wall,margin,64)
    new=box_distance_certificate(delta,aa,ab,half,wall,margin)
    assert torch.equal(old[0],new[0])
    assert not (new[0] & ~new[1]).any()
    # In particular, extra resolved-but-unsafe answers are legitimate here:
    # these samples lie inside/on the expanded obstacle or its safety tolerance.
    extra_resolved=new[1] & ~old[1]
    assert not new[0][extra_resolved].any()
    assert (boundary_distance(cases,delta)[extra_resolved]<1e-9).all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_boundary_certificates_against_geometry_not_only_each_other():
    from gr00t.rl.robot_control.box_distance_certificate import box_distance_certificate
    cases,delta,aa,ab,half,wall,margin=boundary_cases()
    safe,resolved=box_distance_certificate(delta,aa,ab,half,wall,margin)
    gaps=delta.new_tensor([gap for _,gap,_ in cases])
    heights=delta.new_tensor([z for _,_,z in cases])
    # The requirement is "at least the margin", so exact equality is valid.
    # Permit either conservative rejection or admission within a 1nm numerical
    # boundary band; do not turn the solver's proof buffer into extra clearance.
    tolerance=1e-9
    inside=torch.maximum(gaps-.05,heights.abs()-.125)<-tolerance
    outside=boundary_distance(cases,delta)>tolerance
    assert inside.any() and outside.any()
    false_clear=torch.where(safe & inside)[0].tolist()
    assert not false_clear, f'Unsafe boundary queries admitted: {[cases[i] for i in false_clear]}'
    # A bounded solver may conservatively reject a clear unresolved query.
    assert safe[resolved & outside].all()
    assert not (safe & ~resolved).any()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_certificate_uses_the_callers_cuda_stream():
    from gr00t.rl.robot_control.box_distance_certificate import box_distance_certificate
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1000000)
        delta=torch.tensor([[1.,0.,0.]],device='cuda',dtype=torch.float64)
        axes=torch.eye(3,device='cuda',dtype=torch.float64)[None]
        half=delta.new_full((1,3),.1);margin=delta.new_tensor([.05,.05,.025])
        safe,resolved=box_distance_certificate(delta,axes,axes,half,half,margin)
    torch.cuda.current_stream().wait_stream(stream)
    assert safe.item() and resolved.item()
