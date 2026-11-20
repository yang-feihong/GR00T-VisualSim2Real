import torch
from gr00t.rl.robot_control.convex_margin import convex_margin_certificate


def test_sphere_box_margin_including_corner_and_overlap():
    centers = torch.tensor([[2.,0,0],[1.9,0,0],[2.01,0,0],[1.6,1.6,0],
                            [1.72,1.72,0],[0,0,0],[1,1,1]],dtype=torch.float64)
    # Sphere radius one, box half one. These include corner nearest points,
    # equality at the requested margin, penetration and zero initial direction.
    def support(ids,d):
        sphere = centers[ids]+d/d.norm(dim=-1,keepdim=True).clamp_min(1e-30)
        return sphere+d.sign()
    true_distance = (centers.abs()-1).clamp_min(0).norm(dim=-1)-1
    safe,resolved = convex_margin_certificate(support,centers,.01)
    assert resolved.all()
    assert torch.equal(safe,true_distance > .01+1e-9)


def test_certificate_never_uses_unconverged_upper_distance_as_clearance():
    center = torch.tensor([[1.72,1.72,0]],dtype=torch.float64)
    def support(ids,d):
        return center[ids]+d/d.norm(dim=-1,keepdim=True).clamp_min(1e-30)+d.sign()
    safe,resolved = convex_margin_certificate(support,center,.01,max_iterations=0)
    assert not safe.any() and not resolved.any()


def test_random_sphere_box_certificates_against_analytic_euclidean_distance():
    generator = torch.Generator().manual_seed(20261120)
    n = 256
    center = (torch.rand(n,3,generator=generator,dtype=torch.float64)-.5)*1.2
    half = .05+torch.rand(n,3,generator=generator,dtype=torch.float64)*.2
    radius = .02+torch.rand(n,1,generator=generator,dtype=torch.float64)*.08
    exact = ((center.abs()-half).clamp_min(0).norm(dim=-1)-radius[:,0]).clamp_min(0)
    def support(ids,d):
        return center[ids]+radius[ids]*d/d.norm(dim=-1,keepdim=True).clamp_min(1e-30)+half[ids]*d.sign()
    safe,resolved = convex_margin_certificate(support,center,.01)
    assert not (safe & (exact < .01)).any()
    assert resolved.all()
    assert torch.equal(safe,exact > .01+1e-9)
