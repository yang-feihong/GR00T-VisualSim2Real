"""Shared online/offline normal translation of closed-hand candidate poses."""
from dataclasses import dataclass
import torch

from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate, quat_conjugate, _yaw_rotate

GAP_PANEL_CLEARANCE_M = .003


def panel_margin_corners(corners):
    """Apply the roadmap's 3mm local OBB padding exactly once."""
    vectors = torch.stack((corners[...,4,:]-corners[...,0,:],
                           corners[...,2,:]-corners[...,0,:],
                           corners[...,1,:]-corners[...,0,:]), -2)
    axes = vectors/vectors.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    signs = corners.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    return corners + GAP_PANEL_CLEARANCE_M*torch.einsum('ka,...ai->...ki',signs,axes)


@dataclass
class GapPanelSeparation:
    """Move toward the gap-facing (-normal) side of the rotating panel.

    All original closed hand/wrist convex parts overlapping the finite panel tangential span
    must lie outside that panel face after 3mm mesh clearance. This is a
    conservative support-plane construction: no particular fingertip vertex
    is assumed to be the contact point. Orientation, height, and tangential
    insertion coordinates are unchanged. Already separated poses stay put.
    """
    centers: torch.Tensor
    axes: torch.Tensor
    halves: torch.Tensor
    hinge: torch.Tensor
    normal_zero: torch.Tensor
    panel_half_thickness: torch.Tensor
    panel_width: torch.Tensor | None = None
    tangent_zero: torch.Tensor | None = None
    panel_center_zero: torch.Tensor | None = None
    vertices: tuple[torch.Tensor, ...] | None = None

    def __call__(self, positions, orientations, delta):
        shape=(len(positions),)+(1,)*(positions.ndim-2)
        hinge=self.hinge.reshape(*shape,3)
        normal=_yaw_rotate(delta, self.normal_zero.reshape(*shape,3))
        normal=normal/normal.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        local_normal=quat_rotate(quat_conjugate(orientations),normal)
        if self.vertices is None:
            raise ValueError('Panel separation requires original hand convex vertices')
        part_support=torch.stack([torch.einsum('n...i,nvi->n...v',local_normal,part).amax(-1)
                                  for part in self.vertices],-1)+GAP_PANEL_CLEARANCE_M
        if self.panel_width is not None:
            tangent_zero=(torch.stack((-self.normal_zero[:,1],self.normal_zero[:,0],
                torch.zeros_like(self.normal_zero[:,0])),-1)
                if self.tangent_zero is None else self.tangent_zero)
            tangent=_yaw_rotate(delta,tangent_zero.reshape(*shape,3))
            tangent=tangent/tangent.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            local_tangent=quat_rotate(quat_conjugate(orientations),tangent)
            projections=[torch.einsum('n...i,nvi->n...v',local_tangent,part) for part in self.vertices]
            lower=torch.stack([v.amin(-1) for v in projections],-1)-GAP_PANEL_CLEARANCE_M
            upper=torch.stack([v.amax(-1) for v in projections],-1)+GAP_PANEL_CLEARANCE_M
            offset=((positions-hinge)*tangent).sum(-1)[...,None]
            relevant=(upper+offset>=0)&(lower+offset<=self.panel_width.reshape(shape)[...,None])
            # Parts completely beyond the hinge/free edge cannot intersect the
            # finite panel and must not force an unnecessary normal retreat.
            part_support=part_support.masked_fill(~relevant,-torch.inf)
        support=part_support.amax(-1)
        # Rotation is about the hinge, but the supporting plane passes through
        # the panel center. DoorMan's hinge is 20mm off that mid-plane.
        plane_offset = 0.
        if self.panel_center_zero is not None:
            normal_zero = self.normal_zero/self.normal_zero.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            plane_offset = ((self.panel_center_zero-self.hinge)*normal_zero).sum(-1).reshape(shape)
        signed=((positions-hinge)*normal).sum(-1)+support-plane_offset
        half=self.panel_half_thickness.reshape(shape)
        # Numerical guard covers publication to float32, including translated
        # world origins. This is roundoff protection, not a collision margin.
        guard=4*torch.finfo(torch.float32).eps*(positions.abs().amax(-1)
            +hinge.abs().amax(-1)+support.nan_to_num(neginf=0.).abs())+1e-7
        travel=(signed+half+guard).clamp_min(0)
        return positions-travel[...,None]*normal
