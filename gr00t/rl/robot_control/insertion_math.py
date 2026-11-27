"""Shared insertion pose math, independent of task planning."""
import torch
import torch.nn.functional as F


def quat_rotate(q, v):
    xyz, v = torch.broadcast_tensors(q[..., 1:], v)
    uv = torch.cross(xyz, v, dim=-1)
    return v + 2.0 * (q[..., :1] * uv + torch.cross(xyz, uv, dim=-1))



def _yaw_rotate(angle, v):
    c, s = angle.cos(), angle.sin()
    x, y, z = v.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y, z.expand_as(c)), -1)



def _matrix_quat(m):
    a, b, c = m[..., 0, :].unbind(-1)
    d, e, f = m[..., 1, :].unbind(-1)
    g, h, i = m[..., 2, :].unbind(-1)
    terms = torch.stack((1 + a + e + i, 1 + a - e - i, 1 - a + e - i, 1 - a - e + i), -1)
    magnitude = terms.clamp_min(0.0).sqrt()
    rows = torch.stack(
        (
            torch.stack((terms[..., 0], h - f, c - g, d - b), -1),
            torch.stack((h - f, terms[..., 1], b + d, c + g), -1),
            torch.stack((c - g, b + d, terms[..., 2], f + h), -1),
            torch.stack((d - b, c + g, f + h, terms[..., 3]), -1),
        ),
        -2,
    )
    rows = rows / (2.0 * magnitude.clamp_min(1e-8)[..., :, None])
    index = magnitude.argmax(-1)
    q = rows.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    return F.normalize(q, dim=-1)



def quat_conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)



def _nlerp(a, b, t):
    b = torch.where((a * b).sum(-1, keepdim=True) < 0.0, -b, b)
    return F.normalize(a + t[..., None] * (b - a), dim=-1)
