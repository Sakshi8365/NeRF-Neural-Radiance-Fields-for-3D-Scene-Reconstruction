import math
import torch


def pose_spherical(theta, phi, radius):
    c2w = torch.eye(4)
    theta = math.radians(theta)
    phi = math.radians(phi)
    # camera at spherical coords
    trans = torch.tensor([[1, 0, 0, 0],
                          [0, 1, 0, 0],
                          [0, 0, 1, radius],
                          [0, 0, 0, 1]], dtype=torch.float32)
    rot_phi = torch.tensor([[1, 0, 0, 0],
                            [0, math.cos(phi), -math.sin(phi), 0],
                            [0, math.sin(phi),  math.cos(phi), 0],
                            [0, 0, 0, 1]], dtype=torch.float32)
    rot_theta = torch.tensor([[ math.cos(theta), 0, -math.sin(theta), 0],
                              [0, 1, 0, 0],
                              [ math.sin(theta), 0,  math.cos(theta), 0],
                              [0, 0, 0, 1]], dtype=torch.float32)
    c2w = rot_theta @ rot_phi @ trans @ c2w
    return c2w


def rays_from_cam(h, w, focal, c2w: torch.Tensor, device):
    i, j = torch.meshgrid(
        torch.arange(w, dtype=torch.float32, device=device),
        torch.arange(h, dtype=torch.float32, device=device),
        indexing='xy')
    dirs = torch.stack([(i - w*0.5)/focal, -(j - h*0.5)/focal, -torch.ones_like(i)], dim=-1)  # (H,W,3)
    # rotate
    R = c2w[:3, :3].to(device)
    t = c2w[:3, 3].to(device)
    rays_d = (dirs @ R.T)
    rays_d = rays_d / (torch.norm(rays_d, dim=-1, keepdim=True) + 1e-9)
    rays_o = t.expand_as(rays_d)
    return rays_o, rays_d


def gt_sphere_rgba(points: torch.Tensor):
    """A simple sphere-density with xyz-based color for quick overfit.
    points: (...,3)
    returns rgb (...,3) in [0,1], sigma (...,1)
    """
    r = torch.norm(points, dim=-1, keepdim=True)
    sigma = torch.exp(-((r - 0.6) ** 2) * 20.0)  # shell
    rgb = (points * 0.5 + 0.5).clamp(0, 1)
    return rgb, sigma
