import torch


def volume_render(rgb: torch.Tensor, sigma: torch.Tensor, z: torch.Tensor, dirs: torch.Tensor):
    """Classic NeRF alpha compositing.
    rgb: (..., S, 3)
    sigma: (..., S, 1)
    z: (..., S)
    dirs: (..., 3) (used if you want depth weighting; here unused)
    returns: composite rgb (..., 3), weights (..., S)
    """
    del dirs
    # distances between adjacent samples
    dists = z[..., 1:] - z[..., :-1]
    # pad last distance as large
    dists = torch.cat([dists, 1e10 * torch.ones_like(dists[..., :1])], dim=-1)
    # convert sigma to alpha via alpha = 1 - exp(-sigma * dt)
    alpha = 1.0 - torch.exp(-torch.relu(sigma.squeeze(-1)) * dists)
    # transmittance T = cumprod(1 - alpha)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1. - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
    weights = alpha * T
    comp_rgb = (weights[..., None] * rgb).sum(dim=-2)
    return comp_rgb, weights
