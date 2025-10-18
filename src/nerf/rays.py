import torch


def sample_stratified(near: torch.Tensor, far: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Uniform stratified samples between near and far for each ray.
    near, far: (...,) tensors; returns (..., n_samples)
    """
    device = near.device
    t_vals = torch.linspace(0., 1., steps=n_samples, device=device)
    z = near[..., None] * (1. - t_vals) + far[..., None] * t_vals
    # add stratified jitter
    mids = 0.5 * (z[..., 1:] + z[..., :-1])
    upper = torch.cat([mids, z[..., -1:]], -1)
    lower = torch.cat([z[..., :1], mids], -1)
    t_rand = torch.rand_like(z)
    return lower + (upper - lower) * t_rand


def get_ray_points(origins: torch.Tensor, dirs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Compute 3D points along rays.
    origins: (..., 3)
    dirs: (..., 3)
    z: (..., n_samples)
    returns: (..., n_samples, 3)
    """
    return origins[..., None, :] + dirs[..., None, :] * z[..., None]


def sample_pdf(bins: torch.Tensor, weights: torch.Tensor, n_samples: int, det: bool = False) -> torch.Tensor:
    """Importance sample along rays using piecewise-constant PDF.
    bins: (..., M) midpoints
    weights: (..., M) non-negative weights
    returns: (..., n_samples)
    """
    weights = weights + 1e-5
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    # take uniform samples
    if det:
        u = torch.linspace(0.0, 1.0, steps=n_samples, device=bins.device)
        u = u.expand(*cdf.shape[:-1], n_samples)
    else:
        u = torch.rand(*cdf.shape[:-1], n_samples, device=bins.device)

    # invert CDF
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp_min(inds - 1, 0)
    above = torch.clamp_max(inds, cdf.shape[-1] - 1)
    inds_g = torch.stack([below, above], dim=-1)

    cdf_g = torch.gather(cdf.unsqueeze(-2).expand(*cdf.shape[:-1], n_samples, cdf.shape[-1]), -1, inds_g)
    bins_g = torch.gather(bins.unsqueeze(-2).expand(*bins.shape[:-1], n_samples, bins.shape[-1]), -1, inds_g)
    denom = (cdf_g[..., 1] - cdf_g[..., 0]).clamp_min(1e-5)
    t = (u - cdf_g[..., 0]) / denom
    return bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
