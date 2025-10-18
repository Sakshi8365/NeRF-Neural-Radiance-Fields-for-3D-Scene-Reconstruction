import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

from .nerf.model import NeRF
from .nerf.rays import sample_stratified, get_ray_points, sample_pdf
from .nerf.render import volume_render
from .nerf.synth import pose_spherical, rays_from_cam, gt_sphere_rgba


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--height', type=int, default=64)
    p.add_argument('--focal', type=float, default=64)
    p.add_argument('--n-samples', type=int, default=64, help='coarse samples per ray')
    p.add_argument('--n-samples-fine', type=int, default=64, help='fine samples per ray (0 to disable)')
    p.add_argument('--near', type=float, default=2.0)
    p.add_argument('--far', type=float, default=6.0)
    p.add_argument('--iters', type=int, default=400)
    p.add_argument('--batch-rays', type=int, default=1024)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--out', type=str, default='out')
    p.add_argument('--dataset', type=str, choices=['synthetic','blender'], default='synthetic')
    p.add_argument('--data', type=str, help='Path to dataset root (for blender)')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    H, W = args.height, args.width
    focal = args.focal

    model = NeRF().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == 'synthetic':
        # one fixed camera for overfit
        c2w = pose_spherical(40, -20, 3.5)
        rays_o_full, rays_d_full = rays_from_cam(H, W, focal, c2w, device)
        # ground truth colors by rendering the synthetic field
        with torch.no_grad():
            near = torch.full((H, W), args.near, device=device)
            far = torch.full((H, W), args.far, device=device)
            z = sample_stratified(near, far, args.n_samples)
            pts = get_ray_points(rays_o_full, rays_d_full, z)
            rgb_gt, sigma_gt = gt_sphere_rgba(pts)
            rgb_gt, _ = volume_render(rgb_gt, sigma_gt, z, rays_d_full)
    else:
        from .nerf.datasets.blender import BlenderDataset
        if not args.data:
            raise SystemExit('--data path is required for --dataset blender')
        ds = BlenderDataset(args.data, split='train', device=device)
        rays_o_full, rays_d_full, rgb_gt = ds.get_all_rays()
        # Use dataset width/height and focal
        H, W = ds.H, ds.W
        focal = float(ds.focal)

    coords = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'), dim=-1).reshape(-1, 2)
    coords = coords.to(device)

    for it in range(1, args.iters + 1):
        # pick a batch of rays
        if args.dataset == 'blender':
            N = rays_o_full.shape[0]
            sel = torch.randint(0, N * H * W, (args.batch_rays,), device=device)
            img_ids = sel // (H * W)
            pix = sel % (H * W)
            ys = pix // W
            xs = pix % W
            rays_o = rays_o_full[img_ids, ys, xs]
            rays_d = rays_d_full[img_ids, ys, xs]
            rgb_true_sel = rgb_gt[img_ids, ys, xs]
        else:
            sel = torch.randint(0, H * W, (args.batch_rays,), device=device)
            ys = sel // W
            xs = sel % W
            rays_o = rays_o_full[ys, xs]
            rays_d = rays_d_full[ys, xs]
            rgb_true_sel = rgb_gt[ys, xs]

        # coarse samples
        near = torch.full((args.batch_rays,), args.near, device=device)
        far = torch.full((args.batch_rays,), args.far, device=device)
        z = sample_stratified(near, far, args.n_samples)
        pts = get_ray_points(rays_o, rays_d, z)

        # evaluate model at coarse samples
        S = z.shape[-1]
        pts_flat = pts.reshape(-1, 3)
        dirs_flat = rays_d[:, None, :].expand(-1, S, -1).reshape(-1, 3)
        rgb, sigma = model(pts_flat, dirs_flat)
        rgb = rgb.reshape(-1, S, 3)
        sigma = sigma.reshape(-1, S, 1)

        rgb_pred, weights = volume_render(rgb, sigma, z, rays_d)

        # hierarchical sampling (fine)
        if args.n_samples_fine > 0:
            with torch.no_grad():
                mids = 0.5 * (z[..., 1:] + z[..., :-1])
                z_fine = sample_pdf(mids, weights[..., 1:-1].detach(), args.n_samples_fine)
                z_all = torch.sort(torch.cat([z, z_fine], dim=-1), dim=-1).values
            pts_all = get_ray_points(rays_o, rays_d, z_all)
            S_all = z_all.shape[-1]
            pts_all_flat = pts_all.reshape(-1, 3)
            dirs_all_flat = rays_d[:, None, :].expand(-1, S_all, -1).reshape(-1, 3)
            rgb_all, sigma_all = model(pts_all_flat, dirs_all_flat)
            rgb_all = rgb_all.reshape(-1, S_all, 3)
            sigma_all = sigma_all.reshape(-1, S_all, 1)
            rgb_pred, _ = volume_render(rgb_all, sigma_all, z_all, rays_d)

        # compute loss and optimize
        loss = F.mse_loss(rgb_pred, rgb_true_sel)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % 50 == 0 or it == 1:
            print(f"iter {it:04d}  loss {loss.item():.6f}")

    torch.save({'model': model.state_dict()}, out_dir / 'ckpt.pt')
    print(f"Saved checkpoint to {out_dir/'ckpt.pt'}")


if __name__ == '__main__':
    main()
