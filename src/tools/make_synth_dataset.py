import argparse
import math
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch

from ..nerf.synth import pose_spherical, rays_from_cam, gt_sphere_rgba
from ..nerf.rays import sample_stratified, get_ray_points
from ..nerf.render import volume_render


def save_png(img: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--n', type=int, default=20, help='number of views')
    ap.add_argument('--H', type=int, default=128)
    ap.add_argument('--W', type=int, default=128)
    ap.add_argument('--focal', type=float, default=128)
    ap.add_argument('--near', type=float, default=2.0)
    ap.add_argument('--far', type=float, default=6.0)
    ap.add_argument('--samples', type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out)
    images_dir = out / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    H, W, focal = args.H, args.W, args.focal
    angle_x = 2 * math.atan(0.5 * W / focal)

    frames = []
    for i in range(args.n):
        theta = (i / args.n) * 360.0
        phi = -20.0
        radius = 3.5
        c2w = pose_spherical(theta, phi, radius)
        rays_o, rays_d = rays_from_cam(H, W, focal, c2w, device)
        near = torch.full((H, W), args.near, device=device)
        far = torch.full((H, W), args.far, device=device)
        z = sample_stratified(near, far, args.samples)
        pts = get_ray_points(rays_o, rays_d, z)
        rgb_gt, sigma_gt = gt_sphere_rgba(pts)
        comp, _ = volume_render(rgb_gt, sigma_gt, z, rays_d)
        comp = (comp.clamp(0,1) * 255.0).byte().cpu().numpy()  # (H*W?,3) or (H,W,3)? ensure shape
        # volume_render returns (H,W,3) when inputs were (H,W,S,...)
        if comp.ndim == 2:
            comp = comp.reshape(H, W, 3)
        out_path = images_dir / f'frame_{i:05d}.png'
        save_png(comp, out_path)
        frames.append({
            'file_path': str(Path('images') / out_path.name),
            'transform_matrix': c2w.tolist(),
        })

    transforms = {
        'camera_angle_x': angle_x,
        'frames': frames,
        'scale': 1.0,
    }
    (out / 'transforms_train.json').write_text(json.dumps(transforms, indent=2))
    print(f'Wrote synthetic dataset with {args.n} images to {out}')


if __name__ == '__main__':
    main()
