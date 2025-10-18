import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .nerf.model import NeRF


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--res', type=int, default=64)
    p.add_argument('--aabb', type=float, nargs=6, default=[-1, 1, -1, 1, -1, 1], help='xmin xmax ymin ymax zmin zmax')
    p.add_argument('--out', type=str, required=True)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = NeRF().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    res = args.res
    xmin, xmax, ymin, ymax, zmin, zmax = args.aabb
    xs = torch.linspace(xmin, xmax, res)
    ys = torch.linspace(ymin, ymax, res)
    zs = torch.linspace(zmin, zmax, res)

    grid_rgb = np.zeros((res, res, res, 3), dtype=np.float32)
    grid_sigma = np.zeros((res, res, res), dtype=np.float32)

    with torch.no_grad():
        for iz, z in enumerate(zs):
            zz = torch.full((res, res), z.item())
            X, Y = torch.meshgrid(xs, ys, indexing='xy')
            pts = torch.stack([X, Y, zz], dim=-1).reshape(-1, 3).to(device)
            dirs = torch.zeros_like(pts)
            dirs[..., 2] = -1  # look -z
            rgb, sigma = model(pts, dirs)
            grid_rgb[iz] = rgb.cpu().reshape(res, res, 3).numpy()
            grid_sigma[iz] = sigma.cpu().reshape(res, res).numpy()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'rgb.bin').write_bytes(grid_rgb.tobytes())
    (out_dir / 'sigma.bin').write_bytes(grid_sigma.tobytes())
    meta = {
        'shape': [res, res, res],
        'aabb': [xmin, xmax, ymin, ymax, zmin, zmax],
        'dtype': 'float32'
    }
    (out_dir / 'volume_meta.json').write_text(json.dumps(meta, indent=2))
    print(f"Wrote volume to {out_dir}")


if __name__ == '__main__':
    main()
