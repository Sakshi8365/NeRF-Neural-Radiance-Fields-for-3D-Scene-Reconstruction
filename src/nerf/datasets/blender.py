from __future__ import annotations
import json
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
from PIL import Image
import torch


def load_transforms(path: Path) -> Dict[str, Any]:
    with open(path, 'r') as f:
        data = json.load(f)
    return data


def c2w_from_list(l: list) -> torch.Tensor:
    m = torch.tensor(l, dtype=torch.float32)
    if m.shape == (3, 4):
        m = torch.cat([m, torch.tensor([[0,0,0,1]], dtype=torch.float32)], dim=0)
    return m


def rays_from_intrinsics(H: int, W: int, focal: float, c2w: torch.Tensor, device: torch.device):
    i, j = torch.meshgrid(
        torch.arange(W, dtype=torch.float32, device=device),
        torch.arange(H, dtype=torch.float32, device=device),
        indexing='xy')
    dirs = torch.stack([(i - W*0.5)/focal, -(j - H*0.5)/focal, -torch.ones_like(i)], dim=-1)
    R = c2w[:3, :3].to(device)
    t = c2w[:3, 3].to(device)
    rays_d = (dirs @ R.T)
    rays_d = rays_d / (torch.norm(rays_d, dim=-1, keepdim=True) + 1e-9)
    rays_o = t.expand_as(rays_d)
    return rays_o, rays_d


class BlenderDataset:
    """Minimal loader for Blender/LLFF-style transforms.json with RGBA PNGs.

    Expects a directory with images and a transforms_*.json (train/val/test).
    """

    def __init__(self, root: str | Path, split: str = 'train', device: torch.device | None = None):
        self.root = Path(root)
        self.split = split
        self.device = device or torch.device('cpu')
        # prefer transforms_train.json else transforms.json
        cand = [self.root / f'transforms_{split}.json', self.root / 'transforms.json']
        self.tf_path = next((p for p in cand if p.exists()), None)
        if self.tf_path is None:
            raise FileNotFoundError(f"No transforms json found in {self.root}")

        self.tf = load_transforms(self.tf_path)
        self.frames = self.tf['frames']
        self.scale = float(self.tf.get('scale', 1.0))
        self.focal = float(self.tf.get('focal_length', 0.0))
        self.camera_angle_x = float(self.tf.get('camera_angle_x', 0.0))

        # Gather images and poses
        self.images = []
        self.c2w_mats = []
        for fr in self.frames:
            fpath = self.root / fr['file_path']
            if not fpath.suffix:
                fpath = fpath.with_suffix('.png')
            if not fpath.is_file():
                # some datasets save file paths without split prefix
                alt = self.root / (fr['file_path'].split('/')[-1] + '.png')
                fpath = alt if alt.is_file() else fpath
            with Image.open(fpath) as im:
                im = im.convert('RGBA')
                self.images.append(np.array(im))
            self.c2w_mats.append(c2w_from_list(fr['transform_matrix']))

        self.images = np.stack(self.images, axis=0)  # (N,H,W,4)
        self.c2w_mats = torch.stack(self.c2w_mats, dim=0)  # (N,4,4)
        self.N, self.H, self.W, _ = self.images.shape

        # derive focal if not specified: focal = 0.5*W / tan(0.5*camera_angle_x)
        if self.focal <= 0 and self.camera_angle_x > 0:
            self.focal = 0.5 * self.W / np.tan(0.5 * self.camera_angle_x)

        self.images_t = torch.from_numpy(self.images.astype(np.float32) / 255.0).to(self.device)

    def get_all_rays(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rays_o_list = []
        rays_d_list = []
        rgbs_list = []
        for i in range(self.N):
            c2w = self.c2w_mats[i]
            rays_o, rays_d = rays_from_intrinsics(self.H, self.W, self.focal, c2w, self.device)
            rgb = self.images_t[i, ..., :3] * self.images_t[i, ..., 3:4] + (1 - self.images_t[i, ..., 3:4])  # composite on white
            rays_o_list.append(rays_o)
            rays_d_list.append(rays_d)
            rgbs_list.append(rgb)
        rays_o = torch.stack(rays_o_list, dim=0)  # (N,H,W,3)
        rays_d = torch.stack(rays_d_list, dim=0)  # (N,H,W,3)
        rgbs = torch.stack(rgbs_list, dim=0)      # (N,H,W,3)
        return rays_o, rays_d, rgbs
