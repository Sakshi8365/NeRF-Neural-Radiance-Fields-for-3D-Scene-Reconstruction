import sys, os
import torch
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.nerf.encoding import PositionalEncoding
from src.nerf.render import volume_render


def test_positional_encoding_shapes():
    enc = PositionalEncoding(3, num_freqs=4)
    x = torch.randn(2, 3)
    y = enc(x)
    assert y.shape == (2, enc.out_dim)


def test_volume_render_shapes():
    B, S = 4, 8
    rgb = torch.rand(B, S, 3)
    sigma = torch.rand(B, S, 1)
    z = torch.linspace(0.1, 1.0, S).expand(B, S)
    dirs = torch.randn(B, 3)
    comp, w = volume_render(rgb, sigma, z, dirs)
    assert comp.shape == (B, 3)
    assert w.shape == (B, S)
