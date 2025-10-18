import torch
import torch.nn as nn
from .encoding import PositionalEncoding


class NeRF(nn.Module):
    """Minimal NeRF MLP: encodes positions and view dirs, outputs sigma and RGB.

    This keeps the architecture small so it can run on CPU for a tiny demo.
    """

    def __init__(self, 
                 pos_freqs: int = 6, 
                 dir_freqs: int = 4, 
                 hidden: int = 128):
        super().__init__()
        self.pos_enc = PositionalEncoding(3, pos_freqs)
        self.dir_enc = PositionalEncoding(3, dir_freqs)

        in_pos = self.pos_enc.out_dim
        in_dir = self.dir_enc.out_dim

        self.mlp_sigma = nn.Sequential(
            nn.Linear(in_pos, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )
        self.fc_sigma = nn.Linear(hidden, 1)
        self.fc_feat = nn.Linear(hidden, hidden)

        self.mlp_rgb = nn.Sequential(
            nn.Linear(hidden + in_dir, hidden//2), nn.ReLU(inplace=True),
            nn.Linear(hidden//2, 3), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, d: torch.Tensor):
        # x: (...,3), d: (...,3)
        x_enc = self.pos_enc(x)
        h = self.mlp_sigma(x_enc)
        sigma = torch.relu(self.fc_sigma(h))
        feat = self.fc_feat(h)
        d_enc = self.dir_enc(d)
        rgb = self.mlp_rgb(torch.cat([feat, d_enc], dim=-1))
        return rgb, sigma
