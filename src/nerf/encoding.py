import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for NeRF-style inputs.

    Args:
        num_freqs: number of frequency bands (L)
        include_input: whether to concatenate the raw input
        log_sampling: if True, frequencies are 2^k; else linear
    """

    def __init__(self, input_dims: int, num_freqs: int = 10, include_input: bool = True, log_sampling: bool = True):
        super().__init__()
        self.include_input = include_input
        self.input_dims = input_dims
        self.num_freqs = num_freqs
        if log_sampling:
            self.freq_bands = 2 ** torch.linspace(0.0, num_freqs - 1, num_freqs)
        else:
            self.freq_bands = torch.linspace(2 ** 0.0, 2 ** (num_freqs - 1), num_freqs)

        out_dim = 0
        if include_input:
            out_dim += input_dims
        out_dim += input_dims * num_freqs * 2
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., input_dims)
        encodings = []
        if self.include_input:
            encodings.append(x)
        for freq in self.freq_bands.to(x.device):
            encodings.append(torch.sin(x * freq))
            encodings.append(torch.cos(x * freq))
        return torch.cat(encodings, dim=-1)
