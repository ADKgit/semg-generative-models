"""Minimal diffusion-style denoising model for EMG windows.

Project conventions:
- Windows are normalized and shaped (B, 10, 256)
- Diffusion training will pass a noisy window x_t and a timestep t
- Model predicts the noise epsilon with the same shape as x_t

This is intentionally small and practical (baseline-ready), not a full DDPM.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "PyTorch is required for `src/models/diffusion_model.py`. Install dependencies (e.g., `pip install -r requirements.txt`)."
    ) from e


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal embedding for diffusion timesteps.

    Accepts integer or float timesteps shaped (B,) and returns (B, emb_dim).
    """

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        emb_dim = int(emb_dim)
        if emb_dim <= 0:
            raise ValueError("emb_dim must be positive")
        self.emb_dim = emb_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1:
            raise ValueError(f"Expected t to have shape (B,); got {tuple(t.shape)}")

        half = self.emb_dim // 2
        device = t.device
        dtype = torch.float32

        t = t.to(dtype)
        if half == 0:
            return t[:, None]

        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device=device, dtype=dtype))
            * torch.arange(half, device=device, dtype=dtype)
            / float(half)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (B, 2*half)

        if self.emb_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(t.shape[0], 1, device=device, dtype=dtype)], dim=1)

        return emb


class TimestepMLP(nn.Module):
    """Timestep embedding: sinusoidal -> small MLP."""

    def __init__(self, emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.sin = SinusoidalTimestepEmbedding(emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(int(emb_dim), int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sin(t))


def _pick_group_count(num_channels: int, max_groups: int = 8) -> int:
    """Pick a GroupNorm group count that divides num_channels.

    Keeps normalization robust for small channel counts.
    """

    c = int(num_channels)
    if c <= 0:
        raise ValueError("num_channels must be positive")
    for g in (max_groups, 4, 2, 1):
        if g <= c and (c % g == 0):
            return g
    return 1


class ResBlock1D(nn.Module):
    """Residual block with additive timestep conditioning.

    Shape:
      x:     (B, C_in, T)
      t_emb: (B, time_dim)
      out:   (B, C_out, T)

    Implementation is intentionally simple and readable:
      GN -> ReLU -> Conv
      + time_bias
      GN -> ReLU -> Conv
      + residual (1x1 conv if channels change)
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        kernel_size: int = 3,
        use_groupnorm: bool = True,
    ) -> None:
        super().__init__()
        in_ch = int(in_ch)
        out_ch = int(out_ch)
        time_dim = int(time_dim)

        k = int(kernel_size)
        if k % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve length")
        pad = k // 2

        if use_groupnorm:
            self.norm1 = nn.GroupNorm(_pick_group_count(in_ch), in_ch)
            self.norm2 = nn.GroupNorm(_pick_group_count(out_ch), out_ch)
        else:
            self.norm1 = nn.BatchNorm1d(in_ch)
            self.norm2 = nn.BatchNorm1d(out_ch)

        self.act = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=pad)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=k, padding=pad)

        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)

        # Inject timestep embedding as a per-channel bias.
        h = h + self.time_proj(t_emb)[:, :, None]

        h = self.norm2(h)
        h = self.act(h)
        h = self.conv2(h)

        return h + self.skip(x)


class Downsample1D(nn.Module):
    """Downsample by 2 using a strided conv (keeps it learnable)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(int(in_ch), int(out_ch), kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1D(nn.Module):
    """Upsample by 2 using a transposed conv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose1d(int(in_ch), int(out_ch), kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)


class DenoiseConv1D(nn.Module):
    """Small 1D residual U-Net denoiser for diffusion (final-year-project level).

    Args:
      in_channels: EMG channels (default 10)
    base_channels: hidden width (e.g., 32 or 64)
    num_blocks: legacy depth knob. Mapped to `res_blocks_per_stage = max(1, num_blocks // 2)`.
      time_emb_dim: sinusoidal embedding dimension
      time_hidden_dim: MLP output dimension used for conditioning
      kernel_size: odd kernel size for length-preserving conv
      dropout: dropout within conv blocks

    Forward:
      x_t: (B, C, T)
      t:   (B,)
      returns predicted noise eps: (B, C, T)
    """

    def __init__(
        self,
        in_channels: int = 10,
        base_channels: int = 64,
        num_blocks: int = 4,
        time_emb_dim: int = 64,
        time_hidden_dim: int | None = None,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.num_blocks = int(num_blocks)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)

        if self.in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if self.base_channels <= 0:
            raise ValueError("base_channels must be positive")
        if self.num_blocks <= 0:
            raise ValueError("num_blocks must be positive")

        # Time embedding used by all residual blocks.
        # Default expands capacity a bit while staying small.
        time_hidden_dim = int(time_hidden_dim) if time_hidden_dim is not None else (self.base_channels * 4)
        self.time_hidden_dim = int(time_hidden_dim)
        self.time = TimestepMLP(emb_dim=int(time_emb_dim), hidden_dim=self.time_hidden_dim)

        # Map legacy num_blocks into a small, stable depth per stage.
        self.res_blocks_per_stage = max(1, int(self.num_blocks) // 2)

        c0 = self.base_channels
        c1 = self.base_channels * 2
        c2 = self.base_channels * 4

        # Input projection: (B, in_channels, 256) -> (B, c0, 256)
        k = self.kernel_size
        if k % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve length")
        self.in_proj = nn.Conv1d(self.in_channels, c0, kernel_size=k, padding=k // 2)

        # Encoder (2 downsamples): 256 -> 128 -> 64
        self.enc0 = nn.ModuleList(
            [
                ResBlock1D(c0, c0, time_dim=self.time_hidden_dim, kernel_size=k),
                *[
                    ResBlock1D(c0, c0, time_dim=self.time_hidden_dim, kernel_size=k)
                    for _ in range(self.res_blocks_per_stage - 1)
                ],
            ]
        )
        self.down1 = Downsample1D(c0, c1)  # (B, c1, 128)

        self.enc1 = nn.ModuleList(
            [
                ResBlock1D(c1, c1, time_dim=self.time_hidden_dim, kernel_size=k),
                *[
                    ResBlock1D(c1, c1, time_dim=self.time_hidden_dim, kernel_size=k)
                    for _ in range(self.res_blocks_per_stage - 1)
                ],
            ]
        )
        self.down2 = Downsample1D(c1, c2)  # (B, c2, 64)

        # Bottleneck at lowest resolution (64 time steps).
        self.mid0 = ResBlock1D(c2, c2, time_dim=self.time_hidden_dim, kernel_size=k)
        self.mid1 = ResBlock1D(c2, c2, time_dim=self.time_hidden_dim, kernel_size=k)

        # Decoder: upsample + skip concat + residual blocks.
        self.up1 = Upsample1D(c2, c1)  # (B, c1, 128)
        self.dec1 = nn.ModuleList(
            [
                ResBlock1D(c1 + c1, c1, time_dim=self.time_hidden_dim, kernel_size=k),
                *[
                    ResBlock1D(c1, c1, time_dim=self.time_hidden_dim, kernel_size=k)
                    for _ in range(self.res_blocks_per_stage - 1)
                ],
            ]
        )

        self.up0 = Upsample1D(c1, c0)  # (B, c0, 256)
        self.dec0 = nn.ModuleList(
            [
                ResBlock1D(c0 + c0, c0, time_dim=self.time_hidden_dim, kernel_size=k),
                *[
                    ResBlock1D(c0, c0, time_dim=self.time_hidden_dim, kernel_size=k)
                    for _ in range(self.res_blocks_per_stage - 1)
                ],
            ]
        )

        # Output projection back to epsilon prediction.
        self.out_proj = nn.Conv1d(c0, self.in_channels, kernel_size=1)

        self.drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Expected project convention: x_t is (B, 10, 256)
        if x_t.ndim != 3:
            raise ValueError(f"Expected x_t to be 3D (B,C,T); got {tuple(x_t.shape)}")
        b, c, t_len = x_t.shape
        if c != self.in_channels:
            raise ValueError(f"Expected x_t channels={self.in_channels}; got shape {tuple(x_t.shape)}")
        if t_len % 4 != 0:
            raise ValueError(
                f"Expected T divisible by 4 for two downsampling stages; got T={t_len}"
            )
        if t.ndim != 1 or t.shape[0] != b:
            raise ValueError(
                f"Expected t shape (B,) matching batch; got x_t={tuple(x_t.shape)}, t={tuple(t.shape)}"
            )

        # t_emb: (B, time_hidden_dim)
        t_emb = self.time(t)

        # Encoder
        h0 = self.in_proj(x_t)  # (B, c0, T)
        for blk in self.enc0:
            h0 = blk(h0, t_emb)
        h0 = self.drop(h0)

        h1 = self.down1(h0)  # (B, c1, T/2)
        for blk in self.enc1:
            h1 = blk(h1, t_emb)
        h1 = self.drop(h1)

        h2 = self.down2(h1)  # (B, c2, T/4)

        # Bottleneck
        h2 = self.mid0(h2, t_emb)
        h2 = self.mid1(h2, t_emb)

        # Decoder
        u1 = self.up1(h2)  # (B, c1, T/2)
        if u1.shape[-1] != h1.shape[-1]:
            raise RuntimeError(f"Upsample mismatch: up1 T={u1.shape[-1]} vs skip T={h1.shape[-1]}")
        u1 = torch.cat([u1, h1], dim=1)  # (B, 2*c1, T/2)
        for blk in self.dec1:
            u1 = blk(u1, t_emb)
        u1 = self.drop(u1)

        u0 = self.up0(u1)  # (B, c0, T)
        if u0.shape[-1] != h0.shape[-1]:
            raise RuntimeError(f"Upsample mismatch: up0 T={u0.shape[-1]} vs skip T={h0.shape[-1]}")
        u0 = torch.cat([u0, h0], dim=1)  # (B, 2*c0, T)
        for blk in self.dec0:
            u0 = blk(u0, t_emb)
        u0 = self.drop(u0)

        eps = self.out_proj(u0)
        if eps.shape != x_t.shape:
            raise RuntimeError(f"Output shape {tuple(eps.shape)} != input shape {tuple(x_t.shape)}")
        return eps
