"""Minimal Transformer-based generator (autoencoder-style) for EMG windows.

Project conventions:
- Input/output windows: (B, 10, 256)
- Treat time (256) as sequence length
- Treat 10 EMG channels as features per time step

Model overview (kept intentionally simple):
1) Project per-timestep features (10) -> embedding (d_model)
2) Add positional encoding
3) Transformer encoder stack
4) Compress to a latent vector (pooled over time)
5) Expand latent back to a sequence (repeat over time)
6) Transformer "decoder" stack (implemented as another encoder stack)
7) Project back to 10 channels

No training code included.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "PyTorch is required for `src/models/transformer_generator.py`. Install dependencies (e.g., `pip install -r requirements.txt`)."
    ) from e


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding with a fixed maximum sequence length."""

    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.pos = nn.Parameter(torch.zeros(1, self.max_len, int(d_model)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        if x.ndim != 3:
            raise ValueError(f"Expected x to be 3D (B,T,d_model); got shape {tuple(x.shape)}")
        t = x.shape[1]
        if t > self.max_len:
            raise ValueError(f"Sequence length {t} exceeds max_len {self.max_len}")
        return x + self.pos[:, :t]


class TransformerGenerator(nn.Module):
    """A small Transformer autoencoder for EMG windows shaped (B, 10, 256)."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        latent_dim: int | None = None,
        seq_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim) if latent_dim is not None else int(d_model)

        # (B, 256, 10) -> (B, 256, d_model)
        self.in_proj = nn.Linear(10, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.pos_enc = LearnablePositionalEncoding(self.d_model, max_len=self.seq_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            activation="relu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers))

        # Compress encoder outputs to a latent vector.
        # Use mean pooling over time then a small projection.
        self.to_latent = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.latent_dim),
        )

        # Expand latent back to the model dimension before decoding.
        self.from_latent = nn.Sequential(
            nn.Linear(self.latent_dim, self.d_model),
            nn.ReLU(inplace=True),
        )

        dec_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            activation="relu",
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=int(num_layers))

        # (B, 256, d_model) -> (B, 256, 10)
        self.out_proj = nn.Linear(self.d_model, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct/generate EMG windows.

        Args:
          x: (B, 10, 256)

        Returns:
          x_hat: (B, 10, 256)
        """
        if x.ndim != 3 or x.shape[1] != 10 or x.shape[2] != self.seq_len:
            raise ValueError(f"Expected input shape (B, 10, {self.seq_len}); got {tuple(x.shape)}")

        # Rearrange to (B, T, C) for Transformer processing.
        x_seq = x.transpose(1, 2)  # (B, 256, 10)

        h = self.in_proj(x_seq)  # (B, 256, d_model)
        h = self.in_norm(h)
        h = self.pos_enc(h)
        h = self.encoder(h)  # (B, 256, d_model)

        # Latent vector: mean over time.
        pooled = h.mean(dim=1)  # (B, d_model)
        z = self.to_latent(pooled)  # (B, latent_dim)

        # Decode: repeat latent across time, add positional encoding, run decoder stack.
        h0 = self.from_latent(z)  # (B, d_model)
        h_dec = h0.unsqueeze(1).expand(-1, self.seq_len, -1)  # (B, 256, d_model)
        h_dec = self.pos_enc(h_dec)
        h_dec = self.decoder(h_dec)  # (B, 256, d_model)

        y_seq = self.out_proj(h_dec)  # (B, 256, 10)
        y = y_seq.transpose(1, 2)  # (B, 10, 256)

        if y.shape != x.shape:
            raise RuntimeError(f"Output shape {tuple(y.shape)} != input shape {tuple(x.shape)}")
        return y
