"""Minimal PyTorch Variational Autoencoder (VAE) for EMG windows.

Assumes normalized EMG windows with shape (batch, 10, 256).
- Encoder: simple 1D convolutions -> (mu, logvar)
- Reparameterization trick
- Decoder: transposed 1D convolutions -> reconstruction with same shape

No training code is included.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "PyTorch is required for `src/models/vae.py`. Install dependencies (e.g., `pip install -r requirements.txt`)."
    ) from e


class Conv1dVAE(nn.Module):
    """A small convolutional VAE for inputs shaped (B, 10, 256)."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)

        # Input: (B, 10, 256)
        # After four stride-2 conv blocks: length 256 -> 128 -> 64 -> 32 -> 16
        self.encoder = nn.Sequential(
            nn.Conv1d(10, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )

        self._enc_channels = 256
        self._enc_length = 16
        enc_flat = self._enc_channels * self._enc_length

        self.fc_mu = nn.Linear(enc_flat, self.latent_dim)
        self.fc_logvar = nn.Linear(enc_flat, self.latent_dim)

        self.fc_dec = nn.Linear(self.latent_dim, enc_flat)

        # Decoder mirrors the encoder to return (B, 10, 256)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 10, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode x into (mu, logvar)."""
        h = self.encoder(x)
        h = h.flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z via the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent z back to a reconstruction shaped like the input."""
        h = self.fc_dec(z)
        h = h.view(-1, self._enc_channels, self._enc_length)
        x_hat = self.decoder(h)
        return x_hat

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (reconstruction, mu, logvar)."""
        if x.ndim != 3 or x.shape[1] != 10 or x.shape[2] != 256:
            raise ValueError(f"Expected input shape (B, 10, 256); got {tuple(x.shape)}")

        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)

        # Defensive check to ensure the decoder returns the correct shape.
        if x_hat.shape != x.shape:
            raise RuntimeError(f"Decoder output shape {tuple(x_hat.shape)} != input shape {tuple(x.shape)}")

        return x_hat, mu, logvar
