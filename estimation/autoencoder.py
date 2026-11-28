"""Denoising autoencoder.

The encoder compresses one observation into ``latent_dim`` units. The
decoder maps that vector back toward the local window from before dropout.
Cells the sensor dropped are zeros in the input and keep their real values
in the target, so the network is trained to impute them from the other
cells in the same frame. It has no memory of earlier frames.

The actor receives only the latent vector. It does not receive the decoder
output or the clean window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from estimation.base_estimator import StateEstimator


class AutoencoderNet(nn.Module):
    def __init__(self, obs_dim: int, latent_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, obs_dim),
        )

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(observation)
        return latent, self.decoder(latent)


class AutoencoderEstimator(StateEstimator):
    name = "autoencoder"

    def __init__(self, net: AutoencoderNet) -> None:
        self.net = net
        self.latent_dim = int(net.encoder[-1].out_features)
        self.net.eval()

    @classmethod
    def train_model(
        cls,
        dropped: np.ndarray,
        clean: np.ndarray,
        latent_dim: int,
        epochs: int = 12,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        seed: int = 0,
    ) -> tuple[AutoencoderEstimator, list[float]]:
        torch.manual_seed(seed)
        inputs = torch.as_tensor(dropped, dtype=torch.float32)
        targets = torch.as_tensor(clean, dtype=torch.float32)
        net = AutoencoderNet(inputs.shape[1], latent_dim)
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        losses: list[float] = []
        generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            permutation = torch.randperm(inputs.shape[0], generator=generator)
            total = 0.0
            count = 0
            for start in range(0, inputs.shape[0], batch_size):
                index = permutation[start : start + batch_size]
                latent, reconstructed = net(inputs[index])
                del latent
                loss = nn.functional.mse_loss(reconstructed, targets[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * index.shape[0]
                count += int(index.shape[0])
            losses.append(total / max(count, 1))
        net.eval()
        return cls(net), losses

    def transform(self, observations: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
        del previous_actions
        with torch.no_grad():
            latent, _ = self.net(torch.as_tensor(observations, dtype=torch.float32))
        return latent.numpy().astype(np.float32)

    def reconstruct(self, observations: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            _, restored = self.net(torch.as_tensor(observations, dtype=torch.float32))
        return restored.numpy().astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)

    @classmethod
    def load(cls, path: Path, **kwargs: object) -> AutoencoderEstimator:
        obs_dim = int(kwargs["obs_dim"])
        latent_dim = int(kwargs["latent_dim"])
        net = AutoencoderNet(obs_dim, latent_dim)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        net.eval()
        return cls(net)
