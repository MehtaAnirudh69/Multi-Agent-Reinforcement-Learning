"""History-based reduced-order estimator.

For agent ``i`` at time ``t`` the online encoder computes

    z_{i,t} = f_theta(o_{i,1:t}, a_{i,1:t-1})

The implementation is one GRU step at a time. The input at each step is the
current dropped observation concatenated with an embedding of the previous
action. The GRU hidden state is projected to ``latent_dim`` units. That
projection is the only vector given to the actor.

Two heads are trained and then discarded at execution time:

* A decoder maps ``z`` back to the local window from before dropout.
  The loss is mean squared error. Dropped cells are zeros in the input and
  keep their original values in the target, so earlier frames can supply a
  cell that the current frame lost.
* An auxiliary head maps ``z`` to one logit per target. Binary cross-entropy
  is applied only when that target cell is inside the visibility radius.
  Completion of a target outside the radius is not used as a label, because
  the local window does not show it.

The hidden state is reset when an episode starts. It is not the global state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from estimation.base_estimator import StateEstimator


class GRUNet(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        n_targets: int,
        hidden_size: int,
        latent_dim: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.obs_dim = obs_dim
        self.n_targets = n_targets
        self.action_embedding = nn.Embedding(n_actions, 8)
        self.input_layer = nn.Linear(obs_dim + 8, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.latent_layer = nn.Linear(hidden_size, latent_dim)
        self.decoder = nn.Linear(latent_dim, obs_dim)
        self.target_head = nn.Linear(latent_dim, n_targets)

    def initial_state(self, batch: int, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros(1, batch, self.hidden_size, device=device)

    def step(
        self,
        observation: torch.Tensor,
        previous_action: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.action_embedding(previous_action.long())
        features = torch.tanh(self.input_layer(torch.cat([observation, embedded], dim=-1)))
        output, hidden = self.gru(features.unsqueeze(1), hidden)
        latent = self.latent_layer(output.squeeze(1))
        return latent, self.decoder(latent), self.target_head(latent), hidden

    def forward_sequence(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, steps, _ = observations.shape
        hidden = self.initial_state(batch, observations.device)
        restored = []
        logits = []
        for time in range(steps):
            _, reconstruction, target_logits, hidden = self.step(
                observations[:, time],
                previous_actions[:, time],
                hidden,
            )
            restored.append(reconstruction)
            logits.append(target_logits)
        return torch.stack(restored, dim=1), torch.stack(logits, dim=1), hidden


class GRUEstimator(StateEstimator):
    name = "gru"

    def __init__(self, net: GRUNet) -> None:
        self.net = net
        self.latent_dim = int(net.latent_layer.out_features)
        self._hidden: torch.Tensor | None = None
        self._last_decoded: np.ndarray | None = None
        self.net.eval()

    def reset(self, n_agents: int) -> None:
        self._hidden = self.net.initial_state(n_agents)

    @classmethod
    def train_model(
        cls,
        dropped: np.ndarray,
        clean: np.ndarray,
        previous_actions: np.ndarray,
        target_open: np.ndarray,
        target_mask: np.ndarray,
        latent_dim: int,
        hidden_size: int = 64,
        epochs: int = 8,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        seed: int = 0,
    ) -> tuple[GRUEstimator, list[float]]:
        torch.manual_seed(seed)
        inputs = torch.as_tensor(dropped, dtype=torch.float32)
        targets = torch.as_tensor(clean, dtype=torch.float32)
        actions = torch.as_tensor(previous_actions, dtype=torch.long)
        labels = torch.as_tensor(target_open, dtype=torch.float32)
        mask = torch.as_tensor(target_mask, dtype=torch.float32)
        net = GRUNet(
            obs_dim=inputs.shape[-1],
            n_actions=5,
            n_targets=labels.shape[-1],
            hidden_size=hidden_size,
            latent_dim=latent_dim,
        )
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        history: list[float] = []
        generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            permutation = torch.randperm(inputs.shape[0], generator=generator)
            total = 0.0
            count = 0
            for start in range(0, inputs.shape[0], batch_size):
                index = permutation[start : start + batch_size]
                restored, logits, _ = net.forward_sequence(inputs[index], actions[index])
                reconstruction = nn.functional.mse_loss(restored, targets[index])
                auxiliary = nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    labels[index],
                    reduction="none",
                )
                weight = mask[index]
                if float(weight.sum()) > 0:
                    auxiliary_loss = (auxiliary * weight).sum() / weight.sum()
                else:
                    auxiliary_loss = restored.new_zeros(())
                loss = reconstruction + auxiliary_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                total += float(loss.item()) * index.shape[0]
                count += int(index.shape[0])
            history.append(total / max(count, 1))
        net.eval()
        return cls(net), history

    def transform(self, observations: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
        if self._hidden is None or self._hidden.shape[1] != len(observations):
            self.reset(len(observations))
        assert self._hidden is not None
        with torch.no_grad():
            latent, reconstruction, _, self._hidden = self.net.step(
                torch.as_tensor(observations, dtype=torch.float32),
                torch.as_tensor(previous_actions, dtype=torch.long),
                self._hidden,
            )
        self._last_decoded = reconstruction.numpy().astype(np.float32)
        return latent.numpy().astype(np.float32)

    def reconstruct_sequence(self, dropped: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            restored, _, _ = self.net.forward_sequence(
                torch.as_tensor(dropped, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
            )
        return restored.squeeze(0).numpy().astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "obs_dim": self.net.obs_dim,
                "hidden_size": self.net.hidden_size,
                "latent_dim": self.latent_dim,
                "n_targets": self.net.n_targets,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, **kwargs: object) -> GRUEstimator:
        del kwargs
        payload = torch.load(path, map_location="cpu", weights_only=False)
        net = GRUNet(
            obs_dim=int(payload["obs_dim"]),
            n_actions=5,
            n_targets=int(payload["n_targets"]),
            hidden_size=int(payload["hidden_size"]),
            latent_dim=int(payload["latent_dim"]),
        )
        net.load_state_dict(payload["state_dict"])
        net.eval()
        return cls(net)
