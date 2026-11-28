"""Decentralized actor.

One shared network is used for every agent. Each forward pass still receives
only that agent's own estimated state, and each agent samples its own action.
Sharing weights is the standard MAPPO choice for identical agents; it does
not give an agent another agent's observation.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


def _orthogonal_tanh(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.zeros_(module.bias)


class Actor(nn.Module):
    def __init__(self, input_dim: int, n_actions: int = 5, hidden: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.logits = nn.Linear(hidden, n_actions)
        self.body.apply(_orthogonal_tanh)
        # A small output layer keeps the initial policy close to uniform,
        # so the first updates are not already committed to one bad action.
        nn.init.orthogonal_(self.logits.weight, gain=0.01)
        nn.init.zeros_(self.logits.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.logits(self.body(features))

    def distribution(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> Categorical:
        logits = self.forward(features)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1.0e8)
        return Categorical(logits=logits)

    def act(
        self,
        features: torch.Tensor,
        deterministic: bool = False,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(features, mask)
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()
