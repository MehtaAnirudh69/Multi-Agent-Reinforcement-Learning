"""Centralized critic.

The critic reads the global feature vector produced by the simulator.
It is used only while computing advantages during training. Action selection
does not call it.
"""

from __future__ import annotations

import torch
from torch import nn

from marl.actor import _orthogonal_tanh


class Critic(nn.Module):
    """Centralized value function with one output per agent.

    The input is the global feature vector. Each output is that agent's
    own expected return, so the advantage of a collision stays with the
    agent that collided.
    """

    def __init__(self, state_dim: int, n_agents: int = 1, hidden: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.value = nn.Linear(hidden, n_agents)
        self.body.apply(_orthogonal_tanh)
        nn.init.orthogonal_(self.value.weight, gain=1.0)
        nn.init.zeros_(self.value.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.value(self.body(state))
