"""Lightweight agent identity.

Positions, observations and rewards live in the environment. This class
only names an agent so logs, tests and the grid figure stay readable.
Policy networks are intentionally absent until MAPPO is implemented.
"""

from __future__ import annotations

from dataclasses import dataclass


# Distinct colours for the Phase 1 matplotlib figure.
AGENT_COLOURS: tuple[str, ...] = (
    "#d62728",
    "#1f77b4",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
)


@dataclass(frozen=True)
class Agent:
    """One cooperative agent.

    Attributes:
        agent_id: Zero-based index. This is the index used by ``step``.
        name: Short label such as ``A``, ``B`` or ``C``.
        colour: Hex colour used by the visualiser.
    """

    agent_id: int
    name: str
    colour: str

    @staticmethod
    def roster(n_agents: int) -> tuple[Agent, ...]:
        """Build agents ``A, B, C, ...`` in index order."""
        if n_agents < 1:
            raise ValueError("n_agents must be at least 1.")
        if n_agents > 26:
            raise ValueError("This teaching build supports at most 26 agents.")
        return tuple(
            Agent(
                agent_id=index,
                name=chr(ord("A") + index),
                colour=AGENT_COLOURS[index % len(AGENT_COLOURS)],
            )
            for index in range(n_agents)
        )
