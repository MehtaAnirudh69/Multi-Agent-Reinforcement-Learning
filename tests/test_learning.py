"""Small checks for dropout, PCA, GAE and one real PPO update."""

from __future__ import annotations

import numpy as np
import torch

from environment import GridWorld
from environment.observations import apply_observation_loss
from estimation.pca_estimator import PCAEstimator
from marl.action_mask import local_action_mask
from marl.actor import Actor
from marl.critic import Critic
from marl.mappo import MAPPO, MAPPOConfig
from marl.rollout_buffer import compute_gae


def test_observation_loss_clears_visible_cells() -> None:
    env = GridWorld.from_yaml()
    env.reset(seed=1)
    original = env.get_local_observation(0)
    rng = np.random.default_rng(0)
    dropped = apply_observation_loss(original, 1.0, rng)
    assert float(dropped.local_grid[4].sum()) == 0.0
    assert dropped.flat[-2] == original.flat[-2]
    env.set_observation_loss(0.6)
    first = env.get_local_observation(1)
    second = env.get_local_observation(1)
    assert np.array_equal(first.flat, second.flat)


def test_pca_latent_is_16_and_reloads(tmp_path) -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(40, 20)).astype(np.float64)
    model = PCAEstimator.fit(data, latent_dim=16)
    transformed = model.transform(data[:4], np.zeros(4, dtype=np.int64))
    assert transformed.shape == (4, 16)
    path = tmp_path / "pca.joblib"
    model.save(path)
    loaded = PCAEstimator.load(path)
    again = loaded.transform(data[:4], np.zeros(4, dtype=np.int64))
    assert np.allclose(transformed, again)


def test_gae_bootstraps_only_inside_an_episode() -> None:
    rewards = np.asarray([1.0, 1.0], dtype=np.float32)
    values = np.asarray([0.0, 0.0], dtype=np.float32)
    dones = np.asarray([1.0, 0.0], dtype=np.float32)
    advantages, returns = compute_gae(rewards, values, dones, bootstrap=10.0, gamma=1.0, gae_lambda=1.0)
    assert advantages[0] == np.float32(1.0) or advantages[0] == 1.0
    assert returns[1] > returns[0]


def test_one_mappo_update_changes_the_actor() -> None:
    torch.manual_seed(0)
    actor = Actor(4, hidden=8)
    critic = Critic(3, n_agents=2, hidden=8)
    before = [parameter.detach().clone() for parameter in actor.parameters()]
    algorithm = MAPPO(actor, critic, MAPPOConfig(epochs=2, minibatch_size=8, hidden_size=8), seed=0)
    steps, agents, features = 6, 2, 4
    algorithm.update(
        torch.randn(steps, agents, features),
        torch.randint(0, 5, (steps, agents)),
        torch.zeros(steps, agents),
        torch.randn(steps, agents),
        torch.randn(steps, agents),
        torch.randn(steps, 3),
        torch.ones(steps, agents, 5, dtype=torch.bool),
    )
    changed = any(not torch.equal(old, parameter) for old, parameter in zip(before, actor.parameters()))
    assert changed


def test_action_mask_uses_only_the_local_observation() -> None:
    radius = 3
    side = 2 * radius + 1
    flat = np.zeros((1, 5 * side * side + 2), dtype=np.float32)
    grid = flat[0, :-2].reshape(5, side, side)
    grid[0, radius + 1, radius] = 1.0
    mask = local_action_mask(flat, grid_size=15, radius=radius)
    assert mask[0].tolist() == [True, False, False, False, True]
