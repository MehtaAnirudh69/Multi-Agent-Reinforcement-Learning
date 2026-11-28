# ROSE-MARL

Reduced-Order State Estimation for Partially Observable Multi-Agent Reinforcement Learning.

**Status: the environment, the four estimators, MAPPO and the evaluation table are implemented. At 0% observation loss the learned policies now reach the targets on many held-out episodes. They do not match the full-map shortest path, and high observation loss still causes collisions. The numbers below are from `results/summary.csv`, not from a hand-written example.**

## Problem

Several agents have to finish a shared task, but each agent can see only a small part of the world. The research question is:

> Can multiple agents make effective cooperative decisions using compact, history-based estimated states when their observations of the environment are incomplete?

The project will compare four actor inputs under the same environment, reward and training budget:

1. Raw local observations.
2. PCA-reduced observations.
3. Autoencoder latents.
4. GRU latents estimated from observation and action history.

The comparison has been run. It does not show that the GRU estimator is better than the baselines. See the results section.

## What Phase 1 actually does

Phase 1 is the simulator the rest of the project will learn in.

- A square grid, **15 × 15** in the default configuration.
- **Three agents**, A, B and C, starting on the top row.
- **Twenty obstacles**, sampled so that every agent and every target remains in one connected free region.
- **Three targets** on the bottom row. The team succeeds when every target has been occupied.
- Discrete actions: `0` stay, `1` up, `2` down, `3` left, `4` right.
- `reset()` and `step(actions)` with reproducible seeds.
- A local observation window for each agent, with an explicit visibility mask.
- A separate global state that actors are not given.
- Reward terms computed inside the environment.
- A matplotlib figure and a text map so the world can be inspected.

The motion in the figure is a **shortest-path demonstrator**. It is allowed to read the global map so the picture is easy to explain. It does not learn, and later policies will not be given that map.

## Architecture

```mermaid
flowchart LR
    subgraph simulator [Simulator - Phase 1]
        Map[Global state]
        Step[Transition and collisions]
        Reward[Reward function]
        Obs[Local observations]
    end
    subgraph later [Not implemented yet]
        Est[PCA / Autoencoder / GRU]
        Actor[Decentralized actors]
        Critic[Centralized critic]
    end
    Map --> Step --> Reward
    Map --> Obs
    Obs --> Est --> Actor --> Step
    Map --> Critic
```

Centralized training with decentralized execution will mean:

- During execution, each actor receives only that agent's local information or a latent computed from it.
- During training, the critic may read `get_global_state()` or `get_global_feature_vector()`.
- The GRU decoder, when it exists, may be trained against hidden features, but its targets will be limited to quantities that observation history can actually support. It will not be described as reconstructing an arbitrary hidden map.

There is **no inter-agent communication channel** in this design. Later reports will not claim communication savings.

## Phase 1 design choices

These are deliberate changes from a literal first draft of the environment.

1. **Connected maps.** Obstacle fields that wall off a target are rejected and resampled. An impossible map cannot measure a policy.
2. **Solid agents.** A move into a cell that is occupied at the start of the step is a collision, so agents cannot swap through each other. Two agents that select the same free cell both stay and both receive the collision penalty.
3. **Boundary is not an obstacle.** Leaving the grid is an invalid move: the agent stays and no obstacle penalty is applied.
4. **Symmetric progress reward.** Moving one cell closer to the nearest still-open target gives `+5`. Moving one cell farther gives `-5`. A bonus that only pays for getting closer can be farmed by stepping back and forth. The timestep penalty is `-1`, so a back-and-forth cycle is negative.
5. **Team bonus is visible to every agent.** On the transition that completes the last target, each agent receives `+50` as well as any personal target bonus. `info["shared_bonus"]` stores that `50` once. Summing the three individual rewards therefore counts the shared bonus three times; that is intentional and must be stated when results are reported.
6. **Visibility mask from the start.** Unseen cells and seen empty cells are different. Stochastic dropout at 0%, 20%, 40% and 60% is Phase 2 and is not applied yet.
7. **Train and evaluation seeds are already listed** in `configs/config.yaml`. Estimators will be fit only on training seeds.

## Reward on a successful last step

With the default weights, an agent that steps onto a target from one cell away, on the transition that finishes the whole team task, receives:

| Term | Value |
| --- | ---: |
| Progress of 1 cell | +5 |
| Target reached | +100 |
| Team completion | +50 |
| Timestep | -1 |
| **Total** | **154** |

Changing the weights in `configs/config.yaml` changes this number. It is a hyperparameter, not a finding.

## Observation vector

Default radius `3` gives a `7 × 7` window and five channels:

1. obstacle
2. incomplete target
3. teammate
4. self
5. visible

The flat actor vector appends the agent's own normalized `(row, column)`. Its length is `5 × 7 × 7 + 2 = 247`. The critic vector for the default map is longer because it contains the full obstacle and target fields. Local feature size and global feature size are both reported in `info`.

## Project layout

| Path | Phase 1 contents |
| --- | --- |
| `environment/` | Grid, global state, layout, observations, rewards, visualiser |
| `agents/agent.py` | Names and colours only. No policy |
| `configs/config.yaml` | Environment settings and reserved hyperparameters |
| `tests/test_environment.py` | Transitions, collisions, rewards, termination, observations |
| `estimation/`, `marl/`, `training/`, `evaluation/` | Package markers only |
| `dashboard/app.py` | Live grid. Shortest-path demo and random actions. No trained policy yet |
| `checkpoints/`, `datasets/`, `results/` | Output folders |

## Installation

From VS Code, open a PowerShell terminal. These commands create the virtual environment, install dependencies, run the tests, and write the figure.

```powershell
cd d:\Major_Project\ROSE-MARL
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m environment.visualize
```

If PowerShell allows activation, `.\.venv\Scripts\Activate.ps1` also works. After activation the `python` command is the virtual environment.

Open the generated figure:

`d:\Major_Project\ROSE-MARL\results\phase1_rollout.png`

The terminal also prints two text maps. `A`, `B` and `C` are the agents, `T` is a target, and `#` is an obstacle.

Optional arguments:

```powershell
.\.venv\Scripts\python.exe -m environment.visualize --seed 42 --frames 4 --stride 8
```

Launch the live dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open http://localhost:8501 and press **Run to goal**. The agents move by calling the environment `step`. The default controller can see the whole map; it is a demonstration, not a trained policy.

## Use the environment from Python

```python
from environment import GridWorld

env = GridWorld.from_yaml()
observations, info = env.reset(seed=42)
print(env.render_ascii())

# One joint action: A down, B down, C stay.
observations, rewards, done, info = env.step([2, 2, 0])
print(rewards)
print(info["success"], info["truncated"])
```

`observations[i].flat` is agent `i`'s vector. `env.get_global_state()` is the full map. Do not feed the global state to a decentralized actor.

## Tests

`tests/test_environment.py` checks:

- default 15 × 15 map, 3 agents, 20 obstacles, 3 targets
- seed reproducibility
- stay, up, down, left, right, and the map boundary
- obstacle collisions and the −20 penalty
- occupied-cell collisions, swaps, and two agents choosing one cell
- success termination and the documented +154 reward
- truncation at `max_steps` without calling it success
- rejected invalid actions
- local windows, the visibility mask, and hidden distant obstacles
- a random rollout that never overlaps agents or enters an obstacle
- writing the rollout figure

## Train and evaluate

From `d:\Major_Project\ROSE-MARL`:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

`train.py` fits PCA, the autoencoder and the GRU on seeds 0, 1 and 2, then trains MAPPO on seeds 10, 11 and 12. Evaluation uses seeds 100, 101 and 102 only. Checkpoints already produced by that command are reused if you run it again.

The training budget in `configs/config.yaml` is 60 PPO updates, a rollout of 256 steps, 4 epochs, hidden size 128, and episodes capped at 80 steps. Deleting `checkpoints/mappo` and running `train.py` again repeats that run.

On the dashboard, choose **Trained MAPPO**, a policy, a training seed and an observation-loss level, then press **Run episode**. **Shortest path** still uses the full map. It solves every map. A trained policy uses only its own dropped window.

## Results

Protocol, all learned rows:

- Estimators see a 50/50 mix of random actions and the shortest-path demonstrator. The demonstrator is not a reward label.
- PCA is fit on clean training windows. The autoencoder and GRU are trained to predict the pre-dropout local window. The GRU also has a masked binary cross-entropy head for targets inside the visibility radius.
- MAPPO freezes the estimator. The actor receives either the 247-dimensional local vector or a 16-dimensional latent, plus a one-hot of its own previous action. The critic sees the global feature vector only during the update.
- Each agent has its own advantage, computed from its own environment reward. `reward_scale` is 0.1 and is applied only before GAE. Tables below use the original unscaled sum of the three agents' rewards. The environment reward weights are unchanged.
- Before the action is chosen, moves off the grid and moves into an obstacle or teammate that is present in that agent's received window are masked. Cells removed by observation loss stay legal, because the agent did not see them.
- Actor and critic are updated together for 4 epochs on each rollout. The entropy coefficient anneals from 0.01 to 0.001.
- Evaluation actions are greedy. There is no message passing between agents.
- Each learned cell is the mean across seeds 10, 11 and 12. Each seed is scored on 9 held-out episodes. Random and shortest-path rows are one evaluation, so they have no training-seed standard deviation.
- An earlier 20-update run did not reach the targets. Those files are in `results/archive_first_run`. The table below is the 60-update run only.

Episode return at 0% and 60% observation loss:

| Method | Learned | Return at 0% | Success at 0% | Return at 60% | Success at 60% |
| --- | --- | ---: | ---: | ---: | ---: |
| Shortest path | No, sees the full map | 614 | 1.00 | 621 | 1.00 |
| Random actions | No | -590 | 0.00 | -527 | 0.00 |
| Raw local MAPPO | Yes | 389 ± 1 | 0.556 ± 0.000 | -1042 ± 452 | 0.222 ± 0.192 |
| PCA + MAPPO | Yes | 258 ± 81 | 0.333 ± 0.111 | -1789 ± 252 | 0.00 |
| Autoencoder + MAPPO | Yes | 337 ± 124 | 0.444 ± 0.294 | -1236 ± 962 | 0.222 ± 0.294 |
| GRU + MAPPO | Yes | 347 ± 125 | 0.481 ± 0.257 | -2118 ± 65 | 0.00 |

The full grid, including 20% and 40% loss, episode length, collision rate, estimation error and encoder latency, is in `results/summary.csv`. Plots are `results/return_comparison.png`, `results/success_comparison.png`, `results/estimation_error.png` and `results/training_curves.png`.

What these numbers support:

- The task is solvable when the controller may read the global map. The shortest-path demonstrator finishes every evaluation episode in about 17 steps and scores about +614.
- Uniform random actions never finish. They hit the 80-step limit, with a collision rate near 0.24. The collision rate counts obstacle hits and agent hits per step, so it can exceed 1 when several agents collide on the same step.
- At 0% observation loss the learned greedy policies finish many held-out episodes and their collision rate is 0, except the autoencoder at 0.007. Raw local MAPPO is the strongest of the four on this split: return 389 and success 0.556. Training episode return for that policy moves from about -194 on the first update to about +526 on update 59.
- The environment rewards were not the failure mode. A shared team advantage and a critic that barely trained were. Giving each agent its own advantage, and refusing actions that its own window already shows are illegal, is what makes the 0% policies reach targets. The +100, ±5, -20, -15, -1 and +50 weights are the same as before.
- Observation loss removes that protection. At 60% loss, PCA and GRU success are 0 and the learned collision rates are about 1.1 to 1.5. Raw and the autoencoder still finish about 22% of episodes, with a largely negative return because the misses are long and collide. That is not evidence that the GRU is the better controller.
- Clean-window error at 0% loss is 0.014 for PCA, 0.034 for the autoencoder and 0.149 for the GRU. At 60% loss it is 0.072, 0.038 and 0.188. The raw row's error is the dropout itself (0 at 0%, 0.100 at 60%) because that encoder has no decoder. Lower reconstruction error did not produce a higher episode return in this run. PCA's success is highest at 20% loss (0.630) while its return there is still negative (-89), because collisions dominate the score.

## Limitations

- Learned success at 0% loss is about one half, not every episode. The full-map shortest path still finishes all of them.
- At 40% and 60% observation loss the agents again walk into obstacles they can no longer see. The mask does not fill in missing cells.
- Estimators are frozen. They are not fine-tuned by the policy gradient.
- The GRU reconstruction error is still higher than the autoencoder's.
- Agents do not communicate. A report should not claim a communication saving.
- On the dashboard, trained MAPPO at 0% loss reaches the targets on a lot of maps and misses others. Use **Shortest path** when the demonstration has to succeed on a chosen seed.

## Questions you should be ready to answer

**Why can the agents not see the whole grid?** Each actor receives a radius-3 window. Cells outside it, and cells removed by observation loss, have `visible = 0`. The global state is reserved for the simulator and the critic.

**What does the 16-dimensional vector mean?** It is the PCA projection, the autoencoder bottleneck, or the GRU's latent projection. It is the actor input. The decoder is used only to measure estimation error.

**Did the GRU win?** No. At 0% loss its greedy success is 0.481, below the raw policy's 0.556. At 60% loss its success is 0.

**How do you know the optimizer ran?** `results/training_curves.csv` records the policy loss, value loss and entropy at every update, and the training return changes across updates.

**Why is the shortest-path score so much higher?** That controller searches the full map. It is an upper reference for the environment, not a fair partial-observability method.
