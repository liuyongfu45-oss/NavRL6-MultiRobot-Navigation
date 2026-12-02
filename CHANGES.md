# Implementation & Change Report

This report answers the course requirement: it states **which part of the code
implements each component**, and points to the exact locations of the **static
obstacles** and the **dynamic obstacles**. Every reference below links to a
file in this repository; line numbers refer to the current `main` branch.

- Package name: `navrl6`
- Entry point: `python -m navrl6.run` (or the installed `navrl6` command)
- Author: LIU YONGFU (20263321)

---

## 1. Code map — where each part is implemented

| Component | File | Main symbols | What was implemented |
|---|---|---|---|
| World / reward / PPO constants | [`navrl6/config.py`](navrl6/config.py) | `WORLD_SIZE`, `DT`, `MAX_STEPS`, `NUM_ROBOTS`, `RewardConfig`, `PPOConfig` | Arena size, time step, episode horizon, robot geometry, obstacle counts/radii/speed, all reward weights and PPO hyper-parameters. |
| Robot start / goal pairs | [`navrl6/scenarios.py`](navrl6/scenarios.py) | `ROBOT_STARTS`, `ROBOT_GOALS`, `SCENARIOS` | The six fixed start positions and six matching goal stars used by every scenario. |
| Obstacles | [`navrl6/obstacles.py`](navrl6/obstacles.py) | `Obstacle`, `build_obstacles` | Circular obstacles, static placement and dynamic placement (heading, speed, wall bouncing), collision test. |
| Environment | [`navrl6/environment.py`](navrl6/environment.py) | `MultiRobotNavEnv` | Gym-style `reset()` / `step()` API, 12-d observation, 2-d velocity action, robot/obstacle/wall/robot-robot collision detection, goal bookkeeping, per-step reward call. |
| Reward function | [`navrl6/reward.py`](navrl6/reward.py) | `compute_reward`, `RewardResult` | Seven reward terms (progress, goal bonus, collision, clearance, separation, time, control) with the positive/negative signs documented in the README reward table. |
| Neural network | [`navrl6/networks.py`](navrl6/networks.py) | `ActorCritic`, `build_model` | Shared actor–critic MLP: two 128-unit ReLU hidden layers, Gaussian actor head with learnable log-std, linear critic head. |
| PPO agent | [`navrl6/agent.py`](navrl6/agent.py) | `PPOAgent` | Rollout buffer, GAE advantage estimation, clipped PPO surrogate update, checkpoint save/load. |
| Training loop | [`navrl6/trainer.py`](navrl6/trainer.py) | `train` | Collects transitions from all six robots into one shared buffer, calls the PPO update each episode, records reward/reached history. |
| Evaluation & baseline | [`navrl6/evaluation.py`](navrl6/evaluation.py) | `ReactivePolicy`, `rollout`, `evaluate_scenario` | Non-RL artificial-potential-field baseline, episode rollout runner, multi-episode scenario evaluation. |
| Metrics | [`navrl6/metrics.py`](navrl6/metrics.py) | `RobotEpisode`, `ScenarioStats`, `summarize`, `spl_value`, `stats_to_csv`, `stats_to_markdown` | Success/collision rate, steps, path length, clearance, reward, SPL, Markdown/CSV export. |
| Visualisation | [`navrl6/visualization.py`](navrl6/visualization.py) | `render_frame`, `plot_trajectories`, `plot_scenario_comparison`, `plot_training_curve`, `record_video` | Arena rendering, trajectory plots, comparison charts, training curve and MP4 recording. |
| Command-line interface | [`navrl6/run.py`](navrl6/run.py) | `main`, `build_parser`, `cmd_train`, `cmd_evaluate`, `cmd_record`, `cmd_all` | `train`, `evaluate`, `record`, `all` sub-commands and their arguments. |
| Unit tests | [`tests/`](tests/) | `test_environment.py`, `test_reward.py`, `test_metrics.py`, `test_networks.py`, `test_agent.py` | 37 test cases covering shapes, scenario obstacle counts, collisions, reward signs, metrics, network forward/backward pass and agent round-trip. |

---

## 2. Where the static obstacles are defined

**Definition — [`navrl6/config.py`](navrl6/config.py)**

| Constant | Value | Meaning |
|---|---|---|
| `NUM_OBSTACLES` (`config.py:35`) | 15 | Total obstacles used by the `static` and `dynamic` scenarios. |
| `N_STATIC_MIXED` (`config.py:36`) | 8 | Static obstacles in the `mixed` scenario. |
| `STATIC_RADIUS` (`config.py:38`) | `(0.70, 1.20)` m | Radius range sampled for a static disk. |
| `STATIC_COLOR` (`config.py:51`) | `#9e9e9e` grey | Rendering colour of static disks. |

**Construction — [`navrl6/obstacles.py`](navrl6/obstacles.py)**

* Scenario composition (`build_obstacles`, lines 102–107):
  * `static` → `n_static = 15, n_dynamic = 0`;
  * `dynamic` → `n_static = 0, n_dynamic = 15`;
  * `mixed` → `n_static = 8, n_dynamic = 7`.
* Static disks are placed by `_place("static", config.STATIC_RADIUS)`
  (`obstacles.py:125–126`). A static `Obstacle` is created with
  `velocity = None` (`obstacles.py:119, 123`), so `Obstacle.update()`
  leaves it untouched (`obstacles.py:50–51`).
* Placement is random within the arena but keeps a minimum separation from
  obstacles already placed (`obstacles.py:109–117`), with a fixed seed for
  reproducibility.

**Usage in the environment — [`navrl6/environment.py`](navrl6/environment.py)**

* `MultiRobotNavEnv.__init__` builds all obstacles once via
  `build_obstacles(scenario, seed)` (`environment.py:64`).
* `env.static_obstacles()` returns the disks with `kind == "static"`
  (`environment.py:255–256`); these are the grey disks drawn in
  `visualization.py:42–43`.

---

## 3. Where the dynamic obstacles are defined

**Definition — [`navrl6/config.py`](navrl6/config.py)**

| Constant | Value | Meaning |
|---|---|---|
| `N_DYNAMIC_MIXED` (`config.py:37`) | 7 | Dynamic obstacles in the `mixed` scenario. |
| `DYNAMIC_RADIUS` (`config.py:39`) | `(0.55, 0.95)` m | Radius range sampled for a moving disk. |
| `DYNAMIC_SPEED` (`config.py:40`) | 0.90 m/s | Constant speed magnitude of every dynamic obstacle. |
| `DYNAMIC_COLOR` (`config.py:52`) | `#ff7f0e` orange | Rendering colour of moving disks. |

**Construction and motion — [`navrl6/obstacles.py`](navrl6/obstacles.py)**

* Dynamic disks are placed by `_place("dynamic", config.DYNAMIC_RADIUS)`
  (`obstacles.py:127–128`).
* A random heading is sampled on `[0, 2π)`; the velocity vector is
  `DYNAMIC_SPEED · (cos θ, sin θ)` (`obstacles.py:120–122`), and the
  `Obstacle` is tagged `kind = "dynamic"`.
* `Obstacle.update(dt, world_size)` advances the disk by `velocity · dt`
  and reflects the velocity component when the disk hits a wall
  (`obstacles.py:48–59`). This is the bouncing behaviour of the orange disks
  in the reference videos.
* `Obstacle.is_dynamic` (`obstacles.py:45–46`) distinguishes the two kinds.

**Usage in the environment — [`navrl6/environment.py`](navrl6/environment.py)**

* After the robots move, every obstacle is advanced one step in
  `env.step(...)` (`environment.py:172–173`).
* `env.dynamic_obstacles()` returns the disks with `kind == "dynamic"`
  (`environment.py:258–259`); these are the orange disks drawn in
  `visualization.py:45–46`.

---

## 4. Scenario composition at a glance

| Scenario | Static | Dynamic | Built in `build_obstacles` |
|---|---:|---:|---|
| `static` | 15 | 0 | `obstacles.py:102–103` |
| `dynamic` | 0 | 15 | `obstacles.py:104–105` |
| `mixed` | 8 | 7 | `obstacles.py:106–107` |

---

## 5. Install and run from this repository

The repository is a standard installable Python package (`pyproject.toml`).

```bash
# Option 1: clone, then install locally
git clone https://github.com/liuyongfu45-oss/NavRL6-MultiRobot-Navigation.git
cd NavRL6-MultiRobot-Navigation
pip install .

# Option 2: install straight from GitHub
pip install git+https://github.com/liuyongfu45-oss/NavRL6-MultiRobot-Navigation.git
```

After installation the `navrl6` command is available; alternatively run the
module directly from a checkout:

```bash
python -m navrl6.run evaluate --episodes 10   # evaluate the baseline policy
python -m navrl6.run train --scenario mixed --episodes 200
python -m navrl6.run record --scenario static --out videos/demo_static.mp4
python -m pytest tests/ -v                     # 37 unit tests
```

---

## 6. What was changed / added, summarized

1. **Environment** — six-robot arena with the fixed start/goal assignment,
   12-d observation, continuous 2-d velocity action, obstacle/robot/wall
   collision detection and episode bookkeeping.
2. **Obstacles** — seeded static placement, dynamic constant-velocity motion
   with wall reflection, and the static/dynamic split for the three
   scenarios.
3. **Reward** — seven-term shaped reward with explicit positive/negative
   signs and a per-step breakdown dictionary.
4. **Policy and learning** — shared PPO actor–critic MLP, GAE, clipped
   surrogate objective, separate actor/critic optimisers, checkpoint
   save/load, and a training loop that pools all six robots' transitions.
5. **Evaluation** — potential-field baseline, rollout runner, success /
   collision / steps / path length / clearance / reward / SPL metrics and
   Markdown/CSV export.
6. **Visualisation** — arena rendering, trajectory plots, comparison charts,
   training curve and MP4 recording matching the reference-video style.
7. **Tests and packaging** — 37 pytest cases; `requirements.txt` and
   `pyproject.toml` so the package can be installed straight from the
   repository.
