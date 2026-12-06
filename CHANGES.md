# Implementation & Change Report

This report answers the course requirement: it states **which part of the code
implements each component**, points to the exact lines where the **robot initial
positions** and **final goals** are set, and locates the **static obstacles**
and the **dynamic obstacles**. It also records every change made to add the
second batch of three reference videos. Every reference below links to a file
in this repository; line numbers refer to the current `main` branch.

- Package name: `navrl6`
- Entry point: `python -m navrl6.run` (or the installed `navrl6` command)
- Author: LIU YONGFU (20263321)

---

## 1. Code map — where each part is implemented

| Component | File | Main symbols | What was implemented |
|---|---|---|---|
| World / reward / PPO constants | [`navrl6/config.py`](navrl6/config.py) | `WORLD_SIZE`, `DT`, `MAX_STEPS`, `MAX_STEPS_V2`, `NUM_ROBOTS`, `RewardConfig`, `PPOConfig`, `V2_SEEDS`, `V2_BASE_SCENARIO` | Arena size, time step, episode horizons, robot geometry, obstacle counts/radii/speed, all reward weights, PPO hyper-parameters, v2 seeds and aliases. |
| Robot start / goal pairs | [`navrl6/scenarios.py`](navrl6/scenarios.py) | `ROBOT_STARTS`, `ROBOT_GOALS`, `SCENARIOS`, `SCENARIOS_V2`, `ALL_SCENARIOS` | The six fixed start positions and six matching goal stars used by every scenario; v2 alias list. |
| Obstacles | [`navrl6/obstacles.py`](navrl6/obstacles.py) | `Obstacle`, `build_obstacles` | Circular obstacles, static placement, dynamic placement (heading, speed, wall bouncing), collision test. |
| Environment | [`navrl6/environment.py`](navrl6/environment.py) | `MultiRobotNavEnv` | Gym-style `reset()` / `step()` API, 12-d observation, 2-d velocity action, robot/obstacle/wall/robot-robot collision detection, goal bookkeeping, per-step reward call, v2 seed/horizon resolution. |
| Reward function | [`navrl6/reward.py`](navrl6/reward.py) | `compute_reward`, `RewardResult` | Seven reward terms (progress, goal bonus, collision, clearance, separation, time, control) with the positive/negative signs documented in the README reward table. |
| Neural network | [`navrl6/networks.py`](navrl6/networks.py) | `ActorCritic`, `build_model` | Shared actor–critic MLP: two 128-unit ReLU hidden layers, Gaussian actor head with learnable log-std, linear critic head. |
| PPO agent | [`navrl6/agent.py`](navrl6/agent.py) | `PPOAgent` | Rollout buffer, GAE advantage estimation, clipped PPO surrogate update, checkpoint save/load. |
| Training loop | [`navrl6/trainer.py`](navrl6/trainer.py) | `train` | Collects transitions from all six robots into one shared buffer, calls the PPO update each episode, records reward/reached history. |
| Evaluation & baseline | [`navrl6/evaluation.py`](navrl6/evaluation.py) | `ReactivePolicy`, `rollout`, `evaluate_scenario` | Non-RL artificial-potential-field baseline, episode rollout runner, multi-episode scenario evaluation. |
| Metrics | [`navrl6/metrics.py`](navrl6/metrics.py) | `RobotEpisode`, `ScenarioStats`, `summarize`, `spl_value`, `stats_to_csv`, `stats_to_markdown` | Success/collision rate, steps, path length, clearance, reward, SPL, Markdown/CSV export. |
| Visualisation | [`navrl6/visualization.py`](navrl6/visualization.py) | `render_frame`, `plot_trajectories`, `plot_scenario_comparison`, `plot_training_curve`, `record_video` | Arena rendering, trajectory plots, comparison charts, training curve and MP4 recording. |
| v2 video recorder | [`navrl6/record_v2.py`](navrl6/record_v2.py) | `V2_VIDEOS`, `record_all_v2` | Records the three second-batch (`*_v2.mp4`) reference videos with their fixed seeds and 200-step horizon. |
| Command-line interface | [`navrl6/run.py`](navrl6/run.py) | `main`, `build_parser`, `cmd_train`, `cmd_evaluate`, `cmd_record`, `cmd_record_v2`, `cmd_all` | `train`, `evaluate`, `record`, `record-v2`, `all` sub-commands and their arguments. |
| Unit tests | [`tests/`](tests/) | `test_environment.py`, `test_reward.py`, `test_metrics.py`, `test_networks.py`, `test_agent.py`, `test_v2_scenarios.py` | 47 test cases covering shapes, scenario obstacle counts, collisions, reward signs, metrics, network forward/backward pass, agent round-trip, and the v2 aliases/seeds/horizon. |

---

## 2. Where the robot initial positions and final goals are set

All six start positions and goals are fixed constants in
[`navrl6/scenarios.py`](navrl6/scenarios.py); they are identical for the
original and the v2 batches.

### Initial positions — `ROBOT_STARTS`

* Array declaration: **`scenarios.py:20–30`**.
* Per-robot coordinates: **`scenarios.py:22–27`**

| Robot | Colour | Start (m) | Code line |
|---|---|---|---|
| 1 | blue | (12.5, 0.5) | `scenarios.py:22` |
| 2 | red | (7.2, 10.2) | `scenarios.py:23` |
| 3 | green | (-7.8, 11.4) | `scenarios.py:24` |
| 4 | purple | (-13.2, 0.6) | `scenarios.py:25` |
| 5 | cyan | (9.8, 5.2) | `scenarios.py:26` |
| 6 | pink | (6.8, -11.1) | `scenarios.py:27` |

The array is copied into the arena in
`MultiRobotNavEnv.__init__` ([`environment.py:73`](navrl6/environment.py))
and again on every `reset()` ([`environment.py:124`](navrl6/environment.py)).

### Final goals — `ROBOT_GOALS`

* Array declaration: **`scenarios.py:32–42`**.
* Per-robot coordinates: **`scenarios.py:34–39`**

| Robot | Colour | Goal (m) | Code line |
|---|---|---|---|
| 1 | blue | (-7.2, 8.6) | `scenarios.py:34` |
| 2 | red | (-10.5, -2.1) | `scenarios.py:35` |
| 3 | green | (-2.8, -10.2) | `scenarios.py:36` |
| 4 | purple | (7.8, -6.6) | `scenarios.py:37` |
| 5 | cyan | (-6.8, -10.6) | `scenarios.py:38` |
| 6 | pink | (1.8, 10.5) | `scenarios.py:39` |

The goals are loaded in `environment.py:74`; goal reaching is tested against
`config.GOAL_RADIUS` in `environment.py:197`.

---

## 3. Where the static obstacles are defined

**Definition — [`navrl6/config.py`](navrl6/config.py)**

| Constant | Value | Line | Meaning |
|---|---|---:|---|
| `NUM_OBSTACLES` | 15 | `config.py:36` | Total obstacles used by the `static` and `dynamic` scenarios. |
| `N_STATIC_MIXED` | 8 | `config.py:37` | Static obstacles in the `mixed` scenario. |
| `STATIC_RADIUS` | `(0.70, 1.20)` m | `config.py:39` | Radius range sampled for a static disk. |
| `STATIC_COLOR` | `#9e9e9e` grey | `config.py:52` | Rendering colour of static disks. |

**Construction — [`navrl6/obstacles.py`](navrl6/obstacles.py)**

* Scenario composition (`build_obstacles`, `obstacles.py:103–108`):
  * `static` → `n_static = 15, n_dynamic = 0` (`obstacles.py:103–104`);
  * `dynamic` → `n_static = 0, n_dynamic = 15` (`obstacles.py:105–106`);
  * `mixed` → `n_static = 8, n_dynamic = 7` (`obstacles.py:107–108`).
* Static disks are placed by `_place("static", config.STATIC_RADIUS)`
  (`obstacles.py:126–127`). A static `Obstacle` is created with
  `velocity = None` (`obstacles.py:120, 124`), so `Obstacle.update()`
  leaves it untouched (`obstacles.py:50–51`).
* Placement is random within the arena but keeps a minimum separation from
  obstacles already placed (`obstacles.py:110–118`), with a fixed seed for
  reproducibility.

**Usage in the environment — [`navrl6/environment.py`](navrl6/environment.py)**

* `MultiRobotNavEnv.__init__` builds all obstacles once via
  `build_obstacles(...)` (`environment.py:76`); `reset()` rebuilds them at
  `environment.py:126`.
* `env.static_obstacles()` returns the disks with `kind == "static"`
  (`environment.py:267–268`); these are the grey disks drawn in
  `visualization.py:42–43`.

---

## 4. Where the dynamic obstacles are defined

**Definition — [`navrl6/config.py`](navrl6/config.py)**

| Constant | Value | Line | Meaning |
|---|---|---:|---|
| `N_DYNAMIC_MIXED` | 7 | `config.py:38` | Dynamic obstacles in the `mixed` scenario. |
| `DYNAMIC_RADIUS` | `(0.55, 0.95)` m | `config.py:40` | Radius range sampled for a moving disk. |
| `DYNAMIC_SPEED` | 0.90 m/s | `config.py:41` | Constant speed magnitude of every dynamic obstacle. |
| `DYNAMIC_COLOR` | `#ff7f0e` orange | `config.py:53` | Rendering colour of moving disks. |

**Construction and motion — [`navrl6/obstacles.py`](navrl6/obstacles.py)**

* Dynamic disks are placed by `_place("dynamic", config.DYNAMIC_RADIUS)`
  (`obstacles.py:128–129`).
* A random heading is sampled on `[0, 2π)`; the velocity vector is
  `DYNAMIC_SPEED · (cos θ, sin θ)` (`obstacles.py:121–123`), and the
  `Obstacle` is tagged `kind = "dynamic"`.
* `Obstacle.update(dt, world_size)` advances the disk by `velocity · dt`
  and reflects the velocity component when the disk hits a wall
  (`obstacles.py:48–59`). This is the bouncing behaviour of the orange disks
  in the reference videos.
* `Obstacle.is_dynamic` (`obstacles.py:45–46`) distinguishes the two kinds.

**Usage in the environment — [`navrl6/environment.py`](navrl6/environment.py)**

* After the robots move, every obstacle is advanced one step in
  `env.step(...)` (`environment.py:184–185`).
* `env.dynamic_obstacles()` returns the disks with `kind == "dynamic"`
  (`environment.py:270–271`); these are the orange disks drawn in
  `visualization.py:45–46`.

---

## 5. Scenario composition at a glance

| Scenario | Static | Dynamic | Built in `build_obstacles` |
|---|---:|---:|---|
| `static` | 15 | 0 | `obstacles.py:103–104` |
| `dynamic` | 0 | 15 | `obstacles.py:105–106` |
| `mixed` | 8 | 7 | `obstacles.py:107–108` |

The v2 aliases (`static_v2`, `dynamic_v2`, `mixed_v2`) map onto these same
base scenarios; they do not introduce a new obstacle class.

---

## 6. Install and run from this repository

The repository is a standard installable Python package (`pyproject.toml`).

```bash
# Option 1: clone, then install locally
git clone https://github.com/liuyongfu45-oss/NavRL6-MultiRobot-Navigation.git
cd NavRL6-MultiRobot-Navigation
pip install .

# Option 2: install straight from GitHub
pip install git+https://github.com/liuyongfu45-oss/NavRL6-MultiRobot-Navigation.git

# Option 3: without installing, only sync the dependencies
pip install -r requirements.txt
```

After installation the `navrl6` command is available; alternatively run the
module directly from a checkout:

```bash
python -m navrl6.run evaluate --episodes 10   # evaluate the baseline policy
python -m navrl6.run train --scenario mixed --episodes 200
python -m navrl6.run record --scenario static --out videos/demo_static.mp4
python -m navrl6.run record-v2 --out videos   # record the three v2 videos
python -m pytest tests/ -v                     # 47 unit tests
```

---

## 7. Second batch (v2) — what was added and where

The three additional videos are committed under `videos/`:

| Video | Alias | Base scenario | Seed | Horizon |
|---|---|---|---:|---:|
| `videos/NavRL6_S1_Static_v2.mp4` | `static_v2` | `static` | 15 | 200 steps |
| `videos/NavRL6_S2_Dynamic_v2.mp4` | `dynamic_v2` | `dynamic` | 31 | 200 steps |
| `videos/NavRL6_S3_Mixed_v2.mp4` | `mixed_v2` | `mixed` | 20 | 200 steps |

The v2 work is **additive**: the original three scenarios, videos, reward,
network and evaluation pipeline are unchanged. The changes are:

### 7.1 Configuration — `navrl6/config.py`

* `MAX_STEPS_V2` (`config.py:22`) — 200-step horizon for the v2 batch.
* `V2_SCENARIOS` (`config.py:67`) — the three v2 alias names.
* `V2_BASE_SCENARIO` (`config.py:69–73`) — alias → base scenario mapping.
* `V2_SEEDS` (`config.py:77–81`) — fixed seeds recovered from the video first
  frames: `static=15`, `dynamic=31`, `mixed=20`.
* `V2_VIDEO_FILES` (`config.py:84–88`) — output MP4 file names.
* `base_scenario()` (`config.py:91–93`) and `is_v2()` (`config.py:96–98`) —
  alias helpers.

### 7.2 Scenario registry — `navrl6/scenarios.py`

* `SCENARIOS_V2` (`scenarios.py:49`) and `ALL_SCENARIOS` (`scenarios.py:51`)
  so the environment and CLI accept the v2 aliases.

### 7.3 Environment — `navrl6/environment.py`

* Alias validation against `ALL_SCENARIOS` (`environment.py:54–55`).
* Base scenario and variant resolution (`environment.py:58–59`).
* Default seed resolution: v2 uses `V2_SEEDS[base]`, the original batch keeps
  seed 0 (`environment.py:63–65`).
* Horizon resolution: v2 uses `MAX_STEPS_V2`, the original batch uses
  `MAX_STEPS` (`environment.py:67–69`).
* Episode termination and time-left observation use `self.horizon`
  (`environment.py:236`, `environment.py:249`) instead of a hard-coded limit.

### 7.4 Obstacle normalisation — `navrl6/obstacles.py`

* `build_obstacles` strips the `_v2` alias before validating the scenario
  (`obstacles.py:96`), so the same seeded layout builder serves both batches.

### 7.5 Video recorder — `navrl6/record_v2.py`

* `V2_VIDEOS` (`record_v2.py:31–35`) pairs each v2 alias with its MP4 name.
* `record_all_v2()` (`record_v2.py:38–72`) builds one environment per alias
  and records all three videos deterministically; the default controller is
  the same `ReactivePolicy` interface used for the first batch.

### 7.6 CLI — `navrl6/run.py`

* Imports `record_all_v2` (`run.py:38`) and `ALL_SCENARIOS` (`run.py:39`).
* `cmd_record_v2` (`run.py:107–110`) calls the v2 recorder.
* `record` accepts every alias (`run.py:139–144`, scenario choices at
  `run.py:140`); the `record-v2` sub-command is defined at
  `run.py:146–151`.

### 7.7 Tests — `tests/test_v2_scenarios.py`

Ten tests cover: alias → base mapping and obstacle counts, the 200-step
horizon, fixed v2 seeds, explicit-seed override, reproducible layouts,
reset preserving horizon/seed, the three video file names, and rejection of
unknown scenarios.

### 7.8 Reproducing the v2 videos

```bash
# Record all three v2 reference videos into videos/
python -m navrl6.run record-v2 --out videos

# Or record one alias individually
python -m navrl6.run record --scenario static_v2 --out videos/NavRL6_S1_Static_v2.mp4
python -m navrl6.run record --scenario dynamic_v2 --out videos/NavRL6_S2_Dynamic_v2.mp4
python -m navrl6.run record --scenario mixed_v2 --out videos/NavRL6_S3_Mixed_v2.mp4
```

---

## 8. What was changed / added, summarized

1. **Environment** — six-robot arena with the fixed start/goal assignment,
   12-d observation, continuous 2-d velocity action, obstacle/robot/wall
   collision detection and episode bookkeeping.
2. **Obstacles** — seeded static placement, dynamic constant-velocity motion
   with wall reflection, and the static/dynamic split for the scenarios.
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
7. **Second video batch (v2)** — three additional reference videos plus the
   additive alias, seed, horizon, recorder, CLI sub-command and test coverage
   described in Section 7. The original three scenarios and videos are
   unchanged.
8. **Tests and packaging** — 47 pytest cases; `requirements.txt` and
   `pyproject.toml` so the package can be installed straight from the
   repository.
