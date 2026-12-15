# Surfer Pendulum RL

This project studies reinforcement learning on a modified `Pendulum-v1`
environment. An agent controls a surfer on a moving wave and tries to keep
the surfer upright despite sinusoidal disturbances.

The project compares three Stable-Baselines3 algorithms:

- **SAC** - Soft Actor-Critic,
- **PPO** - Proximal Policy Optimization,
- **TD3** - Twin Delayed DDPG.

Training results, models, and evaluation data are stored in the `models/`,
`logs/`, and `outputs/` directories.

## Environments

The project provides two variants of the same task.

### `SurferPendulum-v0`

Defined in `surfer_env.py`. This is the basic environment variant, used by
the older SAC script in `outputs/sac/`.

### `SurferPendulumGym-v0`

Defined in `surfer_env_gym.py`. This is a Gymnasium-style variant with
registration and a 200-step limit applied by `gymnasium.make`. It is the main
environment for the PPO and TD3 scripts and for the newer SAC script in
`SAC/`.

Both environments have:

- an action with shape `(1,)`: torque in the range `[-2.0, 2.0]`,
- an observation with shape `(5,)`:
  1. `cos(theta)`,
  2. `sin(theta)`,
  3. angular velocity,
  4. wave value,
  5. wave value change,
- a maximum of 200 steps per episode,
- Pygame rendering in `human` and `rgb_array` modes.

The reward combines angle, velocity, and torque costs. Additionally:

- approaching the upright position gives a `+0.5` bonus,
- exceeding an angle of `±90°` ends the episode and subtracts 25 points.

## Requirements

The project requires Python 3.10 or newer and the libraries from
`requirements.txt`:

```text
gymnasium>=1.0
numpy
pygame
stable-baselines3
pandas
matplotlib
```

Create an environment and install dependencies:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the Project

Run all commands below from the project root unless noted otherwise.

### Check and watch the environment

`viz.py` checks whether the environment follows the Gymnasium API and then
runs a random agent in a Pygame window:

```powershell
python viz.py
```

You can also run `surfer_env_gym.py` directly to watch random actions in the
Gymnasium variant:

```powershell
python surfer_env_gym.py
```

### SAC

The main SAC script is `SAC/train_sac.py`. Run it from the `SAC/` directory,
because model, log, and CSV paths are relative to the current directory:

```powershell
cd SAC
python train_sac.py sweep
python train_sac.py final
python train_sac.py plot
```

Modes:

- `sweep` - tests hyperparameters on `SurferPendulumGym-v0`,
- `final` - trains the best configuration on both environments
  (`SurferPendulumGym-v0` and `Pendulum-v1`) with seeds `0`, `1`, and `2`,
- `plot` - creates a learning curve and prints statistics from the CSV.

Watch a trained model:

```powershell
cd SAC
python watch_sac.py
python watch_sac.py --seed 2
python watch_sac.py --env Pendulum-v1
python watch_sac.py --model path\to\model.zip
```

By default, `watch_sac.py` uses the model
`models/final/best/<env>_s<seed>`.

### PPO

The PPO script is `outputs/ppo/train_ppo.py`:

```powershell
python outputs/ppo/train_ppo.py sweep
python outputs/ppo/train_ppo.py final
python outputs/ppo/train_ppo.py plot
python outputs/ppo/train_ppo.py watch 0
```

PPO only uses `SurferPendulumGym-v0`. The `watch` mode opens a Pygame window
and plays the model for the provided seed.

### TD3

The TD3 script is `outputs/td3/train_td3.py`:

```powershell
python outputs/td3/train_td3.py sweep
python outputs/td3/train_td3.py final
python outputs/td3/train_td3.py plot
python outputs/td3/train_td3.py watch 0
```

TD3 trains on both `SurferPendulumGym-v0` and `Pendulum-v1`.

## Hyperparameters

The scripts use the following final configurations:

| Algorithm | Main settings |
|---|---|
| SAC | `learning_rate=3e-4`, `ent_coef="auto"`, `gamma=0.9` |
| PPO | `learning_rate=1e-3`, `ent_coef=0.0`, `gamma=0.99` |
| TD3 | `learning_rate=3e-4`, `noise_sigma=0.1`, `policy_delay=2`, `gamma=0.99` |

Each final training run is repeated with seeds `0`, `1`, and `2`. Sweeps use
seeds `0` and `1` and shorter training runs.

## Evaluation Metrics

The scripts calculate results over 20 episodes using seeds starting at
`1000`. The saved CSV files contain:

- `return_` - mean episode return,
- `ep_len` - mean number of steps,
- `fall_rate` - fraction of episodes that end in a fall,
- `mean_abs_angle` - mean absolute angle.

The values are comparable across `SurferPendulum-v0`,
`SurferPendulumGym-v0`, and `Pendulum-v1`.

## Project Artifacts

```text
surfer_pendulum-rl/
├── surfer_env.py                 # SurferPendulum-v0 environment
├── surfer_env_gym.py             # SurferPendulumGym-v0 environment
├── viz.py                        # check and random agent
├── requirements.txt              # Python dependencies
├── SAC/
│   ├── train_sac.py              # SAC for Gymnasium and Pendulum-v1
│   ├── watch_sac.py              # SAC model playback
│   ├── results_final.csv         # final SAC results
│   └── results_sweep.csv         # SAC sweep results
├── outputs/
│   ├── ppo/
│   │   ├── train_ppo.py
│   │   └── outputs/              # PPO CSV files and plots
│   ├── td3/
│   │   ├── train_td3.py
│   │   └── outputs/              # TD3 CSV files and plots
│   └── sac/
│       ├── train_sac.py          # alternative SAC variant
│       └── outputs/              # SAC CSV files and plots
├── models/                       # saved models
└── logs/                         # Stable-Baselines3 evaluation data
```

The `outputs/sac/` directory contains an older or alternative SAC script that
uses `SurferPendulum-v0` and saves results in `outputs/sac/outputs/`. The
main SAC script in `SAC/` uses `SurferPendulumGym-v0`.

## Key Observations

The saved CSV files show that:

- SAC keeps the surfer alive for 200 steps in the available
  `SurferPendulum-v0` results,
- PPO achieves good results on `SurferPendulumGym-v0`, but one seed can end
  an episode with a fall,
- TD3 performs well on the surfer task and keeps a zero fall rate in the
  saved final results,
- SAC and TD3 are also evaluated on standard `Pendulum-v1` to compare their
  behavior with the baseline environment.

Exact per-seed values are available in the CSV files, and learning curves are
stored in the `SAC/` and `outputs/` directories.
