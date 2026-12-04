"""Train a PPO agent on SurferPendulum-v0, then print its average return.

Run training:
    python train_ppo.py

Watch the saved agent:
    python train_ppo.py --watch
"""

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

import surfer_env  # noqa: F401  registers SurferPendulum-v0

MODEL_PATH = Path("models/ppo_surfer")
TOTAL_TIMESTEPS = 100_000


def make_env(render_mode=None):
    env = gym.make("SurferPendulum-v0", render_mode=render_mode)
    return Monitor(env)


def train():
    env = make_env()
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        seed=42,
        verbose=1,
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    print(f"Evaluation over 10 episodes: {mean_reward:.2f} +/- {std_reward:.2f}")
    env.close()


def watch():
    model = PPO.load(MODEL_PATH)
    env = make_env(render_mode="human")
    obs, _ = env.reset(seed=0)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="Render the saved PPO agent")
    args = parser.parse_args()
    if args.watch:
        watch()
    else:
        train()
