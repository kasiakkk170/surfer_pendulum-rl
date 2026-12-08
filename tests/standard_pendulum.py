import gymnasium as gym


def watch_standard_pendulum(steps: int = 300):
    """Run Gymnasium's unmodified Pendulum-v1 and show its built-in view.

    Observation is [cos(theta), sin(theta), theta_dot].
    Action is one torque in [-2, 2].
    The episode ends only at the 200-step time limit. There is no fall.
    """
    env = gym.make("Pendulum-v1", render_mode="human")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    obs, _ = env.reset(seed=42)
    total_reward = 0.0

    for _ in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print(f"Episode finished. Return: {total_reward:.2f}")
            obs, _ = env.reset()
            total_reward = 0.0

    env.close()


if __name__ == "__main__":
    watch_standard_pendulum()
