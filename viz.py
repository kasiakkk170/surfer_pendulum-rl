import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from surfer_env import SurferPendulumEnv

#verifies the SurferPendulumEnv environment using the check_env function from gymnasium.utils.env_checker. It creates an instance of the environment and checks if it adheres to the Gymnasium API, printing a success message if the check passes.
def verify_env():
    env = SurferPendulumEnv()
    check_env(env, warn=True)
    print("check_env was a success.")

#watches a random agent interacting with the SurferPendulumEnv environment for a specified number of steps. It initializes the environment in human render mode, resets it, and then repeatedly samples random actions from the action space, stepping through the environment and rendering the results. If the episode terminates or is truncated, it resets the environment. Finally, it closes the environment after completing the specified number of steps.
def watch_random_agent(steps: int = 300):
    env = SurferPendulumEnv(render_mode="human")
    obs, _ = env.reset(seed=42)

    for _ in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()

    env.close()

gym.register(
    id="SurferPendulum-v0",
    entry_point="surfer_env:SurferPendulumEnv",
)
if __name__ == "__main__":
    verify_env()
    watch_random_agent()
