import os
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

gym.register_envs(gymnasium_robotics)

ENV_ID = "FetchReach-v4"
LOG_DIR = "runs/reach_sac_her"
os.makedirs(LOG_DIR, exist_ok=True)

def make_env():
    return Monitor(gym.make(ENV_ID, max_episode_steps=50))

train_env = make_env()
eval_env = make_env()

model = SAC(
    "MultiInputPolicy",
    train_env,
    replay_buffer_class=HerReplayBuffer,
    replay_buffer_kwargs=dict(
        n_sampled_goal=4,
        goal_selection_strategy="future",
    ),
    verbose=1,
    buffer_size=1_000_000,
    learning_rate=1e-3,
    gamma=0.95,
    batch_size=256,
    tau=0.05,
    policy_kwargs=dict(net_arch=[256, 256, 256]),
    learning_starts=1000,
    device="cpu",
    tensorboard_log=LOG_DIR,
    seed=42,
)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=LOG_DIR,
    log_path=LOG_DIR,
    eval_freq=2000,
    n_eval_episodes=20,
    deterministic=True,
    render=False,
)

model.learn(total_timesteps=25_000, callback=eval_callback, progress_bar=True)
model.save(os.path.join(LOG_DIR, "final_model"))
train_env.close()
eval_env.close()
print("Done. Best model saved to", LOG_DIR)
