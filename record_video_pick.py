import os
os.environ["MUJOCO_GL"] = "egl"  # headless off-screen rendering

import gymnasium as gym
import gymnasium_robotics
import imageio
from stable_baselines3 import SAC

gym.register_envs(gymnasium_robotics)

ENV_ID = "FetchPickAndPlace-v4"
MODEL_PATH = "runs/pick_sac_her/best_model.zip"
OUT_PATH = "videos/pick.mp4"
N_EPISODES = 8
FPS = 25

os.makedirs("videos", exist_ok=True)

env = gym.make(ENV_ID, max_episode_steps=50, render_mode="rgb_array")

# For inference we only need the policy, not the HER replay buffer.
# Override BOTH the buffer class AND its HER-specific kwargs to neutral
# defaults so SB3 builds a tiny standard buffer with no mismatched args.
from stable_baselines3.common.buffers import DictReplayBuffer
model = SAC.load(
    MODEL_PATH,
    env=env,
    custom_objects={
        "replay_buffer_class": DictReplayBuffer,
        "replay_buffer_kwargs": {},
        "buffer_size": 1,
    },
)

frames = []
successes = 0
for ep in range(N_EPISODES):
    obs, info = env.reset()
    done = False
    while not done:
    	action, _ = model.predict(obs, deterministic=True)
    	obs, reward, terminated, truncated, info = env.step(action)
    	frames.append(env.render())
    	done = terminated or truncated
    if info.get("is_success", 0.0) > 0.5:
    	successes+=1

env.close()
imageio.mimsave(OUT_PATH, frames, fps=FPS)
print (f"Saved {OUT_PATH}| {len(frames)} frames | {successes} / {N_EPISODES} episodes succeeded" )


   

