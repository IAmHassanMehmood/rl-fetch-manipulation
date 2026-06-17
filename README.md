# RL Manipulation in MuJoCo: FetchReach & FetchPickAndPlace

Training robotic arm manipulation policies from scratch with deep reinforcement
learning — **Soft Actor-Critic (SAC) + Hindsight Experience Replay (HER)** — in
MuJoCo via Gymnasium-Robotics, trained and deployed end-to-end on a headless Linux server.

Both policies reach **100% evaluation success rate**. Trained models are published
on the [Hugging Face Hub](https://huggingface.co/hhmm1122); full training, evaluation,
and headless video-recording code is in this repo.

## Results

| Task | Algorithm | Eval success rate | Timesteps | Train time (CPU) | Model |
|------|-----------|-------------------|-----------|------------------|-------|
| FetchReach-v4 | SAC + HER | **100%** | 25k | ~4 min | [HF Hub](https://huggingface.co/hhmm1122/fetch-reach-sac-her) |
| FetchPickAndPlace-v4 | SAC + HER | **100%** | 1.5M | ~10.5 h | [HF Hub](https://huggingface.co/hhmm1122/fetch-pickandplace-sac-her) |

### FetchPickAndPlace — grasp & place
![FetchPickAndPlace policy](assets/pick.gif)

### FetchReach — goal reaching
![FetchReach policy](assets/reach.gif)

## Approach

The Fetch tasks use **sparse rewards** (−1 per step until the goal is reached),
which is hard for standard RL because most episodes return no learning signal.
**Hindsight Experience Replay** solves this by relabeling failed episodes as if the
achieved final state had been the goal — turning every rollout into useful
experience. Paired with **SAC**, an off-policy maximum-entropy actor-critic, this
learns robust manipulation from scratch.

PickAndPlace requires discovering a multi-stage behavior — approach, grasp, lift,
place — entirely from sparse reward. Success emerges suddenly once the value
function learns that closing the gripper matters.

## Ablation: why HER matters

To verify HER is the key ingredient, I retrained the identical SAC agent on
FetchPickAndPlace with **HER disabled** — same network, same 1.5M timesteps,
only the hindsight relabeling removed.

| Variant | Best eval success | Final eval success |
|---------|-------------------|--------------------|
| SAC + HER | **100%** | **100%** |
| SAC (no HER) | 13% | 7% |

![HER ablation](assets/her_ablation.png)

Without hindsight relabeling the agent almost never sees a successful episode
under sparse reward, so it fails to learn the grasp-and-place behavior. HER
turns every rollout into usable experience — the difference between solving the
task and not.

## Reproduce

```bash
python train_reach.py        # FetchReach
python train_pick.py         # FetchPickAndPlace
python record_video_pick.py  #  render to Video ( mp4)
```

Key configuration (PickAndPlace): SAC + HER (`n_sampled_goal=4`,
`goal_selection_strategy="future"`), MLP `[512, 512, 512]`, batch 512, lr 1e-3,
gamma 0.95, 1.5M timesteps. Headless rendering via `MUJOCO_GL=egl`.

## Stack

Stable-Baselines3 2.8.0 · Gymnasium 1.2.3 · Gymnasium-Robotics 1.4.2 · MuJoCo 3.9 · PyTorch (CPU)

## Author

**Hassan Mehmood** — M.Sc. student in Control, Microelectronics & Microsystems at the University of Bremen, focused on robotics and machine learning.

[LinkedIn](https://www.linkedin.com/in/hmehmood1/) · hassan2@uni-bremen.de
