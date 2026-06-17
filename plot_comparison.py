import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = {
    "SAC + HER": ("runs/pick_sac_her/evaluations.npz", "#1f77b4"),
    "SAC (no HER)": ("runs/pick_sac_nohher/evaluations.npz", "#d62728"),
}

plt.figure(figsize=(8, 5))
for label, (path, color) in runs.items():
    data = np.load(path)
    timesteps = data["timesteps"]
    success = data["successes"].mean(axis=1) * 100
    plt.plot(timesteps, success, label=label, color=color, linewidth=2)

plt.xlabel("Timesteps")
plt.ylabel("Evaluation success rate (%)")
plt.title("FetchPickAndPlace: HER vs no-HER (SAC)")
plt.ylim(-5, 105)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("assets/her_ablation.png", dpi=130)
print("Saved assets/her_ablation.png")

for label, (path, _) in runs.items():
    data = np.load(path)
    s = data["successes"].mean(axis=1)
    print(f"{label}: final {s[-1]*100:.1f}% | best {s.max()*100:.1f}%")
