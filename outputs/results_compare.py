"""Makes sweep_comparison.png and final_comparison.png (vertical layout).

Put these CSV files in one folder:
    results_sweep.csv  results_ppo_sweep.csv  results_td3_sweep.csv
    results_final.csv  results_td3_final.csv
    results_ppo_final.csv  results_ppo_final_lr3e-4.csv

Run from that folder:      python make_figs.py
Or point it at the folder: python make_figs.py path/to/csvs
Needs: pip install pandas matplotlib
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"SAC": "#1f77b4", "PPO": "#2ca02c", "TD3": "#ff7f0e"}


def read(name):
    return pd.read_csv(DATA / name)


# ---------- Figure 1: hyperparameter sweeps (stacked vertically) ----------
sweeps = {
    "SAC": read("results_sweep.csv"),
    "PPO": read("results_ppo_sweep.csv"),
    "TD3": read("results_td3_sweep.csv"),
}
fig, axes = plt.subplots(
    3, 1, figsize=(7.5, 10), sharex=True,
    gridspec_kw={"height_ratios": [6, 6, 3]},
)
for ax, (alg, df) in zip(axes, sweeps.items()):
    g = df.groupby("config")["return_"].agg(["mean", "std"]).sort_values("mean")
    labels = [c.replace(" (default)", "*") for c in g.index]
    ax.barh(labels, g["mean"], xerr=g["std"], color=COLORS[alg], alpha=0.85, capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(alg, loc="left", fontweight="bold")
axes[-1].set_xlabel("mean eval return (2 seeds, 20k steps)")
axes[-1].set_xlim(-60, 115)
fig.suptitle("Hyperparameter sweep on the Surfer environment (* = default setting)", y=0.995)
fig.tight_layout()
fig.savefig("sweep_comparison.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: final comparison (stacked vertically) ----------
sac = read("results_final.csv")
td3 = read("results_td3_final.csv")
ppo = read("results_ppo_final.csv")
ppo_default_lr = read("results_ppo_final_lr3e-4.csv")

surfer_runs = {
    "SAC": sac[sac.env == "SurferPendulum-v0"],
    "TD3": td3[td3.env == "SurferPendulumGym-v0"],
    "PPO": ppo,
}
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 10))

# top: return on Surfer
for i, alg in enumerate(["SAC", "TD3", "PPO"]):
    r = surfer_runs[alg]["return_"]
    top.bar(i, r.mean(), yerr=r.std(), color=COLORS[alg], alpha=0.85, capsize=5)
    top.scatter([i] * len(r), r, color="k", s=18, zorder=3)
top.axhline(-35, color="0.4", ls="--")
top.text(2.45, -30, "random ≈ -35", ha="right", color="0.3", fontsize=10)
top.set_xticks(range(3))
top.set_xticklabels(["SAC", "TD3", "PPO"])
top.set_ylabel("eval return")
top.set_title("Final return on Surfer (3 seeds, dots = seeds)")

# bottom: angle error, Surfer vs Pendulum-v1
algs = [
    ("SAC", sac, "SurferPendulum-v0"),
    ("TD3", td3, "SurferPendulumGym-v0"),
    ("PPO*", ppo_default_lr, "SurferPendulumGym-v0"),
]
w = 0.38
for i, (name, df, surfer_env) in enumerate(algs):
    s = df[df.env == surfer_env]["mean_abs_angle"]
    p = df[df.env == "Pendulum-v1"]["mean_abs_angle"]
    color = COLORS[name.rstrip("*")]
    bottom.bar(i - w / 2, s.mean(), w, yerr=s.std(), color=color, capsize=4,
               label="Surfer" if i == 0 else None)
    bottom.bar(i + w / 2, p.mean(), w, yerr=p.std(), color=color, alpha=0.4, hatch="//",
               capsize=4, label="Pendulum-v1" if i == 0 else None)
    bottom.text(i - w / 2, s.mean() + 0.08, f"{s.mean():.2f}", ha="center", fontsize=10)
    bottom.text(i + w / 2, p.mean() + 0.08, f"{p.mean():.2f}", ha="center", fontsize=10)
bottom.set_xticks(range(3))
bottom.set_xticklabels([a[0] for a in algs])
bottom.set_ylabel("mean |angle| (rad), lower = steadier")
bottom.set_title("Angle error: Surfer vs Pendulum-v1")
bottom.legend(frameon=False, loc="upper left")

fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.text(0.5, 0.01, "*PPO with default learning rate 3e-4 (not tuned)",
         ha="center", fontsize=10, color="0.3")
fig.savefig("final_comparison.png", dpi=170, bbox_inches="tight")