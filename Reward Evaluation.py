import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PPO_Evaluation import evaluate_ppo
from SAC_Evaluation import evaluate_sac

# # Load your saved evaluation CSVs
# ppo_df = pd.read_csv("ppo_eval_results.csv")
# sac_df = pd.read_csv("sac_eval_results.csv")
# pi_df  = pd.read_csv("pi_eval_results.csv")

# # Group by eval_seed to get mean and std across TS 10-14
# def summarize_by_seed(df, col):
#     grouped = df.groupby("eval_seed")[col]
#     return grouped.mean(), grouped.std().fillna(0)

# seeds = sorted(ppo_df["eval_seed"].unique())

# # IEEE single-column formatting
# plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})

# # --- FIGURE 9: Mean Episode Reward Across Evaluation Seeds ---
# fig, ax = plt.subplots(figsize=(3.5, 2.6))

# for label, df, color in [("PPO", ppo_df, "#ff7f0e"), ("SAC", sac_df, "#1f77b4"), ("PI", pi_df, "#2ca02c")]:
#     mean_ret, std_ret = summarize_by_seed(df, "return")
#     ax.plot(seeds, mean_ret.values, marker="o", markersize=3, linewidth=1.2, label=label, color=color)
#     if label != "PI":  # Shaded +/- 1 SD across training seeds 10-14
#         ax.fill_between(seeds, mean_ret - std_ret, mean_ret + std_ret, color=color, alpha=0.18)

# ax.set_xlabel("Evaluation Seed")
# ax.set_ylabel("Mean Episode Return")
# ax.set_title("Mean Episode Return Across Evaluation Seeds")
# ax.set_xticks(seeds[::2])  # Show every 2nd seed so labels never overlap
# ax.tick_params(axis="x", rotation=45)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(loc="lower right", title="Controller")

# plt.savefig("reward_by_eval_seed.pdf", format="pdf", bbox_inches="tight")
# plt.close()

# # --- FIGURE 10: Trajectory Errors Across Evaluation Seeds ---
# fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.8), sharex=True)
# metrics = [
#     ("speed error", "Speed Error [knots]"),
#     ("altitude error", "Altitude Error [ft]"),
#     ("pitch error", "Pitch Error [deg]")
# ]

# for ax, (col, ylabel) in zip(axes, metrics):
#     for label, df, color in [("PPO", ppo_df, "#ff7f0e"), ("SAC", sac_df, "#1f77b4"), ("PI", pi_df, "#2ca02c")]:
#         mean_val, std_val = summarize_by_seed(df, col)
#         ax.plot(seeds, mean_val.values, marker="o", markersize=2.5, linewidth=1.1, label=label, color=color)
#         if label != "PI":
#             ax.fill_between(seeds, mean_val - std_val, mean_val + std_val, color=color, alpha=0.15)
#     ax.set_ylabel(ylabel)
#     ax.grid(True, linestyle=":", alpha=0.6)

# axes[0].set_title("Mean Trajectory Errors Across Evaluation Seeds")
# axes[0].legend(loc="upper right", title="Controller")
# axes[-1].set_xlabel("Evaluation Seed")
# axes[-1].set_xticks(seeds[::2])
# axes[-1].tick_params(axis="x", rotation=45)

# plt.tight_layout()
# plt.savefig("trajectory_errors_by_eval_seed.pdf", format="pdf", bbox_inches="tight")
# plt.close()


train_seeds = [10, 11, 12, 13, 14]
eval_seeds = list(range(1000, 1020))

ppo_df, ppo_step_rewards = evaluate_ppo(train_seeds, eval_seeds)
sac_df, sac_step_rewards = evaluate_sac(train_seeds, eval_seeds)
pi_df = pd.read_csv("pi_eval_results.csv")  # Or from your evaluate_pi() function

step_rewards = {
    "PPO": ppo_step_rewards,
    "SAC": sac_step_rewards
}
pi_mean_return = float(pi_df["return"].mean())

def pad_and_cumsum(seed_runs, max_steps=1000):
    """Pads shorter terminated episodes with 0 reward after termination and computes cumulative sum."""
    padded = []
    for r in seed_runs:
        arr = np.zeros(max_steps)
        length = min(len(r), max_steps)
        arr[:length] = r[:length]
        padded.append(np.cumsum(arr))
    return np.array(padded)  # shape: (num_train_seeds, max_steps)

eval_seeds = sorted(step_rewards["PPO"].keys())
steps = np.arange(1, 1001)
cmap = plt.cm.tab20(np.linspace(0, 1, len(eval_seeds)))

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5})
fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True, sharey=True)

for ax, ctrl in zip(axes, ["PPO", "SAC"]):
    for idx, es in enumerate(eval_seeds):
        cum_runs = pad_and_cumsum(step_rewards[ctrl][es])
        mean_curve = cum_runs.mean(axis=0)  # Mean across TS 10-14 for this eval seed
        ax.plot(steps, mean_curve, color=cmap[idx], linewidth=0.9, alpha=0.85, label=f"ES {es}")

    # Horizontal dashed line for overall mean PI episode return
    ax.axhline(pi_mean_return, color="black", linestyle="--", linewidth=1.3, label=f"Mean PI ({pi_mean_return:.0f})")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title(f"{ctrl} Cumulative Reward Over Episode by Evaluation Seed")
    ax.grid(True, linestyle=":", alpha=0.6)

axes[-1].set_xlabel("Episode Step (10 s / step)")
axes[0].legend(ncol=3, loc="lower left", frameon=True)

plt.tight_layout()
plt.savefig("cumulative_reward_by_seed_subplots.pdf", format="pdf", bbox_inches="tight")
plt.show()