# SCRIPT INIITIALIZATION ---------------------------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PPO_Evaluation import evaluate_ppo
from SAC_Evaluation import evaluate_sac

# INITIALIZATION -------------------------------------------------------------------------------------------------------
# define training and evaluation seeds
train_seeds = [10, 11, 12, 13, 14]
eval_seeds = list(range(1000, 1020))

# get per step rewards and df from evaluation scripts
ppo_df, ppo_step_rewards = evaluate_ppo(train_seeds, eval_seeds)
sac_df, sac_step_rewards = evaluate_sac(train_seeds, eval_seeds)
pi_df = pd.read_csv("pi_eval_results.csv")

# gather and allocate rewards for each controller
step_rewards = {"PPO": ppo_step_rewards, "SAC": sac_step_rewards}
pi_mean_return = float(pi_df["return"].mean())

# function to pad per step rewards to a fixed length of 1000 (in case of early termination episodes)
def pad_step_rewards(seed_runs, max_steps=1000):
    padded = []
    for r in seed_runs:
        arr = np.full(max_steps, np.nan)
        r_clean = [x for x in r if abs(x) < 400]  
        length = min(len(r_clean), max_steps)
        arr[:length] = r_clean[:length]
        padded.append(arr)
    return np.array(padded)

eval_seeds = sorted(step_rewards["PPO"].keys())
steps = np.arange(1, 1001)
pi_mean_step = pi_mean_return / 1000.0  # mean per step reward for PI

# PLOTTING MEAN PER STEP REWARD --------------------------------------------------------------------------------
# initialize text parameters and figure
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.8})
fig, ax = plt.subplots(figsize=(4, 4))

controllers = [("PPO", "#ff7f0e", 1), ("SAC", "#1f77b4", 2)] # controllers with colors and z-order for plotting

for ctrl, color, z in controllers:
    es_means = np.array([np.nanmean(pad_step_rewards(step_rewards[ctrl][es]), axis=0) for es in eval_seeds])

    overall_mean = np.nanmean(es_means, axis=0) # overall mean across all ES
    overall_std = np.nanstd(es_means, axis=0) # overall standard deviationa across all SD    

    # plot mean reward per step over all ES for each controller
    ax.plot(steps, overall_mean, color=color, linewidth=1, zorder=z + 2, label=f"{ctrl} +/- 1 SD")
    
    # shade within +/- 1 standard deviation of mean
    ax.fill_between(
        steps, overall_mean - overall_std, overall_mean + overall_std,
        color=color, alpha=0.18, zorder=z)

# plot PI mean step reward for comparison
ax.axhline(pi_mean_step, color="#2ca02c", linewidth=1, zorder=5,
    label=f"PI Mean Step Reward ({pi_mean_step:.2f})")

# format plot
ax.set_xlabel("Step")
ax.set_ylabel("Per Step Reward")
ax.set_title("Mean Per Step Reward Across ES")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower right", frameon=True)
plt.tight_layout()

# save figure
plt.savefig("step_reward_comparison.pdf", format="pdf", bbox_inches="tight")
plt.close()