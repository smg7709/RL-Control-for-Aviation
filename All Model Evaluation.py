# SCRIPT INIITIALIZATION ---------------------------------------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# INITIALIZATION ----------------------------------------------------------------------------------------------------
# define evaluation seeds, algorithms, and colors for plotting
eval_seeds = list(range(1000, 1020))
algorithms = ["PPO", "SAC", "PI"]
COLORS = {"PPO": "tab:orange", "SAC": "tab:blue", "PI": "tab:green"}

# data frame parameters to usable numeric values
def prepare_controllers(ppo_df: pd.DataFrame, sac_df: pd.DataFrame, pi_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([ppo_df, sac_df, pi_df], ignore_index=True)

    df["controller"] = df["controller"].astype(str).str.strip().str.upper()
    df["eval_seed"] = pd.to_numeric(df["eval_seed"], errors="coerce").astype("Int64")
    df["return"] = pd.to_numeric(df["return"], errors="coerce")
    df["fuel_burned_per_step"] = pd.to_numeric(df["fuel_burned_per_step"], errors="coerce")
    df["speed error"] = pd.to_numeric(df["speed error"], errors="coerce")
    df["altitude error"] = pd.to_numeric(df["altitude error"], errors="coerce")
    df["pitch error"] = pd.to_numeric(df["pitch error"], errors="coerce")
    return df

# PLOTTING FUNCTIONS ----------------------------------------------------------------------------------------------

# single comparison plot
def plot_single(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    save_path: str | None = None,):

    # initialize plot
    fig, ax = plt.subplots(figsize=(5, 6))

    # plot values
    for ctrl in algorithms:
        sub = df[df["controller"] == ctrl]
        vals = np.array([
            sub[sub["eval_seed"] == es][metric_col].mean() for es in eval_seeds
        ])

        ax.plot(
            eval_seeds,
            vals,
            marker="o",
            markersize=4,
            linewidth=1,
            label=ctrl,
            color=COLORS[ctrl],
            alpha=0.9,
        )

    # format plot
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Evaluation Seed", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(eval_seeds)
    ax.set_xticklabels([str(es) for es in eval_seeds], rotation=45, ha="right", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Controller", fontsize=7)
    plt.tight_layout()

    # save figure
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

# 3x1 comparison subplot
def plot_triple(
    df: pd.DataFrame,
    metrics: list[tuple[str, str]],
    title: str,
    ylabel: str,
    save_path: str | None = None,):

    # initialize subplots
    fig, axes = plt.subplots(3, 1, sharex = True, figsize=(5, 9))

    # plot values
    for ax, (metric_col, ylabel) in zip(axes, metrics):
            for ctrl in algorithms:
                sub = df[df["controller"] == ctrl]
                vals = np.array([
                    sub[sub["eval_seed"] == es][metric_col].mean() for es in eval_seeds
                ])

                ax.plot(
                    eval_seeds,
                    vals,
                    marker="o",
                    markersize=4,
                    linewidth=1,
                    label=ctrl,
                    color=COLORS[ctrl],
                    alpha=0.9,
                )

            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.35)

    # format plot
    axes[0].set_title(title, fontsize=13)
    axes[0].legend(title="Controller", fontsize=7)
    axes[-1].set_xlabel("Evaluation Seed", fontsize=9)
    axes[-1].set_xticks(eval_seeds)
    axes[-1].set_xticklabels([str(es) for es in eval_seeds], rotation=45, ha="right", fontsize=7)
    plt.tight_layout()

    # save plot
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# ALL CONTROLLER EVALUATION ---------------------------------------------------------------------------------------
def plot_comparison(ppo_df: pd.DataFrame, sac_df: pd.DataFrame, pi_df: pd.DataFrame) -> pd.DataFrame:
    all_df = prepare_controllers(ppo_df, sac_df, pi_df) # get usable values from data frames

    # plot 1: mean episode reward across evaluation seeds
    plot_single(
        df=all_df,
        metric_col="return",
        title="Mean Episode Reward Across ES",
        ylabel="Mean Return",
        save_path="reward_by_eval_seed.pdf",
    )

    # plot 2: mean fuel burned per step across evaluation seeds
    plot_single(
        df=all_df,
        metric_col="fuel_burned_per_step",
        title="Mean Fuel Burned per Step Across ES",
        ylabel="Fuel Burned per Step",
        save_path="fuel_per_step_by_eval_seed.pdf",
    )

    # plot 3: mean speed, altitude, and pitch errors across evaluation seeds
    plot_triple(
        df=all_df,
        metrics=[("speed error", "Speed Error [knots]"),
                 ("altitude error", "Altitude Error [ft]"),
                 ("pitch error", "Pitch Error [deg]"),],
        title="Trajectory Errors Across ES",
        ylabel=["Speed [knots]", "Altitude [ft]", "Pitch [deg]"],
        save_path="tracking_errors_by_eval_seed.pdf",
    )

    return all_df

# get dataframes from csv's
pi_df = pd.read_csv("pi_eval_results.csv")
ppo_df = pd.read_csv("ppo_eval_results.csv")
sac_df = pd.read_csv("sac_eval_results.csv")

# plot results
all_df = plot_comparison(ppo_df, sac_df, pi_df)
