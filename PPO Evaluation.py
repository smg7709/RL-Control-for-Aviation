# SCRIPT INITIALIZATION ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.wrappers import TimeLimit
from Environment import FlightEnv

# INITIALIZATION ---------------------------------------------------------------------------------

# function to create time limited environment
def make_env():
    return TimeLimit(FlightEnv(), max_episode_steps=1000)

# initialize training and evaluation seeds
train_seeds = [10, 11, 12, 13, 14]
eval_seeds = list(range(1000, 1020))

# PLOTTING FUNCTIONS ------------------------------------------------------------------------------

# plot cruise speed, altitude, and reward over the course of an episode
def plot_trajectories(seed, eval_seeds):

  eval_env = DummyVecEnv([make_env]) # create a new evaluation environment
  eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{seed}", eval_env) # load the saved VecNormalize statistics
  eval_env.training = False # set the evaluation environment to evaluation mode
  eval_env.norm_reward = False # disable reward normalization

  model = PPO.load(f"ppo_flight_model_{seed}", env=eval_env) # load the trained model

  for es in eval_seeds:
    eval_env.seed(es)
    obs = eval_env.reset()

    # assign empty lists to store trajectories
    fuel_history = []
    speed_history = []
    target_speed_history = []
    alt_history = []
    target_alt_history = []
    reward_history = []

    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)
        
        if done[0]: # check if the episode is done
            break

        s = eval_env.envs[0].unwrapped.state # get the non-normalized state from the environment

        # append trajectories to lists
        reward_history.append(float(reward[0]))
        fuel_history.append(float(s[6]))
        speed_history.append(float(s[2]))
        alt_history.append(float(s[4]))
        target_speed_history.append(float(s[3]))
        target_alt_history.append(float(s[5]))

    # initialize subplot
    fig, axs = plt.subplots(3, 1, figsize=(4, 9))

    # plot trajectories
    axs[0].plot(target_speed_history, color='orange', label="Target")
    axs[0].plot(speed_history, label="Cruise Speed")
    axs[1].plot(target_alt_history, color='orange', label="Target")
    axs[1].plot(alt_history, label="Altitude")
    axs[2].plot(reward_history)

    # format plot
    for a, y1 in zip(axs, ["Speed [knots]", "Altitude [ft]", "Reward"]):
        a.set_xlabel("Step", fontsize=9)
        a.set_ylabel(y1, fontsize=9)

    axs[0].set_title("Cruise Speed", fontsize=11)
    axs[1].set_title("Altitude", fontsize=11)
    axs[2].set_title("Reward", fontsize=11)
    axs[0].legend(fontsize=9)
    axs[1].legend(fontsize=9)

    plt.suptitle(f'PPO Performance (TS: {seed}, ES: {es})', fontsize=13)
    plt.tight_layout()
    
    # save plot
    plt.savefig(f'ppo_trajectory_t{seed}_e{es}.pdf')
    plt.close()

    eval_env.close() # close the evaluation environment

# plot PPO model metrics (entropy, value loss)
def plot_metrics(seeds):

  # initialize subplots for metrics
  fig, axs = plt.subplots(2, 1, figsize=(4, 6))

  # plot metrics for each seed
  for sd in seeds:
    log_data = pd.read_csv(f'./logs/ppo_{sd}/progress.csv') # read the log data
    axs[0].plot(log_data["time/total_timesteps"], -log_data["train/entropy_loss"], label=f"Seed {sd}") # plot negative entropy loss to show entropy
    axs[1].plot(log_data["time/total_timesteps"], log_data["train/value_loss"], label=f"Seed {sd}") # plot value loss

  # format plot
  for a in axs:
    a.set_xlabel("Total Timesteps", fontsize=9)

  axs[0].set_title("Entropy", fontsize=11)
  axs[1].set_title("Value Loss", fontsize=11)
  axs[1].set_yscale("log") # log scale to better see value loss
  axs[0].legend(fontsize=7)

  plt.suptitle(f'PPO Metrics (All Seeds)', fontsize=13)
  plt.tight_layout()
  
  # save plot
  plt.savefig(f'ppo_metrics_all_seeds.pdf')
  plt.close()

# plot fuel over all 20 evaluation seeds with mean usage
def plot_fuel(train_seed, eval_seeds):

    # create new instance of environment
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{train_seed}", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False
    model = PPO.load(f"ppo_flight_model_{train_seed}", env=eval_env) # load the trained model

    fuel_consumed = [] # initialize empty list for total fuel consumption

    for es in eval_seeds:
        eval_env.seed(es)
        obs = eval_env.reset()
        fuel_step = [] # initialize empty list for per seed consumption

        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)

            # termination condition
            if done[0]:
                break

            s = eval_env.envs[0].unwrapped.state # get states
            fuel_step.append(abs(s[8]*0.5*1/360)) # append fuel used per timestep

        fuel_consumed.append(fuel_step) # append total fuel consumption
    
    eval_env.close() # close evaluation environment

    # initialize plot
    plt.figure(figsize=(5.5, 2.8))

    # plot fuel consumption for all 20 evaluation runs
    for sd in fuel_consumed:
        plt.plot(sd, alpha=0.2)

    # ensure lists have equal elements in the case of <1000 steps
    max_l = max(len(ep) for ep in fuel_consumed) # max list length
    padded_fuel = np.full((len(fuel_consumed), max_l), np.nan) # append shorter lists with empty values
    for n, ep in enumerate(fuel_consumed):
       padded_fuel[n, :len(ep)] = ep

    # plot mean fuel consumption
    mean_consumption = np.nanmean(padded_fuel, axis=0)
    plt.plot(mean_consumption, color="navy", linewidth=2, label="Mean Fuel Consumption")
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1)

    # format plot
    plt.xlabel("Step")
    plt.ylabel("Fuel Burned [lbf]")
    plt.title(f"PPO Fuel Consumed Across All 20 Eval Seeds (Train Seed {train_seed})")
    plt.legend()
    plt.tight_layout()

    # save plot
    plt.savefig(f"ppo_all_fuel_consumed{train_seed}.pdf")
    plt.close()

# per seed evaluation for debugging purposes
def inspect_seed(train_seed: int = 10, eval_seed: int = 1015, max_steps: int = 1000):
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{train_seed}", eval_env) # load the normalized statistics
    eval_env.training = False
    eval_env.norm_reward = False

    model = PPO.load(f"ppo_flight_model_{train_seed}", env=eval_env) # load the trained model
    unwrapped_env = eval_env.envs[0].unwrapped # get unwrapped environment

    eval_env.seed(eval_seed)
    obs = eval_env.reset()

    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)

        s = unwrapped_env.state # get states
        act = np.asarray(action).squeeze() # get actions

        # print step, action, reward, and resulting states
        print(
            f"step={step:4d} | "
            f"act=[{act[0]:+.3f}, {act[1]:+.3f}, {act[2]:+.3f}] | "
            f"spd={s[2]:6.1f}/{s[3]:5.1f} | "
            f"alt={s[4]:7.1f}/{s[5]:7.1f} | "
            f"pitch={s[9]:+5.2f} | "
            f"thrust={s[8]:7.0f} | "
            f"rew={float(reward[0]):+6.2f}"
        )

        # end episode when finished
        if done[0]:
            print(f"Episode ended at step {step}")
            break

        eval_env.close() # close evaluation environment

# PPO EVALUATION FUNCTION ---------------------------------------------------------------------
def evaluate_ppo(train_seeds, eval_seeds):
    records = []
    step_rewards = {es: [] for es in eval_seeds} # initialize dictionary to store step rewards for each evaluation seed

    for train_seed in train_seeds:
        # build evaluation env and load frozen normalization stats for each trained seed
        eval_env = DummyVecEnv([make_env])
        eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{train_seed}", eval_env)
        eval_env.training = False # set the evaluation environment to evaluation mode
        eval_env.norm_reward = False # disable reward normalization

        model = PPO.load(f"ppo_flight_model_{train_seed}", env=eval_env) # load the trained model

        for es in eval_seeds:
            eval_env.seed(es)
            obs = eval_env.reset()

            # initialize reward, termination condition, and tracking lists
            total_reward = 0.0
            ep_rewards = []
            fuel_burned = []
            speed_errs = []
            alt_errs = []
            pitch_errs = []
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, info = eval_env.step(action)

                step_r = float(reward[0]) # get reward for this step
                ep_rewards.append(step_r) # append reward to episode rewards
                total_reward += step_r # append reward
                done = bool(dones[0]) # redefine termination condition

                s = eval_env.envs[0].unwrapped.state # get states
                speed_err = abs(float(s[3]-s[2]))  # speed error
                alt_err = abs(float(s[5]-s[4])) # altitude error
                pitch_err = abs(float(3-s[9])) # pitch error
                fuel_step = abs(s[8]*0.5*(1/360)) # fuel burned per step

                # append tracking terms
                speed_errs.append(speed_err)
                alt_errs.append(alt_err)
                pitch_errs.append(pitch_err)
                fuel_burned.append(fuel_step)

            step_rewards[es].append(ep_rewards) # append episode rewards to step_rewards dictionary

            # append training and evaluation information
            records.append({
                "controller": "PPO",
                "train_seed": train_seed,
                "eval_seed": es,
                "return": total_reward,
                "altitude error": float(np.mean(alt_errs)),
                "speed error": float(np.mean(speed_errs)),
                "pitch error": float(np.mean(pitch_errs)),
                "fuel_burned_per_step": float(np.mean(fuel_burned))
            })

        eval_env.close() # close the evaluation environment

    # save data frame as csv
    df = pd.DataFrame(records)
    df.to_csv("ppo_eval_results.csv", index=False)

    # save summary per training seed (across all 20 eval seeds)
    sum_metrics = ["return", "fuel_burned_per_step", "speed error", "altitude error", "pitch error"]
    eval_seed_sum = df.groupby("eval_seed")[sum_metrics].agg(["mean", "std"])
    eval_seed_sum.columns = [f"{col}_{stat}" for col, stat in eval_seed_sum.columns]
    eval_seed_sum = eval_seed_sum.reset_index()
    eval_seed_sum.to_csv("ppo_eval_seed_summary.csv", index=False)
    
    # save summary across all training and eval seeds
    rows = []
    for m in sum_metrics:
        rows.append({
            "metric": m,
            "mean": float(df[m].mean()),
            "std": float(df[m].std()),
            "formatted": f"{df[m].mean():.2f} +/- {df[m].std():.2f}",
        })
    overall_sum = pd.DataFrame(rows)
    overall_sum.to_csv("ppo_overall_summary.csv", index=False)

    return df, step_rewards


if __name__ == "__main__":
    evaluate_ppo(train_seeds, eval_seeds)
    plot_metrics(train_seeds)
    #inspect_seed()

    for sd in train_seeds:
        plot_trajectories(seed=sd, eval_seeds=eval_seeds)
        plot_fuel(train_seed=sd, eval_seeds=eval_seeds)