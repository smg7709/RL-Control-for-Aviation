import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.wrappers import TimeLimit
from Environment import FlightEnv
from matplotlib.ticker import FuncFormatter

def make_env():
    return TimeLimit(FlightEnv(), max_episode_steps=1000)

# initialize training and evaluation seeds
train_seeds = [10, 11, 12, 13, 14]
eval_seeds = list(range(1000, 1020))

# PLOTTING FUNCTIONS ------------------------------------------------------------------------------

# define a function to plot cruise speed, altitude, and reward over the course of an episode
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
        action, _ = model.predict(obs, deterministic=True)  # trained policy w/ no exploration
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

    # initialize subplots and plot trajectories
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))

    axs[0].plot(target_speed_history, color='orange', label="Target")
    axs[0].plot(speed_history, label="Cruise Speed")
    axs[1].plot(target_alt_history, color='orange', label="Target")
    axs[1].plot(alt_history, label="Altitude")
    axs[2].plot(reward_history)

    # set axis labels and figure titles
    for a, y1 in zip(axs, ["Speed [knots]", "Altitude [ft]", "Reward"]):
        a.set_xlabel("Step")
        a.set_ylabel(y1)

    axs[0].set_title("Cruise Speed")
    axs[1].set_title("Altitude")
    axs[2].set_title("Reward")
    axs[0].legend()
    axs[1].legend()

    plt.suptitle(f'PPO Performance (Training Seed {seed}, Evaluation Seed {es})', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'ppo_trajectory_t{seed}_e{es}.png') # save the figure
    plt.close()

    eval_env.close() # close the evaluation environment

# define function for plotting PPO model metrics (entropy, value loss)
def plot_metrics(seeds):

  # initialize subplots for metrics
  fig, axs = plt.subplots(1, 2, figsize=(10, 5))

  # plot metrics for each seed
  for sd in seeds:
    log_data = pd.read_csv(f'./logs/ppo_{sd}/progress.csv') # read the log data
    axs[0].plot(log_data["time/total_timesteps"], -log_data["train/entropy_loss"], label=f"Seed {sd}") # plot negative entropy loss to show entropy
    axs[1].plot(log_data["time/total_timesteps"], log_data["train/value_loss"], label=f"Seed {sd}") # plot value loss

  # set axis labels and figure titles
  for a in axs:
    a.set_xlabel("Total Timesteps")
    a.legend()

  axs[0].set_title("Entropy")
  axs[1].set_title("Value Loss")
  axs[1].set_yscale("log") # log scale to better see value loss

  plt.suptitle(f'PPO Metrics (All Seeds)', fontsize=16)
  plt.tight_layout()
  plt.savefig(f'ppo_metrics_all_seeds.png') # save the figure
  plt.close()

def plot_fuel(train_seed, eval_seeds):

    # create new instance of environment
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{train_seed}", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False
    model = PPO.load(f"ppo_flight_model_{train_seed}", env=eval_env)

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

            s = eval_env.envs[0].unwrapped.state # get observations
            fuel_step.append(abs(s[8]*0.5*1/360)) # append fuel used per timestep

        fuel_consumed.append(fuel_step) # append total fuel consumption
    
    eval_env.close()

    # plot all 20 individual runs
    plt.figure(figsize=(10, 4))
    for sd in fuel_consumed:
        plt.plot(sd, alpha=0.2) # plot fuel consumption for all 20 evaluation runs

    # ensure lists have equal elements in the case of <1000 steps
    max_l = max(len(ep) for ep in fuel_consumed)
    padded_fuel = np.full((len(fuel_consumed), max_l), np.nan)
    for n, ep in enumerate(fuel_consumed):
       padded_fuel[n, :len(ep)] = ep

    # plot mean fuel consumption
    mean_consumption = np.nanmean(padded_fuel, axis=0)
    plt.plot(mean_consumption, color="navy", linewidth=2, label="Mean Fuel Consumption")
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Step")
    plt.ylabel("Fuel Burned [lbf]")
    plt.title(f"PPO Fuel Consumed Across All 20 Eval Seeds (Train Seed {train_seed})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"ppo_all_fuel_consumed{train_seed}.png")
    plt.close()

# PER SEED EVALUATION FOR DEBUGGING -----------------------------------------------------------
def inspect_seed(train_seed: int = 10, eval_seed: int = 1015, max_steps: int = 1000, print_every: int = 25):
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{train_seed}", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    model = PPO.load(f"ppo_flight_model_{train_seed}", env=eval_env)
    unwrapped_env = eval_env.envs[0].unwrapped

    eval_env.seed(eval_seed)
    obs = eval_env.reset()

    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)

        s = unwrapped_env.state
        act = np.asarray(action).squeeze()

        print(
            f"step={step:4d} | "
            f"act=[{act[0]:+.3f}, {act[1]:+.3f}, {act[2]:+.3f}] | "
            f"spd={s[2]:6.1f}/{s[3]:5.1f} | "
            f"alt={s[4]:7.1f}/{s[5]:7.1f} | "
            f"pitch={s[9]:+5.2f} | "
            f"thrust={s[8]:7.0f} | "
            f"rew={float(reward[0]):+6.2f}"
        )

        if done[0]:
            print(f"Episode ended at step {step}")
            break

        eval_env.close()

# PPO EVALUATION FUNCTION ---------------------------------------------------------------------

def evaluate_ppo(train_seeds, eval_seeds):
    records = []

    for train_seed in train_seeds:
        # build evaluation env and load frozen normalization stats for each trained seed
        eval_env = DummyVecEnv([make_env])
        eval_env = VecNormalize.load(f"ppo_vecnormalize.pkl_{train_seed}", eval_env)
        eval_env.training = False # set the evaluation environment to evaluation mode
        eval_env.norm_reward = False # disable reward normalization

        model = PPO.load(f"ppo_flight_model_{train_seed}", env=eval_env) # load trained model

        for es in eval_seeds:
            eval_env.seed(es)
            obs = eval_env.reset()

            # initialize reward, termination condition, and tracking lists
            total_reward = 0.0
            fuel_burned = []
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, info = eval_env.step(action)

                total_reward += float(reward[0]) # append reward
                done = bool(dones[0]) # redefine termination condition

                s = eval_env.envs[0].unwrapped.state # get states
                speed_err = float(s[3]-s[2])  # speed error
                alt_err = float(s[5]-s[4]) # altitude error
                pitch_err = float(3-s[9]) # pitch error
                fuel_step = abs(s[8]*0.5*1/360) # fuel burned per step
                fuel_burned.append(fuel_step) # append fuel burned

            # summarize fuel burned into an average per step
            fuel_burned_per_step = float(np.mean(fuel_burned))

            # append training and evaluation information
            records.append({
                "controller": "PPO",
                "train_seed": train_seed,
                "eval_seed": es,
                "return": total_reward,
                "altitude error": alt_err,
                "speed error": speed_err,
                "pitch_error": pitch_err,
                "fuel_burned_per_step": fuel_burned_per_step
            })

        eval_env.close()

    df = pd.DataFrame(records)
    df.to_csv("ppo_eval_results.csv", index=False)

    # summary per training seed (across all 20 eval seeds)
    print("\n--- Per-Training-Seed Summary (20 Eval Seeds Each) ---")
    print(df.groupby("eval_seed")[["return", "fuel_burned_per_step"]].agg(["mean", "std"]))

    # overall summary across all 5 train seeds x 20 eval seeds = 100 runs
    print(
        f"\nOverall PPO Return:     {df['return'].mean():.2f} +/- {df['return'].std():.2f}\n"
        f"Overall Fuel Used:     {df['fuel_burned_per_step'].mean():.2f} +/- {df['fuel_burned_per_step'].std():.2f} lbs\n"
    )
    return df


# if __name__ == "__main__":
#     #evaluate_ppo(train_seeds, eval_seeds)
#     #plot_metrics(train_seeds)
#     #inspect_seed()

#     for sd in train_seeds:
#        plot_trajectories(seed=10, eval_seeds=eval_seeds) # plots cruise speed, altitude, and reward over a specific evaluation seed
#        #plot_fuel(train_seed=sd, eval_seeds=eval_seeds)

# initialize subplots for metrics
fig, axs = plt.subplots(1, 2, figsize=(10, 5))

# plot metrics for each seed
log_data = pd.read_csv(f'./logs/ppo_{10}/progress.csv') # read the log data
axs[0].plot(log_data["time/total_timesteps"], -log_data["train/entropy_loss"], label=f"Seed {10}") # plot negative entropy loss to show entropy
axs[1].plot(log_data["time/total_timesteps"], log_data["train/value_loss"], label=f"Seed {10}") # plot value loss

# set axis labels and figure titles
for a in axs:
    a.set_xlabel("Total Timesteps")
    a.legend()

axs[0].set_title("Entropy")
axs[1].set_title("Value Loss")
axs[1].set_yscale("log") # log scale to better see value loss

plt.suptitle(f'PPO Metrics (All Seeds)', fontsize=16)
plt.tight_layout()
plt.savefig(f'ppo_metrics_all_seeds.png') # save the figure
plt.close()