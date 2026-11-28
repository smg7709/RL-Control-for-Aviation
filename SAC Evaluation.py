import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.wrappers import TimeLimit
from Environment import FlightEnv
from matplotlib.ticker import FuncFormatter

def make_env():
    return TimeLimit(FlightEnv(), max_episode_steps=1000)

# initialize training and evaluation seeds
train_seeds = [10, 11, 12, 13, 14]
eval_seeds = list(range(1000, 1020))

# plotting functions ------------------------------------------------------------------------------

# define a function to plot cruise speed, altitude, and reward over the course of an episode
def plot_trajectories(seed, eval_seeds):

  eval_env = DummyVecEnv([make_env]) # create a new evaluation environment
  eval_env = VecNormalize.load(f"sac_vecnormalize.pkl_{seed}", eval_env) # load the saved VecNormalize statistics
  eval_env.training = False # set the evaluation environment to evaluation mode
  eval_env.norm_reward = False # disable reward normalization

  model = SAC.load(f"sac_flight_model_{seed}", env=eval_env) # load the trained model
  
  for es in eval_seeds:
    eval_env.seed(es)
    obs = eval_env.reset() # reset the evaluation environment and get the initial observation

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

    plt.suptitle(f'SAC Performance (Training Seed {seed}, Evaluation Seed {es})', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'sac_trajectory_t{seed}_e{es}.png') # save the figure
    plt.close()

    eval_env.close() # close the evaluation environment



# define function for plotting SAC model metrics (actor loss, critic loss)
def plot_metrics(seeds):

  # initialize subplots for metrics
  fig, axs = plt.subplots(1, 2, figsize=(10, 5))

  # plot metrics for each seed
  for sd in seeds:
    log_data = pd.read_csv(f'./logs/sac_{sd}/progress.csv') # read the log data
    axs[0].plot(log_data["time/total_timesteps"], log_data["train/actor_loss"], label=f"Seed {sd}") # plot actor loss
    axs[1].plot(log_data["time/total_timesteps"], log_data["train/critic_loss"], label=f"Seed {sd}") # plot actor loss

  # set axis labels and figure titles
  for a in axs:
    a.set_xlabel("Total Timesteps")
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x/1000)}k"))
    a.legend()
  
  axs[0].set_title("Actor Loss")
  axs[1].set_title("Critic Loss")
  axs[0].set_yscale("log") # log scale to better see value loss
  axs[1].set_yscale("log") # log scale to better see value loss

  plt.suptitle(f'SAC Metrics (All Seeds)', fontsize=16)
  plt.tight_layout()
  plt.savefig(f'sac_metrics_all_seeds.png') # save the figure
  plt.close()

def plot_fuel(train_seed, eval_seeds):

    # create new instance of environment
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize.load(f"sac_vecnormalize.pkl_{train_seed}", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False
    model = SAC.load(f"sac_flight_model_{train_seed}", env=eval_env)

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
    plt.title(f"SAC Fuel Consumed Across All 20 Eval Seeds (Train Seed {train_seed})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"sac_all_fuel_consumed{train_seed}.png")
    plt.close()


# SAC evaluation function ---------------------------------------------------------------------

def evaluate_sac(train_seeds, eval_seeds):
    records = []

    for train_seed in train_seeds:
        # build evaluation env and load frozen normalization stats for each trained seed
        eval_env = DummyVecEnv([make_env])
        eval_env = VecNormalize.load(f"sac_vecnormalize.pkl_{train_seed}", eval_env)
        eval_env.training = False # set the evaluation environment to evaluation mode
        eval_env.norm_reward = False # disable reward normalization

        model = SAC.load(f"sac_flight_model_{train_seed}", env=eval_env) # load trained model

        for es in eval_seeds:
            eval_env.seed(es)
            obs = eval_env.reset()

            # initialize reward, termination condition, and tracking lists
            total_reward = 0.0
            fuel_burned = []
            speed_errs = []
            alt_errs = []
            pitch_errs = []
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, info = eval_env.step(action)

                total_reward += float(reward[0]) # append reward
                done = bool(dones[0]) # redefine termination condition

                s = eval_env.envs[0].unwrapped.state # get states
                speed_err = abs(float(s[3]-s[2]))  # speed error
                alt_err = abs(float(s[5]-s[4])) # altitude error
                pitch_err = abs(float(3-s[9])) # pitch error
                fuel_step = abs(s[8]*0.5*1/360) # fuel burned per step

                # append tracking terms
                speed_errs.append(speed_err)
                alt_errs.append(alt_err)
                pitch_errs.append(pitch_err)
                fuel_burned.append(fuel_step) # append fuel burned

            # append training and evaluation information
            records.append({
                "controller": "SAC",
                "train_seed": train_seed,
                "eval_seed": es,
                "return": total_reward,
                "altitude error": float(np.mean(alt_errs)),
                "speed error": float(np.mean(speed_errs)),
                "pitch error": float(np.mean(pitch_errs)),
                "fuel_burned_per_step": float(np.mean(fuel_burned))
            })

        eval_env.close()

    df = pd.DataFrame(records)
    df.to_csv("sac_eval_results.csv", index=False)

    # summary per training seed (across all 20 eval seeds)
    print("\n--- Per-Training-Seed Summary (20 Eval Seeds Each) ---")
    print(df.groupby("eval_seed")[["return", "fuel_burned_per_step"]].agg(["mean", "std"]))

    # overall summary across all 5 train seeds x 20 eval seeds = 100 runs
    print(
        f"\nOverall SAC Return:     {df['return'].mean():.2f} +/- {df['return'].std():.2f}\n"
        f"Overall Fuel Used:     {df['fuel_burned_per_step'].mean():.2f} +/- {df['fuel_burned_per_step'].std():.2f} lbs\n"
    )
    return df


# if __name__ == "__main__":
#     #evaluate_sac(train_seeds, eval_seeds)
#     #plot_metrics(train_seeds)

#     for sd in train_seeds:
#        plot_trajectories(seed=10, eval_seeds=eval_seeds)
#        #plot_fuel(train_seed=sd, eval_seeds=eval_seeds)

# initialize subplots for metrics
fig, axs = plt.subplots(1, 2, figsize=(10, 5))

# plot metrics for each seed
log_data = pd.read_csv(f'./logs/sac_{10}/progress.csv') # read the log data
axs[0].plot(log_data["time/total_timesteps"], log_data["train/actor_loss"], label=f"Seed {10}") # plot actor loss
axs[1].plot(log_data["time/total_timesteps"], log_data["train/critic_loss"], label=f"Seed {10}") # plot actor loss

# set axis labels and figure titles
for a in axs:
    a.set_xlabel("Total Timesteps")
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x/1000)}k"))
    a.legend()

axs[0].set_title("Actor Loss")
axs[1].set_title("Critic Loss")
axs[0].set_yscale("log") # log scale to better see value loss
axs[1].set_yscale("log") # log scale to better see value loss

plt.suptitle(f'SAC Metrics (All Seeds)', fontsize=16)
plt.tight_layout()
plt.savefig(f'sac_metrics_all_seeds.png') # save the figure
plt.close()