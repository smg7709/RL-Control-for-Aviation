# SCRIPT INITIALIZATION ---------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Environment import FlightEnv
from PIController import PIController
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

# define evaluation seeds
eval_seeds = list(range(1000, 1020))

# FUNCTIONS ---------------------------------------------------------------------------------------------------------

# function to create time limited environment
def make_env():
    return TimeLimit(FlightEnv(), max_episode_steps=1000) # limit the number of steps per episode to 1000 (~2.75 hrs of flight)

# reset environment
def reset_env(env, seed: int):
    if isinstance(env, VecEnv):
        env.seed(seed)
        return env.reset()
    obs, _ = env.reset(seed=seed)
    return obs

# step
def step_env(env, action):
    if isinstance(env, VecEnv):
        obs, reward, done, info = env.step(action)
        return obs, float(reward[0]), bool(done[0]), info[0]
    obs, reward, terminated, truncated, info = env.step(action)
    return obs, float(reward), bool(terminated or truncated), info

# plot speed, altitude, and reward over seeds
def plot_trajectories(eval_seeds):
  eval_env = DummyVecEnv([make_env]) # create a new evaluation environment
  unwrapped_env = eval_env.envs[0].unwrapped # get unwrapped environment

  # define controller
  controller = PIController(
      speed_delta=unwrapped_env.speed_delta,
      altitude_delta=unwrapped_env.altitude_delta,
      pitch_delta=unwrapped_env.pitch_delta)

  for es in eval_seeds:
    eval_env.seed(es)
    eval_env.reset()
    controller.reset()

    # assign empty lists to store trajectories
    fuel_history = []
    speed_history = []
    target_speed_history = []
    alt_history = []
    target_alt_history = []
    reward_history = []

    for _ in range(1000):
        s = unwrapped_env.state.copy()
        action, _ = controller.predict(s, deterministic=True)
        _, reward, done, _ = eval_env.step(action[None, :])
        
        if done[0]: # check if the episode is done
            break

        # append trajectories to lists
        s_n = unwrapped_env.state # get states
        reward_history.append(float(reward[0]))
        fuel_history.append(float(s_n[6]))
        speed_history.append(float(s_n[2]))
        alt_history.append(float(s_n[4]))
        target_speed_history.append(float(s_n[3]))
        target_alt_history.append(float(s_n[5]))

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

    plt.suptitle(f'PI Controller Performance (ES: {es})', fontsize=13)
    plt.tight_layout()
    
    # save plot
    plt.savefig(f'pi_trajectory_e{es}.pdf')
    plt.close()

    eval_env.close() # close the evaluation environment

# PI CONTROLLER EVALUATION -----------------------------------------------------------------------------------------------------------
def evaluate_pi(eval_seeds):
    env = make_env()
    pi_contoller = PIController(
        speed_delta = env.unwrapped.speed_delta,
        altitude_delta = env.unwrapped.altitude_delta,
        pitch_delta = env.unwrapped.pitch_delta,
        kps=0.5,
        kis=0.005,
        kpa=0.5,
        kia=0,
        kpp=0.5,
        kip=0,
        dt=1/360,
    )
    records = []

    for es in eval_seeds:
        obs = env.reset(seed=es)

        controller = PIController(speed_delta = env.unwrapped.speed_delta, altitude_delta = env.unwrapped.altitude_delta, pitch_delta = env.unwrapped.pitch_delta)
        controller.reset()

        # create lists for components
        total_reward = 0
        fuel_burned = []
        speed_errs = []
        alt_errs = []
        pitch_errs = []
        done = False

        while not done:
            s = env.unwrapped.state # get current state for controller
            action, _ = controller.predict(s) # pick action
            obs, reward, terminated, truncated, info = env.step(action) # step environment

            total_reward += float(reward) # append reward
            done = terminated or truncated

            sn = env.unwrapped.state # get next state
            speed_err = abs(float(sn[3]-sn[2])) # speed error
            alt_err = abs(float(sn[5]-sn[4])) # altitude error
            pitch_err = abs(float(3-sn[9])) # pitch error
            fuel_step = abs(sn[8]*0.5*(1/360)) # fuel burned per step
            
            # append tracking terms
            speed_errs.append(speed_err)
            alt_errs.append(alt_err)
            pitch_errs.append(pitch_err)
            fuel_burned.append(fuel_step)

        # append metrics to file
        records.append({
            "controller": "PI",
            "eval_seed": es,
            "return": total_reward,
            "altitude error": float(np.mean(alt_errs)),
            "speed error": float(np.mean(speed_errs)),
            "pitch error": float(np.mean(pitch_errs)),
            "fuel_burned_per_step": float(np.mean(fuel_burned))
        })
    
    env.close()

    # save data frame to csv
    df = pd.DataFrame(records)
    out_csv = "pi_eval_results.csv"
    df.to_csv(out_csv, index=False)

    # save summary across all eval seeds
    sum_metrics = ["return", "fuel_burned_per_step", "speed error", "altitude error", "pitch error"]
    rows = []
    for m in sum_metrics:
        rows.append({
            "metric": m,
            "mean": float(df[m].mean()),
            "std": float(df[m].std()),
            "formatted": f"{df[m].mean():.2f} +/- {df[m].std():.2f}",
        })
    overall_sum = pd.DataFrame(rows)
    overall_sum.to_csv("pi_overall_summary.csv", index=False)
    
    return df

if __name__ == "__main__":
    print("Running PI evaluation...")
    evaluate_pi(eval_seeds)
    plot_trajectories(eval_seeds)