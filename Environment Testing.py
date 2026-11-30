# SCRIPT INITIALIZATION -------------------------------------------------------------------
import matplotlib.pyplot as plt
from Environment import FlightEnv
from stable_baselines3.common.env_checker import check_env

# INITIALIZATION --------------------------------------------------------------------------

# create environment
env=FlightEnv()

# reset environment
obs, info = env.reset()

# initialize tracking arrays
fuel_history = [] # assign fuel to an empty array
speed_history = [] # assign cruise speed to an empty array
target_speed_history = [] # assign target cruise speed to an empty array
alt_history = [] # assign altitude to an empty array
target_alt_history = [] # assign target altitude to an empty array
total_reward = 0 # initialize total reward

# SIMULATE EPISODE ------------------------------------------------------------------------
for _ in range(1000):
  action = env.action_space.sample()  # random action
  obs, reward, terminated, truncated, info = env.step(action)

  s = env.unwrapped.state # get states

  # append histories
  fuel_history.append(float(s[6]))
  speed_history.append(float(s[2]))
  target_speed_history.append(float(s[3]))
  alt_history.append(float(s[4]))
  target_alt_history.append(float(s[5]))

# create subplots
fig, axs = plt.subplots(1, 3, figsize=(6, 12))

# plot speed over episode
axs[0].plot(target_speed_history, label="Target")
axs[0].plot(speed_history, label="Cruise Speed")
axs[0].legend()
axs[0].set_xlabel("Step")
axs[0].set_ylabel("Cruise Speed Over Episode")

# plot fuel consumption over episode
axs[1].plot(fuel_history, marker='x')
axs[1].set_xlabel("Step")
axs[1].set_ylabel("Fuel Over Episode")

# plot altitude over episode
axs[2].plot(target_alt_history, label="Target")
axs[2].plot(alt_history, label="Altitude")
axs[2].legend()
axs[2].set_xlabel("Step")
axs[2].set_ylabel("Altitude Over Episode")

plt.suptitle('Random Action', fontsize=16)
plt.tight_layout()
plt.show()
print("Total reward:", total_reward)
env.close()

# ENVIRONMENT CHECKER ---------------------------------------------------------------------------------------------
# env = FlightEnv()
# check_env(env, warn=True) 
# print("No issues found")