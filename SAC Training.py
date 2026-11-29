# initialize open ai gym and other tools
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure
from Environment import FlightEnv
from gymnasium.wrappers import TimeLimit
  
# create a function to make the environment with a time limit
def make_env():
  return TimeLimit(FlightEnv(), max_episode_steps=1000) # limit the number of steps per episode to 1000 (~2.75 hrs of flight)

# initialize training seeds
# train_seeds = [10, 11, 12, 13, 14]

# training loop
# for seed in train_seeds:
#   env = DummyVecEnv([make_env])
#   env = VecNormalize(env, norm_obs=True, norm_reward=False) # normalize observations to improve training stability

#   logger = configure(f"./logs/sac_{seed}", ["stdout", "csv"]) # set up logger to log to stdout and csv file
#   model = SAC("MlpPolicy", env, gamma=0.999, learning_rate=3e-4, ent_coef="auto", learning_starts=10000, seed=seed, verbose=0) # initialize SAC model
#   model.set_logger(logger) # set the logger for the model
#   print(f"Training SAC model with seed {seed}...") # print the current seed being trained
#   model.learn(total_timesteps=400000) # train the model for 400k timesteps

#   model.save(f"sac_flight_model_{seed}") # save the trained model
#   env.save(f"sac_vecnormalize.pkl_{seed}") # save the VecNormalize statistics for future use

# SINGLE SEED TRAINING LOOP FOR TESTING -----------------------------------------------------------------------
env = DummyVecEnv([make_env])
env = VecNormalize(env, norm_obs=True, norm_reward=False) # normalize observations to improve training stability

logger = configure(f"./logs/sac_{10}", ["stdout", "csv"]) # set up logger to log to stdout and csv file
model = SAC("MlpPolicy", env, gamma=0.995, learning_rate=3e-4, ent_coef="auto", learning_starts=10000, seed=10, verbose=0) # initialize SAC model
model.set_logger(logger) # set the logger for the model
print(f"Training SAC model with seed {10}...") # print the current seed being trained
model.learn(total_timesteps=500000) # train the model for 400k timesteps

model.save(f"sac_flight_model_{10}") # save the trained model
env.save(f"sac_vecnormalize.pkl_{10}") # save the VecNormalize statistics for future use
