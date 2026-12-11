# RL-Control-for-Aviation

This program implements a point mass model containing drag, thrust, pitch, speed, and altitude for a Boeing 737 Next Generation aircraft, which uses an RL agent and observations from the environment and targets to maximize fuel efficiency during the cruise portion of the flight.

Prerequisites -----------------------------------------------------------------------------------------------------------------------------
- OpenAI Gymnasium
- General python databases (Numpy, matplotlib, pandas,)

Instructions ------------------------------------------------------------------------------------------------------------------------------
Training of both RL agents can be done by running PPO Training.py and SAC Training.py, which creates the VecNormalize packages, zip files, and progress logs. To evaluate the agents and produce the relevant graphs, data frames, and csv files, run the SAC_Evaluation.py and PPO_Evaluation.py scripts. Since there is no training of the PI controller, running PI Evaluation.py will run the controller and produce the relevant graphs, data frames, and csvs. All Model Evaluation.py and Reward Evaluation.py take the data frames from the evaluation scripts and create various comparison graphs, which are outlined in the scripts.

Version History ---------------------------------------------------------------------------------------------------------------------------

V1:
Standard PPO and RL parameters
Speed and Altitude control PI

V2:
PPO parameters changed to gamma = 0.999 and LR = 1e-4

V3:
PPO timesteps reduced to 250,000 to match SAC
PPO and SAC parameters made equal (gamma = 0.999, LR = 1e-4)
Pitch control added to action space for RL and PI
Decreased total fuel and distance, added reward/penalty constants for those termination conditions

V4:
Added pitch difference reward
PPO and SAC timesteps set to 400,000
PPO and SAC learning rates set to 3e-4 due to higher number of actions
Pitch difference added to observation space
Weights of s_d, a_d, and p_d increased to 1, f_c decrease to 1.2, s_e and a_e increased to 0.75
Added ATC violation terms to the reward

V5:
Removed violation terms

V6:
Removed normalized rewards from SAC
Changed SAC parameters (timesteps = 500000, ent_coef = 0.05)

V7:
Tweaked reward weights to encourage agent to stick closer to targets
Changed ent_coef to auto and learning starts to 10000 for SAC model
Reduced number of steps between target updates, decreased deltas
PPO timesteps increased to 500k
Added per step reward evaluation graphs of PPO vs SAC vs PI