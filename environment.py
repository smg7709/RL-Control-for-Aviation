# SCRIPT INITIALIZATION --------------------------------------------------------------------------------------------------
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env

# CUSTOM OPEN AI GYM ENVIRONMENT ---------------------------------------------------------------------------------
class FlightEnv(gym.Env):
    # ENVIRONMENT INITIALIZATION ---------------------------------------------------------------------------------
    def __init__(self):
        super(FlightEnv, self).__init__()

        # initialize aircraft parameters
        self.empty = 110000 # weight of the aircraft [lbs]
        self.area = 1344 # frontal area [ft^2]
        self.c_drag = 0.035 # coefficient of drag [-]

        self.min_altitude = 30000 # minimum altitude [ft]
        self.max_altitude = 41000 # maximum altitude [ft]

        self.min_speed = 128 # stall speed [knots]
        self.max_speed = 545 # maximum speed [knots]

        self.min_thrust = 2500 # minimum cruise thrust [lbf]
        self.max_thrust = 12000 # maximum cruise thrust [lbf]

        self.min_pitch = -15 # minimum pitch angle [deg]
        self.max_pitch = 20 # maximum pitch angle [deg]
        self.trim_pitch = 3 # trim pitch angle [deg]

        self.min_fuel = 15000 # minimum fuel weight [lbs]
        self.max_fuel = 25000 # maximum fuel weight [lbs]

        # initialize simulation parameters
        self.dt = 1/360 # time step [hr]
        self.dts = self.dt*3600 # time step [s]

        self.speed_delta = 1 # maximum change in cruise speed per time step [knots]
        self.altitude_delta = 50 # maximum change in altitude per time step [ft]
        self.pitch_delta = 0.5 # maximum change in pitch angle per time step [deg]
        self.kpd = 1.05 # weight for drag due to pitch [-], prevents drag from becoming infinitesimally small

        self.step_count = 0 # number of steps

        # conversion factors
        self.fts_to_knots = 0.592484 # ft/s to knots
        self.knots_to_fts = 1.68781 # knots to ft/s
        self.deg_to_rad = np.pi/180 # degrees to radians
        
        # initialize action and observation spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32) # continuous action space for speed, altitude, pitch adjustments
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)  # weight, wind speed, cruise speed, target cruise speed, altitude, target altitude, remaining fuel, remaining distance, thrust, pitch angle

    # function to determine penalty for agent being within 10% of upper or lower speed/altitude bounds
    def edge_penalty(self, value, low, high, margin_frac=0.1): 
        margin = margin_frac*(high-low) # 10% of total range
        if value < low + margin: # lower 10%
            return (low + margin - value)/margin
        if value > high - margin: # upper 10%
            return (value - (high - margin))/margin
        return 0.0 # 0 if not triggered

    # ENVIRONMENT RESET ------------------------------------------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed) # reset the environment with the given seed
        self.step_count = 0 # number of steps
        self.state = np.zeros(10, dtype=np.float32) # initialize state space
        
        # point mass aircraft model initial state (randomized for each seed)
        self.state[0] = self.empty + self.np_random.uniform(low=self.min_fuel, high=self.max_fuel, size=(1,))[0]  # weight of the aircraft [lbs]
        self.state[1] = self.np_random.uniform(low=0, high=30, size=(1,))[0] # wind speed [knots]
        self.state[2] = self.np_random.uniform(low=self.min_speed, high=self.max_speed, size=(1,))[0] # cruise speed [knots]
        self.state[3] = self.np_random.uniform(low=400, high=500, size=(1,))[0] # target cruise speed [knots]
        self.state[4] = self.np_random.uniform(low=self.min_altitude, high=self.max_altitude, size=(1,))[0] # cruising altitude [ft]
        self.state[5] = self.np_random.uniform(low=33000, high=self.max_altitude, size=(1,))[0] # target cruising altitude [ft]
        self.state[6] = self.np_random.uniform(low=self.min_fuel, high=self.max_fuel, size=(1,))[0] # fuel amount [lbs]
        self.state[7] = self.np_random.uniform(low=1000, high=3500, size=(1,))[0] # cruise distance [nautical miles]
        self.state[9] = self.np_random.uniform(low=self.min_pitch, high=self.max_pitch, size=(1,))[0] # pitch angle [deg]

        # to ensure aircraft is not accelerating/decelerating at episode start, calculate effective drag and set thrust equal to it
            # prevents steep decline in airspeed when new episode starts
        airspeed = (self.state[2] - self.state[1])*self.knots_to_fts # airspeed [ft/s]
        density = 0.002377 * np.exp(-self.state[4] / 29900) # density [lb/ft^3]
        pitch_diff = self.deg_to_rad*(self.state[9]-self.trim_pitch) # pitch difference [rad]
        c_drag_eff = self.c_drag*(1.0+self.kpd*(pitch_diff)**2) # effective coefficient of drag [-]
        self.drag = 0.5*density*c_drag_eff*self.area*airspeed**2 # calculate aerodynamic drag [lbf]

        self.state[8] = float(np.clip(self.drag, self.min_thrust, self.max_thrust)) # thrust [lbf] (equal to drag based on randomized speed, wind, altitude, pitch)
        
        return self._obs(), {}

    # ENVIRONMENT STEP ---------------------------------------------------------------------------------------------------------------
    def step(self, action):
        
        # important constants
        g = 32.2 # gravitational acceleration [ft/s^2]
        TSFC = 0.5 # thrust specific fuel consumption [lbs/(lbf*hr)]
        density = 0.002377 * np.exp(-self.state[4] / 29900) # density [lb/ft^3]
        self.step_count += 1 # update step count
        
        # apply action to the environment
        self.state[9] = float(np.clip(self.state[9] + action[2]*self.pitch_delta, self.min_pitch, self.max_pitch)) # update pitch angle [deg]
        new_speed = float(np.clip(self.state[2] + action[0]*self.speed_delta, self.min_speed, self.max_speed)) # determine new cruise speed [knots]
        self.state[4] = float(np.clip(self.state[4] + action[1]*self.altitude_delta, self.min_altitude, self.max_altitude)) # update altitude [ft]

        # calculate required acceleration and airspeed
        accel_req = (new_speed - self.state[2])*self.knots_to_fts/self.dts # required acceleration to reach new speed [ft/s^2]
        airspeed = (self.state[2] - self.state[1])*self.knots_to_fts # airspeed [ft/s]
        
        # calculate drag and thrust required to overcome drag
        pitch_diff = self.deg_to_rad*(self.state[9]-self.trim_pitch) # pitch difference [rad]
        c_drag_eff = self.c_drag*(1.0+self.kpd*(pitch_diff)**2) # effective coefficient of drag [-], dependent on current pitch angle and trim angle
        self.drag = 0.5*density*c_drag_eff*self.area*airspeed**2 # calculate aerodynamic drag based on airspeed [lbf]
        thrust_req = self.drag + self.state[0]*accel_req/g # required thrust to overcome drag and achieve acceleration [lbf]

        # update thrust and speed
        self.state[8] = float(np.clip(thrust_req, self.min_thrust, self.max_thrust)) # update thrust [lbf]
        accel = (self.state[8] - self.drag)*g/self.state[0] # calculate acceleration based on thrust and drag [ft/s^2]
        self.state[2] = float(np.clip(self.state[2] + accel*self.dts*self.fts_to_knots, self.min_speed, self.max_speed)) # update cruise speed [knots]

        # update fuel, weight, wind speed, distance
        fuel_burned = abs(self.state[8]*TSFC*self.dt) # fuel burned in the current time step [lbs]
        self.state[6] -= fuel_burned # update remaining fuel [lbs]
        self.state[0] -= fuel_burned # update weight [lbs]
        self.state[1] = float(np.clip(self.state[1] + self.np_random.uniform(-0.5, 0.5), 0, 30)) # nudge wind speed [knots]
        self.state[7] -= self.state[2] * self.dt # update remaining distance [nautical miles]

        # update target cruise speed and altitude every 10 steps (100s) to mimic ATC commands
        if self.step_count % 10 == 0:
            self.state[3] = float(np.clip(self.state[3] + self.np_random.uniform(-2, 2), self.min_speed, self.max_speed)) # target cruise speed [knots]
            self.state[5] = float(np.clip(self.state[5] + self.np_random.uniform(-25, 25), self.min_altitude, self.max_altitude)) # target altitude [ft]

        # REWARD EQUATION ----------------------------------------------------------------------------------------------------
        terminated = False # initialize termination flag

        # weighted components
        s_d = abs(self.state[3] - self.state[2])/20 # target speed - current speed
        a_d = abs(self.state[5] - self.state[4])/1000 # target altitude - current altitude
        p_d = abs(self.trim_pitch - self.state[9]) # trim pitch - current pitch

        f_c = fuel_burned / (self.max_thrust*TSFC*self.dt) # fuel used in step, normalized by max fuel usage per step

        s_e = self.edge_penalty(self.state[2], self.min_speed, self.max_speed) # penalty for being near the edge of the speed range
        a_e = self.edge_penalty(self.state[4], self.min_altitude, self.max_altitude) # penalty for being near the edge of the altitude range

        # constant components
        d_z = 0
        f_z = 0

        # check if cruise end reached
        if self.state[7] <= 0:
            d_z = 500 # large reward for reaching end of cruise
            terminated = True # end episode
        
        # check if fuel has run out
        if self.state[6] <= 0:
            f_z = -500 # large penalty for running out of fuel
            terminated = True # end episode

        # total reward is the negative sum of 6 weighted components plus 2 constant components
        reward = -(1.2*s_d + 1.2*a_d + 0.5*p_d + 1.2*f_c + 0.75*s_e + 0.75*a_e) + d_z + f_z

        return self._obs(), reward, terminated, False, {"cost": reward}

    # DEFINE OBSERVATION -----------------------------------------------------------------------------------------
    def _obs(self):
        return np.array([
            self.state[0], # weight [lbf]
            self.state[1], # wind [knots]
            self.state[2], # cruise speed [knots]
            (self.state[3] - self.state[2]), # cruise speed error (target - current)
            self.state[4], # altitude [feet]
            (self.state[5] - self.state[4]), # altitude error (target - current)
            self.state[6], # fuel [lbs]
            self.state[7], # remaining distance [nautical miles]
            self.state[8], # thrust [lbf]
            self.state[9], # pitch angle [deg]
            (self.trim_pitch - self.state[9]), # pitch error (trim - current)
        ], dtype=np.float32)


# ENVIRONMENT CHECKER ---------------------------------------------------------------------------------------------
# env = FlightEnv()
# check_env(env, warn=True) 
# print("No issues found")