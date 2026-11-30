# SCRIPT INITIALIZATION -------------------------------------------------------------------------------
import numpy as np

# PI CONTROLLER ---------------------------------------------------------------------------------------
class PIController:

    # CONTROLLER INITIALIZATION -----------------------------------------------------------------------
    def __init__(self, speed_delta: float, 
                 altitude_delta: float, 
                 pitch_delta: float,
                 kps: float = 0.5, 
                 kis: float = 0.005, 
                 kpa: float = 0.5, 
                 kia: float = 0,
                 kpp: float = 0.5,
                 kip: float = 0,
                 trim_pitch: float = 3,
                 dt: float = 1/360,):
        
        # gains scaled by max deltas seen by RL agents
        self.kps = kps/speed_delta
        self.kis = kis/speed_delta
        self.kpa = kpa/altitude_delta
        self.kia = kia/altitude_delta
        self.kpp = kpp/pitch_delta
        self.kip = kip/pitch_delta

        # constants defined with self for global use
        self.trim_pitch = trim_pitch
        self.dt = dt
        
        # initialize integrals
        self.int_s = 0
        self.int_a = 0
        self.int_p = 0

    # RESET -------------------------------------------------------------------------------------
    def reset(self):
        # erase old integrals
        self.int_s = 0
        self.int_a = 0
        self.int_p = 0

    # STEP --------------------------------------------------------------------------------------
    def step_loop(self, error: float, integral: float, kp: float, ki: float):
        candidate_int = integral + error*self.dt # intergral calculated from error and gains
        u_unsat = kp*error + ki*candidate_int # unsaturated action

        # ANTI WINDUP CLAMPING --------------------------------------------------------------------
        # if unsaturated, set integral equal to candidate integral
        if (-1 < u_unsat < 1) or (u_unsat >= 1 and error < 0) or (u_unsat <= -1 and error > 0):
            integral = candidate_int

        u = float(np.clip(kp*error + ki*integral, -1, 1)) # action clipped between [-1, 1] to match RL agents
        return u, integral

    # PREDICT BEST ACTION BASED ON CURRENT STATE ---------------------------------------------------
    def predict(self, state: np.ndarray, deterministic = True):
       
       # get states from environment
        speed = float(state[2])
        target_speed = float(state[3])
        altitude = float(state[4])
        target_altitude = float(state[5])
        pitch = float(state[9])

        # calculate errors
        speed_err = target_speed - speed
        altitude_err = target_altitude - altitude
        pitch_err = self.trim_pitch - pitch

        # CONTROL LOOP 1: SPEED ------------------------------------------------------------------
        speed_action, self.int_s = self.step_loop(speed_err, self.int_s, self.kps, self.kis)

        # CONTROL LOOP 2: ALTITUDE ---------------------------------------------------------------
        altitude_action, self.int_a = self.step_loop(altitude_err, self.int_a, self.kpa, self.kia)

        # CONTROL LOOP 3: PITCH ------------------------------------------------------------------
        pitch_action, self.int_p = self.step_loop(pitch_err, self.int_p, self.kpp, self.kip)

        # return actions
        action = np.array([speed_action, altitude_action, pitch_action], dtype=np.float32)
        return action, None