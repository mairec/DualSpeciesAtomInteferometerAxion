import numpy as np
G_N = 6.708 * 1e-39 * 1e-18 # eV^-2 *c^4
G =  6.67430 * 1e-11 # m^3 kg^-1 s^-2
# dark matter density
RHO_DM = 0.3 * 1e15 # eV/m^-3
#RHO_DM = 0.4 * 1e15 # eV/m^-3
# material density of ground for GGN calculation
GROUND_DENSITY = 1.8 * 1e3 # kg/m^3
AIR_DENSITY = 1.3 # kg / m^3 
# speed of light
C = 2.99792458 * 1e8 # m/s
# reduced planck constant
HBAR = 6.582119569 * 1e-16 # eV s
HBAR_kg = 1.054571817e-34 # kg m^2/s 
# conversion factors from SI to natural units
M_TO_EV = 1 / (HBAR * C)
S_TO_EV = 1 / HBAR
# average DM velocity in natural units
V_DM = 1e-3 # in c
# parameters for DM velocity distribution in natural units
V_OBS = 252.0 # km/s
V_0 = 238.0 # km/s
SIGMA_V = V_0 / np.sqrt(2) # km/s
V_ESC = 800.0 # km/s
# for  T_int > t_c 
Q_TEST_STATISTICS1 = -2.7
# for T_int <= t_c
Q_TEST_STATISTICS2 = -7.55
M_u =  1.66053906892 * 1e-27 # kg
M_u_EV = 931.49410372 * 1e6 # eV
M_P = 1.67262192595*1e-27 #kg
R_E = 6.37 * 1e6 # earth radius in m

DEL_W =  np.sqrt(4 * np.pi * G_N * RHO_DM * 1 / M_TO_EV**3) #in eV, with 1/ S_TO_EV # in 1/s

def f_dm(v):
    """Dark matter velocity distribution function"""
    numerator = v * np.exp(-(v + V_OBS)**2 / (2 * SIGMA_V**2)) * (
        np.exp(4 * v * V_OBS / (2 * SIGMA_V**2)) - 1)
    denominator = np.sqrt(2 * np.pi) * SIGMA_V * V_OBS
    return numerator / denominator