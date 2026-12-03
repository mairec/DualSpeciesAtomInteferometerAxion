import numpy as np
import matplotlib.pyplot as plt
from Interferometer import Interferometer
import pandas as pd
from Constants import *

def load_csv_data(filepath, names):
        """Load frequency and PSD data from CSV file"""
        data = pd.read_csv(filepath, header=None, names=names)
        return data[names[0]].values, data[names[1]].values

def test_resonant_mode(AI):
    
    m_axion = np.logspace(-16, -12, 500) # eV
    w_axion = m_axion * S_TO_EV # rad/s
    
    angle_func = AI.gradiometer_angle
    dm_func = AI.uldm_parameters
    AI.z2 = 7.8
    AI.T = 0.3
    broadband_mode = AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, particle = "Sr87") 

    AI.resonant_mode = True
    AI.Q = 2 
    AI.T = 0.3
    AI.n = 500
    AI.z2 = 8
    resonant_2Q = AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, particle = "Sr87")

    AI.Q = 20
    AI.T = 0.03
    AI.n = 50
    AI.z2 = 8
    resonant_20Q = AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, particle = "Sr87")

    m_Q0, testQ0 = load_csv_data("Test/Data/Badurina_resonant_mode_test.csv", ["frequency", "psd"])
    m_Q2, testQ2 = load_csv_data("Test/Data/Badurina_resonant_modeQ_2_test.csv", ["frequency", "psd"])
    m_Q20, testQ20 = load_csv_data("Test/Data/Badurina_resonant_modeQ_20_test.csv", ["frequency", "psd"])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(m_axion, broadband_mode, label = "broadband mode", color = "blue", alpha = 0.5)
    ax.scatter(m_Q0, testQ0, color = "blue", alpha = 0.5)
    ax.plot(m_axion, resonant_2Q, label = "resonant mode Q = 2", color = "orange", alpha =0.5)
    ax.scatter(m_Q2, testQ2, color = "orange", alpha = 0.5)
    ax.plot(m_axion, resonant_20Q, label = "resonant mode Q = 20", color = "red", alpha = 0.5)
    ax.scatter(m_Q20, testQ20, color = "red", alpha = 0.5)
    ax.set_xlabel(r'$m_a$ [eV]')
    ax.set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_ylim(1e-4, 1e0)
    ax.set_xlim(4e-16, 3e-13)    
    plt.legend()
    #plt.savefig('Test/Plots/spid_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
