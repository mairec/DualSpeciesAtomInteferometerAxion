import numpy as np
import matplotlib.pyplot as plt
from Interferometer import Interferometer
import pandas as pd
from Constants import *

def load_csv_data(filepath, names):
        """Load frequency and PSD data from CSV file"""
        data = pd.read_csv(filepath, header=None, names=names)
        return data[names[0]].values, data[names[1]].values

def test_spid(AI):
    #Inf = "ConfigurationFiles/AION_10.yaml"
    #iso = "ConfigurationFiles/Isotopes.yaml"

    hg_spid = "Test/Data/AION_10_SPID_Hg_data.csv"
    Sr_spid = "Test/Data/AION_10_SPID_Sr_data.csv"
    Sr_grad = "Test/Data/AION-10-gradiometer.csv"
    

    m_axion = np.logspace(-20, -13, 500) # eV
    w_axion = m_axion * S_TO_EV # rad/s


    coupling_hg =  np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.spid_angle, AI.axion_parameters, ["Hg196", "Hg202"])) * 1e9 # convert to GeV^-1
    coupling_Sr_spid = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.spid_angle, AI.axion_parameters, ["Sr86", "Sr88"])) * 1e9 # convert to GeV^-1
    coupling_Sr_grad = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.gradiometer_angle, AI.axion_parameters, "Sr86")) * 1e9 # convert to GeV^-1

    m_axion_hg, psd_hg = load_csv_data(hg_spid, ["frequency", "psd"])
    m_axion_Sr_spid, psd_Sr_spid = load_csv_data(Sr_spid, ["frequency", "psd"])
    m_axion_Sr_grad, psd_Sr_grad = load_csv_data(Sr_grad, ["frequency", "psd"])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(m_axion, coupling_hg, label='Hg SPID', color='purple', lw=2)
    ax.plot(m_axion, coupling_Sr_spid, label='Sr SPID', color='blue', lw=2)
    ax.plot(m_axion, coupling_Sr_grad, label='Sr Gradiometer', color='green', lw=2)
    ax.scatter(m_axion_hg, psd_hg, label='Hg SPID Data', color='purple', marker='x')
    ax.scatter(m_axion_Sr_spid, psd_Sr_spid, label='Sr SPID Data', color='blue', marker='x')
    ax.scatter(m_axion_Sr_grad, psd_Sr_grad, label='Sr Gradiometer Data', color='green', marker='x')
    ax.set_xlabel(r'$m_a$ [eV]')
    ax.set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax.set_yscale('log')
    ax.set_xscale('log')    
    plt.legend()
    plt.savefig('Test/Plots/spid_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
