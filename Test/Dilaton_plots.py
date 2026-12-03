import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

HBAR = 6.582119569 * 1e-16 # eV s
C = 2.99792458 * 1e8 # m/s
S_TO_EV = 1 / HBAR 
M_TO_EV = 1 / (HBAR * C)
def load_csv_data(filepath, names):
        """Load frequency and PSD data from CSV file"""
        data = pd.read_csv(filepath, header=None, names=names)
        return data[names[0]].values, data[names[1]].values 

def dilaton_test(AI, dilaton_coupling, factor = 1):
    m_axion = np.logspace(-20, -13, 500) # eV
    w_axion = m_axion * S_TO_EV # rad/s
    
    angle_func = AI.spid_angle
    def dm_func(w, m, particle = None):
        return AI.dilaton_parameters(w, m, particle, coupling = dilaton_coupling)

    coupling_Sr = np.log10(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, ["Sr86", "Sr88"])) 
    coupling_Yb = np.log10(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, ["Yb171", "Yb176"]))
    coupling_Hg = np.log10(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, ["Hg196", "Hg202"])) 
    coupling_Ca = np.log10(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, ["Ca40", "Ca44"])) 

    if dilaton_coupling == "m":
        m_test, test_coupling = load_csv_data("Test/Data/dilaton_Spid_Ca_dm.csv", ["frequency", "psd"])
        m_exclusion, exclusion_coupling = load_csv_data("Test/Data/Exclusion_dilation_gue_dm.csv", ["frequency", "psd"])
        ylabel = r'$\log_{10}(\alpha)|d_g - d_m|$'
        exclusion = AI.dilaton_exclusion(dilaton_coupling, m_axion)
        m_microscope, coupling_microscope = load_csv_data("Test/Data/Gue_microscope_dm.csv", ["frequency", "psd"])
    elif dilaton_coupling == "me":
        m_test, test_coupling = load_csv_data("Test/Data/dilaton_Spid_Ca_dme.csv", ["frequency", "psd"])
        m_exclusion, exclusion_coupling = load_csv_data("Test/Data/Exclusion_dilaton_gue_dme.csv", ["frequency", "psd"])
        ylabel = r'$\log_{10}(\alpha)|d_g - d_{m_e}|$'
        exclusion = AI.dilaton_exclusion(dilaton_coupling, m_axion)
        m_microscope, coupling_microscope = load_csv_data("Test/Data/Gue_microscope_dme.csv", ["frequency", "psd"])
    elif dilaton_coupling == "e":
        m_test, test_coupling = load_csv_data("Test/Data/dilaton_Spid_Ca_de.csv", ["frequency", "psd"])
        m_exclusion, exclusion_coupling = load_csv_data("Test/Data/Exclusion_dilaton_gue_de.csv", ["frequency", "psd"])
        ylabel = r'$\log_{10}(\alpha)|d_e|$'
        exclusion = AI.dilaton_exclusion(dilaton_coupling, m_axion)
        m_microscope, coupling_microscope = load_csv_data("Test/Data/Gue_microscope_de.csv", ["frequency", "psd"])
        m_microscope2, microscope_coupling2 = load_csv_data("Test/Data/Microscope_de_exclusion.csv", ["frequency", "psd"])
    elif dilaton_coupling == "deltam":
        m_test, test_coupling = load_csv_data("Test/Data/dilaton_Spid_Ca_deltam.csv", ["frequency", "psd"])
        m_exclusion, exclusion_coupling = load_csv_data("Test/Data/Exclusion_dilaton_gue_deltam.csv", ["frequency", "psd"])
        ylabel = r'$\log_{10}(\alpha)|d_g - d_{\delta m}|$'
        #exclusion = AI.dilaton_exclusion(dilaton_coupling, m_axion)
    else:        
        print("Invalid coupling type. Choose from 'm', 'me', 'e', or 'deltam'.")
        return 0
    

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.log10(m_axion), coupling_Sr, label='Sr87 - Sr88', color = "blue", lw = 2)
    ax.plot(np.log10(m_axion), coupling_Yb, label='Yb171 - Yb176', color = "green", lw = 2)
    ax.plot(np.log10(m_axion), coupling_Hg, label='Hg196 - Hg202', color = "red", lw = 2)
    ax.plot(np.log10(m_axion), coupling_Ca, label='Ca40 - Ca44', color = "orange", lw = 2)
    ax.scatter(m_test, test_coupling, label='Ca Data', color = "orange", marker = "x")
    if dilaton_coupling in ["m", "me", "e"]:
        #ax.scatter(m_microscope, coupling_microscope, label='Microscope Exclusion Gue', color = "cyan", marker = "s")
        #ax.plot(np.log10(m_axion), np.log10(exclusion), label='calculated microscope', color = "purple", ls = "--", lw = 2)
        if dilaton_coupling == "e":
            ax.plot(m_microscope2, microscope_coupling2, label='Microscope de Exclusion', color = "magenta", ls = "--", lw = 2)
    ax.fill_between(m_exclusion, -2, exclusion_coupling, alpha=0.3, color='yellow', label='Existing Exclusion')
    ax.set_xlabel(r'$\log_{10}(m_a)$ [eV]')
    ax.set_ylabel(ylabel)
    ax.set_ylim(-5, -2)
    ax.set_xlim(-19, -12)
    ax.legend()
    plt.savefig("Test/Plots/dilaton_" + dilaton_coupling + "_test.png")
    plt.show()