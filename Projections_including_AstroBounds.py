import numpy as np
from matplotlib.pyplot import style
import matplotlib.pyplot as plt
from Interferometer import Interferometer
from Constants import S_TO_EV, R_E, M_TO_EV

from pandas import read_csv
from scipy.interpolate import interp1d

style.use("Plots/bachelorarbeit.mplstyle")

buffer = 18
def load_csv_data(filepath, names):
    """Load frequency and PSD data from CSV file"""
    data = read_csv(filepath, header=None, names=names)
    return data[names[0]].values, data[names[1]].values 

def load_csv_data2(filepath, names):
    """Load frequency and PSD data from CSV file"""
    data = read_csv(filepath, header=None, names=names)
    return data[names[0]].values, data[names[1]].values, data[names[2]].values


Inf = "ConfigurationFiles/VLBAI_10_Setup.yaml"
iso = "ConfigurationFiles/Isotopes.yaml"

Inf2 = "ConfigurationFiles/AICE_100m.yaml"


inf3 = "ConfigurationFiles/AICE_100_Baseline.yaml"
inf4 = "ConfigurationFiles/Future_1000.yaml"
inf5 = "ConfigurationFiles/VLBAI_10_intermediate.yaml"


m_axion = np.logspace(-20, -12, 500) # eV
w_axion = m_axion * S_TO_EV # rad/s
f_dm = w_axion / (2 * np.pi) # Hz


moneyplot = False
noise_plot = False
reduced_sensitivity = False
isotope_comparison = True
plot_GGN_noise_comparison = False

col_nEdm = "#aca9aa57" # "#525252eb"

alph = 0.4

m_earth, c_earth = load_csv_data("Data/axion_earth_bound.csv", ["mass", "coupling"])
nEDM_dat = np.loadtxt('Data/AxionLimitData/nEDM.txt')
Mircoscope_dat =  np.loadtxt("Data/AxionLimitData/MICROSCOPE.txt")
GW_dat = np.loadtxt("Data/AxionLimitData/GW170817.txt")
BBN_dat = np.loadtxt("Data/AxionLimitData/BBN.txt")
Pulsar_dat = np.loadtxt("Data/AxionLimitData/Pulsar.txt")
whiteDwarf_dat = np.loadtxt("Data/AxionLimitData/WhiteDwarfs.txt")
solar_dat = np.loadtxt("Data/AxionLimitData/SolarCore.txt")

ind_EDM = 35 
ind_m1 = 9 
ind_m2 = 25 
ind_e = np.argwhere(m_earth >=Mircoscope_dat[ind_m2, 0])[0]
exclusion_m = np.concatenate((nEDM_dat[:-1,0],[1.49e-17], Mircoscope_dat[ind_m1:ind_m2, 0], m_earth[ind_e[0]:]))
exclusion_fa = np.concatenate((nEDM_dat[:-1,1],[8.34e-15], Mircoscope_dat[ind_m1:ind_m2, 1], c_earth[ind_e[0]:]))

# plot the reduced_coupling sensitivities for VLBAI, AICE, etc.
if moneyplot:
    AI = Interferometer(Inf, iso)
    AI2 = Interferometer(Inf2, iso)
    AI3 = Interferometer(inf3, iso)
    AI4 = Interferometer(inf4, iso)
    AI5 = Interferometer(inf5, iso)
    
    yb = "Yb170"
    VLBAI_dual = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.dual_species_angle_approx, AI.axion_parameters, ["Rb87", yb])) * 1e9 # convert to GeV^-1
    AICE_stretch_dual = np.sqrt(AI2.reduced_coupling_sensitivity(w_axion, AI2.dual_species_angle_approx,  AI2.axion_parameters, ["Sr87", "Yb171AICE"])) * 1e9 # convert to GeV^-1
    AICE_base_dual = np.sqrt(AI3.reduced_coupling_sensitivity(w_axion, AI3.dual_species_angle_approx,  AI3.axion_parameters, ["Sr87", "Yb171AICE"])) * 1e9 # convert to GeV^-1
    future_dual = np.sqrt(AI4.reduced_coupling_sensitivity(w_axion, AI4.dual_species_angle_approx,  AI4.axion_parameters, ["Sr87", "Yb171AICE"])) * 1e9 # convert to GeV^-1
    VLBAI_dual_base = np.sqrt(AI5.reduced_coupling_sensitivity(w_axion, AI5.dual_species_angle_approx, AI5.axion_parameters, ["Rb87", yb])) * 1e9

    buffer1 = 60
    buffer2 = 20
    m_VLBAI, VLBAI_env = AI.get_envelope(m_axion, VLBAI_dual, buffer1)
    m_VLBAI_base, VLBAI_env_base = AI5.get_envelope(m_axion, VLBAI_dual_base, buffer1)
    m_AICE_base, AICE_base_env = AI2.get_envelope(m_axion, AICE_base_dual, buffer2)
    m_AICE_stretch, AICE_stretch_env = AI3.get_envelope(m_axion, AICE_stretch_dual, buffer2)
    m_future, future_env = AI4.get_envelope(m_axion, future_dual, buffer2)
    

    AI.z2 = 4.86
    AI.T = 0.74
    yb_grad = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.gradiometer_angle, AI.axion_parameters, "Yb174"))*1e9
    m_grad, VLBAI_grad = AI.get_envelope(m_axion, yb_grad, buffer1)

    AI3.z2 = 70
    AI3.T = 5
    yb_grad2 = np.sqrt(AI3.reduced_coupling_sensitivity(w_axion, AI3.gradiometer_angle, AI3.axion_parameters, "Yb174"))*1e9
    m_grad2, AICE_grad = AI3.get_envelope(m_axion, yb_grad2, buffer2)


    fig3, ax3 = plt.subplots(figsize=(7, 5))
    
    ax3.fill_between(exclusion_m, exclusion_fa, 1e-9, color= "#cac8c9ff", alpha = 1, zorder= -1.1)
    ax3.fill_between(GW_dat[:,0],1e-18, GW_dat[:,1], color =  "#ffcf61ff", zorder = -1.3, alpha = 1)
    ax3.fill_between(BBN_dat[:,0], BBN_dat[:,1], 1e-9, color = "#ffde29ff" , zorder = -1.3, alpha = 1)
    ax3.fill_between(Pulsar_dat[:,0], 1e-18, Pulsar_dat[:,1], color = "#ffae00fb", zorder = -1.2, alpha = 1)
    ax3.fill_between(whiteDwarf_dat[:,0], whiteDwarf_dat[:,1], 1e-9, color = "#ffcf57ff", zorder = -1.4, alpha = 1)
    ax3.fill_between(solar_dat[:,0], solar_dat[:,1],1e-9, color = "#faff5cff", zorder = -1.2, alpha = 1)

    ax3.plot(m_VLBAI, VLBAI_env, label= "10 m", c = "blue",  lw = 3, ls = "--")
    ax3.text(3.2e-19, 2.2e-15, "10m DS+", c = "blue", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax3.plot(m_VLBAI_base, VLBAI_env_base, label= "VLBAI", c = "blue",  lw = 3, ls = ":")
    ax3.text(3.2e-19, 2.2e-13, "10m DS", c = "blue", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax3.plot(m_AICE_base, AICE_base_env, lw = 3, c= "red", ls = ":", label = "AICE baseline")
    ax3.text(3.2e-19, 2e-15, "100m DS", c = "red", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "top")
    ax3.plot(m_AICE_stretch, AICE_stretch_env, c = "red", ls = "--", lw =3,  label = "AICE stretch")
    ax3.text(1e-17, 1.7e-16, "100m DS+", c = "red", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax3.plot(m_grad2, AICE_grad, ls = "-.", color = "red", lw = 3)
    ax3.text(3.2e-19, 5e-11, "100m gradiometer", c = "red", fontsize = 18, rotation = 0, horizontalalignment = "left", verticalalignment = "top")

    ax3.set_xlabel(r'$m_a$ [eV$/c^2$]')
    ax3.set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax3.set_xlim(1e-19, 1e-14)
    ax3.set_ylim(1e-17, 2e-10)
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3_top = ax3.secondary_xaxis(
        "top",
        functions=(
            lambda mass: mass * S_TO_EV / (2 * np.pi),
            lambda freq: freq * (2 * np.pi) / S_TO_EV,
        ),
    )
    ax3_top.set_xlabel(r'$f_{\text{DM}}$ [Hz]', labelpad=8)
    ax3_top.set_xscale("log")
    ax3_top.tick_params(labelsize=14)
    ax3.tick_params(labelsize=14)
    plt.tight_layout()
    plt.savefig("Plots/VLBAI_AICE_Future_comparison_w_astrobounds.pdf")
    plt.savefig("Plots/VLBAI_AICE_Future_comparison_w_astrobounds.svg")
    plt.show()