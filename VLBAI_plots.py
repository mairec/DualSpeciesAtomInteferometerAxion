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
reduced_sensitivity = True
isotope_comparison = True
plot_GGN_noise_comparison = False

col_nEdm = "#aca9aaba" # "#525252eb"
col_microscope = "#aca9aaeb"
alph = 0.4

m_earth, c_earth = load_csv_data("Data/axion_earth_bound.csv", ["mass", "coupling"])
nEDM_dat = np.loadtxt('Data/AxionLimitData/nEDM.txt')
Mircoscope_dat =  np.loadtxt("Data/AxionLimitData/MICROSCOPE.txt")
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

    # calculate the reduced sensitivities
    m_axion2 = np.logspace(-18, -14, 100)
    w_axion2 = m_axion2 * S_TO_EV # rad/s
    f_dm = w_axion2 / (2 * np.pi) # Hz
    AI5 = Interferometer("ConfigurationFiles/VLBAI_Normal_Sequence.yaml", iso)
    

    coupling_asn_all = AI.reduced_coupling_with_noise(w_axion2, AI.dual_species_angle_approx, AI.axion_parameters,
                                            particle = ["Rb87", yb], asn = True, seismic = True, temp = True, temp_data = "Data/AtmoTempHighNoiseDualSpeciesSequence.txt",
                                            atmos = True, noise_type = "high")
    coupling_asn =  AI.reduced_coupling_with_noise(w_axion2, AI.dual_species_angle_approx, AI.axion_parameters,
                                        particle = ["Rb87", yb], asn = True, noise_type = None)#np.array([AI.test_statistics_badurina(m, AI.spid_angle, AI.axion_parameters,particle = ["Rb87", "Yb171"],inf_type = "VLBAI", noise_type='high', asn=True, atmos=False, seismic = False) for m in m_axion])

    coupling_asn_all_normal = AI5.reduced_coupling_with_noise(w_axion2, AI5.dual_species_angle_approx, AI5.axion_parameters,
                                        particle = ["Rb87", yb], asn = True, seismic = True,
                                        atmos = True, temp = True, temp_data = "Data/AtmoTempHighNoiseNormalSequence.txt", noise_type = "high")
    coupling_asn_normal =  AI5.reduced_coupling_with_noise(w_axion2, AI5.dual_species_angle_approx, AI5.axion_parameters,
                                        particle = ["Rb87", yb], asn = True, noise_type = None)#np.array([AI.test_statistics_badurina(m, AI.spid_angle, AI.axion_parameters,particle = ["Rb87", "Yb171"],inf_type = "VLBAI", noise_type='high', asn=True, atmos=False, seismic = False) for m in m_axion])

    # estimate the envelopes of the noise reduced plots
    m_all, c_all = AI.get_envelope(m_axion2, coupling_asn_all, buffer1)
    m_asn, c_asn = AI.get_envelope(m_axion2, coupling_asn , buffer1)
    m_all_normal, c_all_normal = AI5.get_envelope(m_axion2, coupling_asn_all_normal, buffer1)
    m_asn_normal, c_asn_normal = AI5.get_envelope(m_axion2, coupling_asn_normal, buffer1)

    AI3.z2 = 70
    AI3.T = 5
    yb_grad2 = np.sqrt(AI3.reduced_coupling_sensitivity(w_axion, AI3.gradiometer_angle, AI3.axion_parameters, "Yb174"))*1e9
    m_grad2, AICE_grad = AI3.get_envelope(m_axion, yb_grad2, buffer2) 
    
    fig3, ax3 = plt.subplots(ncols = 2, figsize=(14,5) )
    
    ax3[0].fill_between(exclusion_m, exclusion_fa, 1e-9, color= col_nEdm, alpha = alph, zorder= -1.1)
    ax3[0].plot(m_VLBAI, VLBAI_env, label= "10 m", c = "blue",  lw = 3, ls = "--")
    ax3[0].text(3.2e-19, 2.2e-15, "10m DS+", c = "blue", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax3[0].plot(m_VLBAI_base, VLBAI_env_base, label= "VLBAI", c = "blue",  lw = 3, ls = ":")
    ax3[0].text(3.2e-19, 2.2e-13, "10m DS", c = "blue", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax3[0].plot(m_AICE_base, AICE_base_env, lw = 3, c= "red", ls = ":", label = "AICE baseline")
    ax3[0].text(3.2e-19, 2e-15, "100m DS", c = "red", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "top")
    ax3[0].plot(m_AICE_stretch, AICE_stretch_env, c = "red", ls = "--", lw =3,  label = "AICE stretch")
    ax3[0].text(1e-17, 1.7e-16, "100m DS+", c = "red", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax3[0].plot(m_grad2, AICE_grad, ls = "-.", color = "red", lw = 3)
    ax3[0].text(3.2e-19, 5e-11, "100m gradiometer", c = "red", fontsize = 18, rotation = 0, horizontalalignment = "left", verticalalignment = "top")
  

    ax3[0].set_xlabel(r'$m_a$ [eV$/c^2$]')
    ax3[0].set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax3[0].set_xlim(1e-19, 1e-14)
    ax3[0].set_ylim(1e-17, 2e-10)
    ax3[0].annotate("(a)", (1.15e-19, 9e-11), c = "k", fontsize = 18)
    ax3[0].set_xscale("log")
    ax3[0].set_yscale("log")
    ax3_top = ax3[0].secondary_xaxis(
        "top",
        functions=(
            lambda mass: mass * S_TO_EV / (2 * np.pi),
            lambda freq: freq * (2 * np.pi) / S_TO_EV,
        ),
    )
    ax3_top.set_xlabel(r'$f_{\text{DM}}$ [Hz]', labelpad=8)
    ax3_top.set_xscale("log")
    ax3_top.tick_params(labelsize=14)
    ax3[0].tick_params(labelsize=14)

    ax3[1].fill_between(exclusion_m, exclusion_fa, 1e-10, color= col_nEdm, alpha = alph, zorder= -1.1)
    ax3[1].plot(m_asn, np.sqrt(c_asn)*1e9 ,  label = r"$k_{\text{eff}}^A = k_{\text{eff}}^B$", color = "blue", lw = 2.5, ls = "--")
    ax3[1].plot(m_asn_normal, np.sqrt(c_asn_normal)*1e9 ,  label = r"$k_{\text{eff}}^A \neq k_{\text{eff}}^B$", color = "green", lw = 2.5, ls = "--")
    ax3[1].plot(m_all, np.sqrt(c_all)*1e9, color = "blue",  lw = 2.5, ls = "-.") # label = r"$k_{eff}^A = k_{eff}^B$ + GGN",
    ax3[1].plot(m_all_normal, np.sqrt(c_all_normal)*1e9 ,  color = "green", lw = 2.5, ls = "-.") # label = r"$k_{eff}^A \neq k_{eff}^B$ + GGN",  
    
    ax3[1].set_xlabel(r'$m_a$ [eV$/c^2$]')
    ax3[1].set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax3[1].legend(loc = "lower right", fontsize = 18, handlelength = 1, ncol = 2, bbox_to_anchor =(1.05,-0.05))
    ax3[1].set_xscale("log")
    ax3[1].set_yscale("log")
    ax3[1].tick_params(labelsize=14)
    ax3[1].set_xlim(1e-18, 1e-14)
    ax3[1].set_ylim(3e-16, 2e-11)
    ax3[1].annotate("(b)", (1.15e-18, 9e-12), c = "k", fontsize = 18)
    ax3[1].annotate("+ GGN", (3e-18, 0.8e-12), c = "green", fontsize = 18)
    ax3[1].annotate("+ GGN", (1.5e-18, 0.5e-13), c = "blue", fontsize = 18)
    ax2_top = ax3[1].secondary_xaxis(
        "top",
        functions=(
            lambda mass: mass * S_TO_EV / (2 * np.pi),
            lambda freq: freq * (2 * np.pi) / S_TO_EV,
        ),
    )
    ax2_top.set_xlabel(r'$f_{\text{DM}}$ [Hz]', labelpad=8)
    ax2_top.set_xscale("log")

    plt.tight_layout()
    plt.savefig("Plots/VLBAI_AICE_Future_comparison_envelope_withGGN_comp.pdf")
    plt.savefig("Plots/VLBAI_AICE_Future_comparison_envelope_withGGN_comp.svg")
    plt.show()



# plot the different noises
if noise_plot:
    # import michis data
    low_noise_data = "Data/seismic_new_velocitiy_NLNM_phase_noise_mean_and_SEM_for_1e+08_atoms.csv" 
    high_noise_data = "Data/seismic_new_velocity_NHNM_phase_noise_mean_and_SEM_for_1e+08_atoms.csv" 
    pressure_high_data = "Data/pressure_new_velocity_high_phase_noise_mean_and_SEM_for_1e+08_atoms.csv"
    pressure_low_data = "Data/pressure_new_velocity_low_phase_noise_mean_and_SEM_for_1e+08_atoms.csv"
    # temp noise data 
    dat_temp_low = np.loadtxt("Data/AtmoTempHighNoiseDualSpeciesSequence.txt")
    dat_temp_high = np.loadtxt("Data/AtmoTempLowNoiseDualSpeciesSequence.txt")

    # get the frequency and asd
    f_low, s_low, asd_low = load_csv_data2(low_noise_data, ["frequency", "mean", "ASD" ])
    f_high, s_high, asd_high = load_csv_data2(high_noise_data, ["frequency", "mean", "ASD"])
    f_p_low, p_low, _ = load_csv_data2(pressure_low_data, ["frequency", "mean", "ASD"])
    f_p_high, p_high, _ = load_csv_data2(pressure_high_data, ["frequency", "mean", "ASD"])
    
    farben = ['#4626b5', '#b12a90', '#fe4025', '#e58402', '#e5c428', '#ebeb9b', '#1e1e64']
    c_seismic = "blue"
    c_pressure = "red"
    c_temp = "orange"
    AI = Interferometer(Inf, iso)
    yb = "Yb170"
    f_test = np.logspace(-3, 0, 100)
    f_test2 = np.logspace( np.log10(0.034), 0, 100)
    w_test = 2*np.pi * f_test
    w_test2 = 2*np.pi * f_test2

    psd_high_seismic = np.sqrt(AI.numerical_noise_ggn(w_test, particle = ["Rb87", yb], type = "high", noise = "seismic"))

    psd_low_seismic = np.sqrt(AI.numerical_noise_ggn(w_test, particle = ["Rb87", yb], type = "low", noise = "seismic") )
                                        
    psd_high_atmos = np.sqrt(AI.numerical_noise_ggn(w_test2, particle = ["Rb87", yb], type = "high", noise = "atmospheric") )
                                        
    psd_low_atmos = np.sqrt(AI.numerical_noise_ggn(w_test2, particle = ["Rb87", yb], type = "low", noise = "atmospheric") )
    
    
    asn = np.sqrt(float(AI.inf_config["interferometer"]["S_phi"]))
    

    f_data = np.logspace(-3,0, 101)
    f_mid = np.zeros(100)
    delta_f = np.zeros(100)

    f_data_p = np.logspace(np.log10(0.03), np.log10(6), 101)
    f_mid_p = np.zeros(100)
    delta_f_p = np.zeros(100)
    for i in range(100):
        f_mid[i] = np.sqrt(f_data[i]*f_data[i+1])
        delta_f[i] = f_data[i+1] - f_data[i]
        f_mid_p[i] = np.sqrt(f_data_p[i]*f_data_p[i+1])
        delta_f_p[i] = f_data_p[i+1] - f_data_p[i]
    

    fig, ax = plt.subplots(figsize = (7,5))
    
    ax.fill_between(dat_temp_high[:,0], dat_temp_low[:,1] , dat_temp_high[:,1], color = c_temp, alpha = 0.3)
    ax.plot(f_test2, psd_high_atmos,  color = c_pressure, lw = 2)
    ax.plot(f_test2, psd_low_atmos,  c = c_pressure,  lw = 2)
    ax.plot(f_test, psd_high_seismic, label = r"Semi-analytic", c = c_seismic)
    ax.plot(f_mid_p, p_high / np.sqrt(delta_f_p), c = c_pressure, ls = "--")
    ax.fill_between(f_test2, psd_low_atmos, psd_high_atmos, color = c_pressure, alpha = 0.3)
    ax.plot(dat_temp_high[:,0], dat_temp_high[:,1],  color = c_temp, lw = 2)
    ax.plot(dat_temp_low[:,0], dat_temp_low[:,1],  color = c_temp,  lw = 2)
    ax.plot(f_mid_p[1:], p_low[1:]/np.sqrt(delta_f_p[1:]), color = c_pressure, ls = "--", label = r"Numerical")
    
    ax.plot(f_test, psd_low_seismic, c = c_seismic, lw = 2)
    
    ax.fill_between(f_test, psd_low_seismic, psd_high_seismic,color = c_seismic, alpha = 0.3)
    ax.plot(f_mid, s_low/np.sqrt(delta_f), color = c_seismic, ls = "--")
    ax.plot(f_mid, s_high / np.sqrt(delta_f), c = c_seismic, ls = "--")
    ax.annotate(r"Temperature", (5e-3, 1e-3), color = c_temp)
    ax.annotate(r"Pressure", (5e-2, 1e-4), color = c_pressure)
    ax.annotate(r"Seismic", (5e-2, 1e-6), c = c_seismic)
    
    ax.axhline(y=asn, color='k', linewidth=3, ls = "--")
    ax.annotate(r"VLBAI", (5e-1, 1e-4), color = "k")
    ax.axhline(y=np.sqrt(2.25e-4), color='k', linewidth=3, ls = ":")
    ax.annotate(r"VLBAI+", (5e-1, 1e-3), color = "k")
    
    ax.legend(loc = "upper center", ncol = 2, handlelength = 1, fontsize = 18, bbox_to_anchor = (0.5, 1.02))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(1e-12, 1e-1)
    ax.set_xlabel(r"$f$ [Hz]")
    ax.set_ylabel(r"$\sqrt{S_N}$ [rad/$\sqrt{\text{Hz}}]$")
    plt.tight_layout()
    plt.savefig("Plots/VLBAI_noise_PSD_comparison_new_v.pdf")
    plt.savefig("Plots/VLBAI_noise_PSD_comparison_new_v.svg")
    plt.show()


# plot noise reduced sensitivities
if reduced_sensitivity:
    
    yb = "Yb170"
    AI = Interferometer(Inf, iso)
    AI2 = Interferometer(Inf2, iso)
    AI3 = Interferometer(inf3, iso)
    AI4 = Interferometer(inf4, iso)
    AI5 = Interferometer("ConfigurationFiles/VLBAI_Normal_Sequence.yaml", iso)
    
    ylabel = r'$1/f_a$ [GeV$^{-1}$]'
    VLBAI_dual = np.sqrt(AI5.reduced_coupling_sensitivity(w_axion, AI5.dual_species_angle_approx, AI5.axion_parameters, ["Rb87", yb])) * 1e9 # convert to GeV^-1
    AI2.nB = AI2.nA
    AICE_stretch_dual = np.sqrt(AI2.reduced_coupling_sensitivity(w_axion, AI2.dual_species_angle_approx,  AI2.axion_parameters, ["Sr87", "Yb171AICE"])) * 1e9 # convert to GeV^-1
    AI3.nB = AI3.nA
    AICE_base_dual = np.sqrt(AI3.reduced_coupling_sensitivity(w_axion, AI3.dual_species_angle_approx,  AI3.axion_parameters, ["Sr87", "Yb171AICE"])) * 1e9 # convert to GeV^-1
    AI4.nB = AI4.nA
    future_dual = np.sqrt(AI4.reduced_coupling_sensitivity(w_axion, AI4.dual_species_angle_approx,  AI3.axion_parameters, ["Sr87", "Yb171AICE"])) * 1e9 # convert to GeV^-1

    buffer = 15
    m_VLBAI, VLBAI_env = AI5.get_envelope(m_axion, VLBAI_dual, buffer)
    m_AICE_base, AICE_base_env = AI2.get_envelope(m_axion, AICE_base_dual, buffer)
    m_AICE_stretch, AICE_stretch_env = AI3.get_envelope(m_axion, AICE_stretch_dual, buffer)
    m_future, future_env = AI4.get_envelope(m_axion, future_dual, buffer)

   
    
   
    fig2, ax2 = plt.subplots( figsize=(7,5) )
    
    
    
    
    ax2.plot(m_VLBAI, VLBAI_env, label= "VLBAI", c = "blue",  lw = 3, ls = "--")
    ax2.plot(m_AICE_base, AICE_base_env, lw = 3, c= "green", ls = "--", label = "AICE baseline")
    ax2.plot(m_AICE_stretch, AICE_stretch_env, c = "red", ls = "--", lw =3,  label = "AICE stretch")
    ax2.plot(m_future, future_env,  ls = "--", c = "darkorange", lw = 3, label = "Future 1km")
    ax2.text(3.2e-19, 4e-16, "VLBAI+", c = "blue", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax2.text(1e-17, 2e-15, "AICE", c = "green", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "top")
    ax2.text(3.2e-19, 1e-17, "AICE+", c = "red", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "bottom")
    ax2.text(1e-17, 2e-17, "Future 1km", c = "darkorange", fontsize = 18, rotation = 10, horizontalalignment = "left", verticalalignment = "top")
    ax2.set_xlabel(r'$m_a$ [eV$/c^2$]')
    ax2.set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax2.set_xlim(1e-18, 1e-14)
    ax2.set_ylim(1e-18, 1e-12)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.annotate("(a)", (1.15e-19, 4e-13), c = "k", fontsize = 18)
    ax2.fill_between(exclusion_m, exclusion_fa, 1e-10, color= col_nEdm, alpha = alph, zorder= -1.1)
    #ax2[0].legend(loc = "upper left", handlelength = 1, fontsize = 17, ncols = 2)
    ax3_top = ax2.secondary_xaxis(
        "top",
        functions=(
            lambda mass: mass * S_TO_EV / (2 * np.pi),
            lambda freq: freq * (2 * np.pi) / S_TO_EV,
        ),
    )
    ax3_top.set_xlabel(r'$f_{\text{DM}}$ [Hz]', labelpad=8)
    ax3_top.set_xscale("log")
    plt.tight_layout()
    plt.savefig("Plots/VLBAI_AICE_normal_sequence.pdf")
    plt.savefig("Plots/VLBAI_AICE_normal_sequence.svg")
    plt.show()

# compare VLBAI to SR, YB AICE run

# compare different isotopes
if isotope_comparison:
    AI = Interferometer(Inf, iso)
    angle_func = AI.dual_species_angle_approx
    dm_func = AI.axion_parameters
    YB_isotopes = ["Yb168", "Yb170", "Yb171", "Yb172", "Yb173", "Yb174", "Yb176"]
    Rb_isotopes = ["Rb85", "Rb87"]
    K_isotopes = ["K39", "K41"]

    yb_rb_coupling = []
    yb_k_coupling = []
    label_yb_k = []
    label_yb_rb = []
    
    YB_iso = "Yb170"
    Rb_iso = "Rb87"
    K_iso = "K41"
    Sr_iso = "Sr87"

    k_yb = float(AI.atom_config[YB_iso]["kL"])
    k_k = float(AI.atom_config[K_iso]["kL"])
    n_k = int(AI.inf_config["SPID"]["nA"])
    n_yb = int(n_k * k_k / k_yb)
    AI.nA = n_k
    AI.nB = n_yb

    k_coupling = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, [K_iso, YB_iso])) * 1e9 # convert to GeV^-1

    k_rb = float(AI.atom_config[Rb_iso]["kL"])
    n_rb = int(AI.inf_config["SPID"]["nA"])
    n_yb = int(n_rb * k_rb / k_yb)
    AI.nA = n_rb 
    AI.nB = n_yb

    rb_coupling = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, [Rb_iso, YB_iso])) * 1e9 # convert to GeV^-1

    k_sr = float(AI.atom_config[Sr_iso]["kL"])
    n_sr = int(AI.inf_config["SPID"]["nA"])
    n_yb = int(n_sr * k_sr / k_yb)
    AI.nA = n_sr 
    AI.nB = n_yb

    Li_iso = "Li7"
    sr_coupling = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, [Sr_iso, YB_iso])) * 1e9 # convert to GeV^-1

    k_li = float(AI.atom_config[Li_iso]["kL"])
    n_li = int(AI.inf_config["SPID"]["nA"])
    n_yb = int(n_li * k_li / k_yb)
    AI.nA = n_li 
    AI.nB = n_yb

    li_coupling = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, angle_func, dm_func, [Li_iso, YB_iso])) * 1e9 # convert to GeV^-1

    # calculate spid and gradiometer couplings wiht Yb as a comparison
    yb_spid = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.spid_angle, dm_func, ["Yb168", "Yb176"]))*1e9

    AI.z2 = 4.86
    AI.T = 0.74

    yb_grad = np.sqrt(AI.reduced_coupling_sensitivity(w_axion, AI.gradiometer_angle, dm_func, "Yb174"))*1e9

    fig2, ax2 = plt.subplots(figsize=(14,5), ncols =2)
   


    ax2[0].plot(m_axion, rb_coupling, label = r"Rb - Yb", lw = 2.5, color = "blue", ls = ":")
    ax2[0].plot(m_axion, k_coupling, label = r"K - Yb", lw = 2.5, color = "red", ls = "--")
    ax2[0].plot(m_axion, sr_coupling, label = r"Sr - Yb", lw = 2.5, color = "green", ls = (0, (5, 7)))
    ax2[0].plot(m_axion, li_coupling, label = r"Li - Yb", lw = 2.5, color = "darkorange", ls = "--")
    ax2[0].legend(loc = "upper left", ncol = 2, handlelength = 1)
    ax2[0].set_xscale("log")
    ax2[0].set_yscale("log")
    ax2[0].set_xlim(1e-18, 1e-14)
    ax2[0].set_ylim(1e-15, 3e-10)
    ax2_top = ax2[0].secondary_xaxis(
        "top",
        functions=(
            lambda mass: mass * S_TO_EV / (2 * np.pi),
            lambda freq: freq * (2 * np.pi) / S_TO_EV,
        ),
    )
    ax2_top.set_xlabel(r'$f_{\text{DM}}$ [Hz]',  labelpad=8)
    ax2[0].set_xlabel(r'$m_a$ [eV$/c^2$]')
    ax2[0].set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax2_top.set_xscale("log")

    ax2[1].plot(m_axion, rb_coupling, label = r"Rb - Yb ds", color = "red", ls = "--")
    
    ax2[1].plot(m_axion, yb_grad, label = r"Yb grad", color = "blue", ls = "--")
    ax2[1].plot(m_axion, yb_spid, label = r"Yb SPID", color = "green", ls = "--")
    ax2[1].annotate(r"Yb grad", (1e-17, 1e-14), color = "blue")
    ax2[1].annotate(r"Yb SPID",  (1e-17, 1e-12), color = "green")
    ax2[1].annotate(r"Rb - Yb DS",  (1e-17, 1e-10), color = "red")
    ax2[1].set_xscale("log")
    ax2[1].set_yscale("log")
    ax2[1].set_xlim(1e-18, 1e-14)
    ax2[1].set_ylim(1e-15, 3e-10)
    ax2_top2 = ax2[1].secondary_xaxis(
            "top",
            functions=(
                lambda mass: mass * S_TO_EV / (2 * np.pi),
                lambda freq: freq * (2 * np.pi) / S_TO_EV,
            ),
        )
    ax2_top2.set_xlabel(r'$f_{\text{DM}}$ [Hz]',  labelpad=8)
    ax2[1].set_xlabel(r'$m_a$ [eV$/c^2$]')
    ax2[1].set_ylabel(r'$1/f_a$ [GeV$^{-1}$]')
    ax2_top2.set_xscale("log")
    plt.tight_layout()
    plt.savefig("Plots/VLBAI_RB_K_Isotope_comparison_newASN.pdf")
    plt.savefig("Plots/VLBAI_RB_K_Isotope_comparison_newASN.svg")
    plt.show()


if plot_GGN_noise_comparison ==True:
    yb = "Yb170"
    f_test = np.logspace(-3, 0, 50)
    f_test2 = np.logspace(-2, 0, 50)
    w_test = 2*np.pi * f_test
    w_test2 = 2*np.pi * f_test
    z = [0, -1.5]
    test_seismic1 = np.zeros(shape = (len(z),len(w_test)))
    
    AI = Interferometer(Inf, iso)
   
    
    for j in range(len(z)):
        AI.z2 = z[j]
        AI.z1 = z[j]
        test_seismic1[j,:] = AI.numerical_noise_ggn(w_test, particle = ["Rb87", yb], type = "high", noise = "seismic")

    fig, ax = plt.subplots()
    
    ax.plot(f_test, np.sqrt(test_seismic1[0,:]), color = "b", label = r"seismic, $z_0 = 0$m")
    ax.plot(f_test, np.sqrt(test_seismic1[1,:]), color = "r", ls = "--", label = r"seismic, $z_0 = -1.5$m")
    ax.legend(loc = "best")
    ax.set_xscale("log")
    ax.set_yscale("log")
    
    ax.set_xlabel(r"$f$ [Hz]")
    ax.set_ylabel(r"$\sqrt{S_N}$ [rad/$\sqrt{Hz}]$")
    plt.tight_layout()
    plt.savefig("Plots/GGN_noise_comparison_partially_underground.svg")
    plt.savefig("Plots/GGN_noise_comparison_partially_underground.pdf")
    plt.show()
    
    
    