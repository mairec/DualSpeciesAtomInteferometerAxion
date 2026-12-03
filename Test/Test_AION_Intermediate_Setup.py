"""
Test script to visualize GGN noise PSD function
Plots calculated GGN PSD curves against reference data from CSV files
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


C = 2.99792458 * 1e8 # m/s
# reduced planck constant
HBAR = 6.582119569 * 1e-16 # eV s
# conversion factors from SI to natural units
M_TO_EV = 1 / (HBAR * C)
S_TO_EV = 1 / HBAR
G =  6.67430 * 1e-11 # m^3 kg^-1 s^-2
# dark matter density
RHO_DM = 0.3 * 1e15 # eV/m^-3
#RHO_DM = 0.4 * 1e15 # eV/m^-3
# material density of ground for GGN calculation
GROUND_DENSITY = 1.8 * 1e3 # kg/m^3
AIR_DENSITY = 1.3

def read_and_split_data(filename, number_of_columns, percentage_of_data=100):
    time_list_noise = list()
    acc_noise_list = list()
    pos_noise_list = list()
    pot_noise_list = list()

    # Open the file and read it line by line
    with open(filename, 'r') as file:
        for line in file:
            # Strip leading and trailing whitespace, including newline characters
            line = line.strip()
            try:
                if number_of_columns == 2:
                
                    parts = line.split(',', 1)
                    if len(parts) == 2:
                        time_list_noise.append(float(parts[0].strip()))
                        acc_noise_list.append(float(parts[1].strip()))
                        
                    elif len(parts) == 1:
                        time_list_noise.append(float(parts[0].strip()))

                    
                elif number_of_columns == 3:
                    
                    parts = line.split(',', 2)
                    if len(parts) == 3:
                        time_list_noise.append(float(parts[0].strip()))
                        acc_noise_list.append(float(parts[1].strip()))
                        pos_noise_list.append(float(parts[2].strip()))
                
                elif number_of_columns == 4:
                    
                    parts = line.split(',', 3)
                    if len(parts) == 4:
                        time_list_noise.append(float(parts[0].strip()))
                        acc_noise_list.append(float(parts[1].strip()))
                        pos_noise_list.append(float(parts[2].strip()))
                        pot_noise_list.append(float(parts[3].strip()))
                    
            except ValueError:
                continue
            
    file.close()
        
    data_length = len(time_list_noise)
    reduced_length = int(data_length * (percentage_of_data / 100))
    time_list_noise = time_list_noise[:reduced_length]
    acc_noise_list = acc_noise_list[:reduced_length]
    pos_noise_list = pos_noise_list[:reduced_length]
    pot_noise_list = pot_noise_list[:reduced_length]
    
    if number_of_columns == 2:
        return time_list_noise, acc_noise_list
    
    elif number_of_columns == 3:
        return time_list_noise, acc_noise_list, pos_noise_list
    
    elif number_of_columns == 4:
        return time_list_noise, acc_noise_list, pos_noise_list, pot_noise_list


# Configuration paths

DATA_GGN_ASN = 'Test/Data/Intermediate_design_exclusion_plot_ggn+asn.csv'
DATA_ASN_ONLY = 'Test/Data/Intermediate_design_exclusionPlot_onlyASN.csv'


def load_csv_data(filepath, names):
    """Load frequency and PSD data from CSV file"""
    data = pd.read_csv(filepath, header=None, names=names)
    return data[names[0]].values, data[names[1]].values

def test_ggn_psd(interferometer):
    """Main test function"""
    
    print("=" * 70)
    print("Testing GGN Noise PSD Function")
    print("=" * 70)
    
    # Load CSV data
    print("\n[2] Loading reference data from CSV files...")
    try:
        HIGH_NOISE_CSV = '../ULDMExclusionPlots/Plots/GGN_high_noise_model.csv'
        LOW_NOISE_CSV = '../ULDMExclusionPlots/Plots//GGN_low_noise_model.csv'
        freq_high_csv, psd_high_csv = load_csv_data(HIGH_NOISE_CSV, ['frequency', 'psd'])
        freq_low_csv, psd_low_csv = load_csv_data(LOW_NOISE_CSV, ['frequency', 'psd'])
        # Read the noise data from the file
        filename = "Data/laser_phase_noise.txt"
        frequency_list, phase_noise_psd_list = read_and_split_data(filename, 2)
        frequency_list = np.array(frequency_list)
        phase_noise_psd_list = np.array(phase_noise_psd_list)
    
    except Exception as e:
        print(f"    ✗ Error loading CSV data: {e}")
        import traceback
        traceback.print_exc()
        return

    print("Peterson Noise Comparison")
    
    # Calculate GGN PSD using the Interferometer function
    print("\n[3] Calculating GGN PSD noise using ggn_noise_psd() function...")
    try:
        print("    - Computing high noise model...")
        psd_high_calc = 2*np.array([interferometer.ggn_noise_psd(2 * np.pi * f, 'high', inf_type ="grad", particle = "Sr87") 
                                    for f in freq_high_csv])
       
        psd_low_calc = 2*np.array([interferometer.ggn_noise_psd(2 * np.pi * f, 'low', inf_type ="grad", particle =  "Sr87") 
                                   for f in freq_low_csv])
        psd_high_seismic = interferometer.numerical_noise_ggn(2*np.pi* freq_high_csv, particle = ["Sr87", "Sr87"], type = "high", noise = "seismic")
        
        psd_low_seismic = interferometer.numerical_noise_ggn(2*np.pi *  freq_low_csv, particle = ["Sr87", "Sr87"], type = "low", noise = "seismic") 
        s_w = interferometer.get_peterson_noise("high")   
        #asn = 2 * interferometer.delta_t  / (interferometer.N_atom) # in 1/Hz
    except Exception as e:
        print(f"    ✗ Error calculating GGN PSD: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create comparison plots
    print("\n[4] Creating comparison plots...")
    
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot all curves on the same plot
    ax.scatter(freq_high_csv, psd_high_csv, c = "b", label='Reference Data - High Noise', 
                alpha=0.8, marker='o')
    ax.loglog(freq_high_csv, psd_high_calc, 'b--', label='Calculated - High Noise', 
               linewidth=2.5, alpha=0.8)
    ax.loglog(freq_high_csv, psd_high_seismic/(np.pi*2), c = "b", label = "integral high noise", ls = ":")
    ax.scatter(freq_low_csv, psd_low_csv, c = "r", label='Reference Data - Low Noise', 
                alpha=0.8, marker='s')
    ax.loglog(freq_low_csv, psd_low_calc, 'r--', label='Calculated - Low Noise', 
               linewidth=2.5, alpha=0.8)
    ax.loglog(freq_low_csv, psd_low_seismic/(np.pi*2), c = "r", label = "integral low noise", ls = ":")
    
    #ax.loglog(frequency_list - laser_frequency , phase_noise_psd_list, 'g-', label='Reference Data - Laser Phase Noise',
    #           linewidth=2.5, alpha=0.8, marker='^', markersize=4, markevery=5)
    
    # Add ASN horizontal line
    #ax.axhline(y=asn, color='green', linestyle='--', linewidth=2.5, alpha=0.7, label='ASN (Atom Shot Noise)')
    
    ax.set_xlabel('Frequency [Hz]', fontsize=12, fontweight='bold')
    ax.set_ylabel('GGN PSD [m²/Hz]', fontsize=12, fontweight='bold')
    ax.set_title('GGN PSD Comparison - High and Low Noise Models', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, which='both', alpha=0.3)
    ax.grid(True, which='minor', alpha=0.1, linestyle=':')
    
    plt.tight_layout()
    #plt.savefig('Test/Plots/ggn_psd_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    """
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    ax2.loglog(frequency_list , phase_noise_psd_list,  label='Reference Data - Laser Phase Noise',
               linewidth=2.5)
    ax2.set_xlabel('Frequency [Hz]', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Laser Phase Noise PSD [rad²/Hz]', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=11, loc='best') 
    plt.savefig('Test/Plots/laser_phase_noise_psd.png', dpi=150, bbox_inches='tight')
    plt.show()
    """

def grad_psd_underground(AI, w, z0, L ):
    kappa   = 9.002e6
    T_phi = (2 * AI.n * kappa * L  *np.cos(w * AI.T) * np.sin(w * AI.T/2)**2)
    U = 343
    k = w / U
    kr = k * np.sin(7/16 * np.pi)
    kz = k * np.cos(7/16 * np.pi)
    
    gamma_p = 1.4
    p0 = 1.013 # bar
    alpha = G* AIR_DENSITY/(gamma_p * p0)
    
    bracket =  kr # (kr - np.heaviside(z0, 0.5)*2*kz * np.sin(kz * z0)* np.exp(kr *z0)
    delphi = 1/(w**2 * L) * (8*np.pi * alpha /k**2 * bracket 
    * np.exp(- kr * np.abs(z0))) * T_phi
    return delphi


def test_atmospheric_ggn_psd(AI):
    """Main test function"""
    
    print("=" * 70)
    print("Testing GGN Noise PSD Function")
    print("=" * 70)
    
    # Load CSV data
    print("\n[2] Loading reference data from CSV files...")
    try:
        HIGH_NOISE_CSV = 'Test/Data/High_noise_atmospheric_psd.csv'
        LOW_NOISE_CSV = 'Test/Data/Low_noise_atmospheric_psd.csv'
        freq_high_csv, psd_high_csv = load_csv_data(HIGH_NOISE_CSV, ['frequency', 'psd'])
        freq_low_csv, psd_low_csv = load_csv_data(LOW_NOISE_CSV, ['frequency', 'psd'])
        BOUWMAN_HIGH_NOISE_CSV = 'Data/Infrasound_pressure_GGN_Bouwman_model_high_noise.csv'
        BOUWMAN_LOW_NOISE_CSV = 'Data/Infrasound_pressure_GGN_Bouwman_model_low_noise.csv'
        freq_bouwman_high, psd_bouwman_high = load_csv_data(
            BOUWMAN_HIGH_NOISE_CSV, ['frequency', 'psd']
        )
        freq_bouwman_low, psd_bouwman_low = load_csv_data(
            BOUWMAN_LOW_NOISE_CSV, ['frequency', 'psd']
        )
    
    except Exception as e:
        print(f"    ✗ Error loading CSV data: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Calculate GGN PSD using the Interferometer function
    print("\n[3] Calculating GGN PSD noise using ggn_noise_psd() function...")
    try:
        ftest = np.logspace(-2,0, 50)
        #fmid = np.array([np.sqrt(ftest[i]*ftest[i+1]) for i in range(len(ftest)-1) ])
        #deltaf = np.array([-ftest[i] +ftest[i+1] for i in range(len(ftest)-1) ])
        z0 = -10
        deltaz = -100
        L = 100
        print("    - Computing high noise model...")
        psd_high_seismic = AI.numerical_noise_ggn(2*np.pi*freq_high_csv, particle = ["Sr87", "Sr87"], type = "high", noise = "atmospheric")
        print(" - Compute low noise model -- ")
        psd_low_seismic = AI.numerical_noise_ggn(2*np.pi *  freq_low_csv, particle = ["Sr87", "Sr87"], type = "low", noise = "atmospheric") 
        
        s1 = np.array([grad_psd_underground(AI, 2*np.pi*f,z0, L) for f in ftest])
        s2 = np.array([grad_psd_underground(AI, 2*np.pi*f,  z0 + deltaz, L) for f in ftest])
        psd_atmos_test = np.sqrt(np.abs(s1**2 - s2**2)) 
        spectral_density1 =  AI.get_bouwman_noise("high")
        spectral_density2 =  AI.get_kristofsen_noise("high")
        spectral_density3 =  AI.get_bouwman_noise("low")
        spectral_density4 =  AI.get_kristofsen_noise("low")
        psd_test_kristof_low = psd_atmos_test * spectral_density4(ftest) *1e-5
        psd_test_kristof_high = psd_atmos_test * spectral_density2(ftest) *1e-5
        psd_test_bouwman_low = psd_atmos_test * np.sqrt(spectral_density3(ftest)) *1e-5
        psd_test_bouwman_high = psd_atmos_test * np.sqrt(spectral_density1(ftest)) *1e-5
        #asn = 2 * interferometer.delta_t  / (interferometer.N_atom) # in 1/Hz
    except Exception as e:
        print(f"    ✗ Error calculating GGN PSD: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create comparison plots
    print("\n[4] Creating comparison plots...")
    
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot all curves on the same plot
    ax.scatter(freq_high_csv, psd_high_csv, c = "b", label='Reference Data - High Noise', alpha=0.8, marker='o')
    ax.scatter(freq_low_csv, psd_low_csv , c = "r", label='Reference Data - Low Noise', alpha=0.8, marker='s')

    ax.loglog(freq_high_csv, np.sqrt(psd_high_seismic), c = "b", label = "integral high noise", ls = "--")
    
    ax.loglog(freq_low_csv, np.sqrt(psd_low_seismic), c = "r", label = "integral low noise", ls = "--")
    
    ax.loglog(ftest, psd_test_kristof_low ,c ="b", alpha = 0.8, ls = ":", label = "control krsitof low")
    ax.loglog(ftest, psd_test_kristof_high,c ="r",  alpha = 0.8, ls = ":", label = "control kristof high")
    ax.loglog(ftest, psd_test_bouwman_low ,c ="b", alpha = 0.8, ls = ":", label = "control krsitof low")
    ax.loglog(ftest, psd_test_bouwman_high,c ="r",  alpha = 0.8, ls = ":", label = "control kristof high")
    ax.loglog(
        freq_bouwman_high,
        psd_bouwman_high,
        c="b",
        alpha=0.8,
        label="Reference Bouwman - High noise",
    )
    ax.loglog(
        freq_bouwman_low,
        psd_bouwman_low,
        c="r",
        alpha=0.8,
        label="Reference Bouwman - Low noise",
    )
    
    ax.set_xlabel('Frequency [Hz]', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'GGN PSD [rad/$\sqrt{Hz}$]', fontsize=12, fontweight='bold')
    ax.set_title('Atmospheric GGN PSD Comparison - High and Low Noise Models', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, which='both', alpha=0.3)
    ax.grid(True, which='minor', alpha=0.1, linestyle=':')
    
    plt.tight_layout()
    #plt.savefig('Test/Plots/ggn_psd_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    ax2.plot(freq_high_csv,psd_atmos_test_high/np.sqrt(0.13 * freq_high_csv)/psd_high_csv,  label='high noise', c  = "b")
    ax2.plot(freq_low_csv , psd_atmos_test_low/np.sqrt(0.13 * freq_low_csv)/psd_low_csv,  label='low noise', c  = "b")
    ax2.plot(freq_low_csv, 1/(np.sqrt(psd_low_seismic)/psd_low_csv), ls = "--", label = "low noise")
    ax2.plot(freq_high_csv, 1/(np.sqrt(psd_high_seismic) / psd_high_csv), ls = "--", label = "high noise")
    ax2.set_xlabel('Frequency [Hz]', fontsize=12, fontweight='bold')
    ax2.set_xlim(1e-2, 1e-1)
    ax2.set_xscale("log")
    
    ax2.legend(fontsize=11, loc='best') 
    #plt.savefig('Test/Plots/laser_phase_noise_psd.png', dpi=150, bbox_inches='tight')
    plt.show()
    
def test_coupling_function(interferometer):
    """Main test function"""
    
    print("=" * 70)
    print("Testing Coupling Function (test_statistics + coupling)")
    print("=" * 70)
    
    # Load reference data
    print("\n[2] Loading reference data from CSV files...")
    try:
        mass_ggn_asn, coupling_ggn_asn = load_csv_data(DATA_GGN_ASN, ['mass', 'coupling'])
        mass_asn_only, coupling_asn_only = load_csv_data(DATA_ASN_ONLY, ['mass', 'coupling'])
        print(f"    ✓ GGN+ASN data: {len(mass_ggn_asn)} points")
        print(f"      Mass range: {mass_ggn_asn[0]:.6e} - {mass_ggn_asn[-1]:.6e} eV")
        print(f"    ✓ ASN only data: {len(mass_asn_only)} points")
        print(f"      Mass range: {mass_asn_only[0]:.6e} - {mass_asn_only[-1]:.6e} eV")
    except Exception as e:
        print(f"    ✗ Error loading CSV data: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Calculate coupling using test_statistics + coupling functions
    print("\n[3] Calculating coupling values using Interferometer.coupling()...")
    try:
        factor = 1/(2+0.06)
        coupling_ggn_asn_calc = factor * np.array([
            interferometer.test_statistics_uldm(m, noise_type='high', asn=True, ggn=True, particle = "Sr87") 
            for m in mass_ggn_asn
        ])
        coupling_asn_only_calc = factor * np.array([
            interferometer.test_statistics_uldm(m, noise_type='high', asn=True, ggn=False, particle = "Sr87") 
            for m in mass_asn_only
        ])
        
    except Exception as e:
        print(f"    ✗ Error calculating coupling: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Compare data
    print("\n[4] Comparing calculated vs. reference data...")
    f_dm1 = mass_ggn_asn * S_TO_EV / (2 * np.pi)
    f_dm2 = mass_asn_only * S_TO_EV / (2 * np.pi)
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot both comparisons on the same plot
    ax.loglog(f_dm1, coupling_ggn_asn, 'b-', label='Reference Data - GGN+ASN', 
              linewidth=2.5, alpha=0.8, marker='o', markersize=4, markevery=3)
    ax.loglog(f_dm1, coupling_ggn_asn_calc, 'b--', label='Calculated - GGN+ASN', 
              linewidth=2.5, alpha=0.8)
    
    ax.loglog(f_dm2, coupling_asn_only, 'r-', label='Reference Data - ASN Only', 
              linewidth=2.5, alpha=0.8, marker='s', markersize=4, markevery=3)
    ax.loglog(f_dm2, coupling_asn_only_calc, 'r--', label='Calculated - ASN Only', 
              linewidth=2.5, alpha=0.8)
    
    ax.set_xlabel('DM frequency [Hz]', fontsize=12, fontweight='bold')
    ax.set_ylabel('Coupling d', fontsize=12, fontweight='bold')
    ax.set_title('Coupling Function Comparison - GGN+ASN vs ASN Only', fontsize=14, fontweight='bold')
    ax.set_ylim(1e-5, 1e-1)
    #ax.set_xlim(1e-17, 1e-13)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, which='both', alpha=0.3)
    ax.grid(True, which='minor', alpha=0.1, linestyle=':')
    
    plt.tight_layout()
    plt.savefig('Test/Plots/coupling_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
if __name__ == '__main__':
    test_ggn_psd()
    test_coupling_function()
