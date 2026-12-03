import yaml
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import quad, quad_vec
from obspy.signal.spectral_estimation import get_nhnm, get_nlnm
from pandas import read_csv
from mpmath import mp

BF = np.longdouble

def load_csv_data(filepath, names):
    """Load frequency and PSD data from CSV file"""
    data = read_csv(filepath, header=None, names=names)
    return data[names[0]].values, data[names[1]].values

from Constants import *
from calculate_mass_charges import *

class Interferometer:
    def __init__(self, inf_yaml, atom_yaml):
        """
        Initialize Interferometer with parameters from YAML configuration file.
        
        Parameters:
        -----------
        yaml_file : str
            Path to the YAML configuration file (e.g., 'AI_setup.yaml')
        """
        with open(inf_yaml, 'r') as file:
            inf_config = yaml.safe_load(file)
        
        with open(atom_yaml, 'r') as file:
            atom_config = yaml.safe_load(file)
            
        self.inf_config = inf_config
        self.atom_config = atom_config

        # Load interferometer parameters
        interferometer_params = inf_config.get('interferometer', {})
        
        self.z1 = BF(interferometer_params.get('z1'))    # First atom cloud position (m)
        self.z2 = BF(interferometer_params.get('z2'))    # Second atom cloud position (m)
        self.L = BF(interferometer_params.get('L'))      # Length of interferometer arms (m)
        self.n = BF(interferometer_params.get('n'))      # Pulse number parameter
        self.N_atom = BF(interferometer_params.get('N_atom'))  # Number of atoms
        self.T = BF(interferometer_params.get('T'))      # Total interrogation time (s)
        self.delta_t = BF(interferometer_params.get('delta_t'))  # Time step (s)
        self.T_int = BF(interferometer_params.get('T_int'))     # Integration time (s)

        self.nA = int(self.inf_config["SPID"]["nA"])
        self.nB = int(self.inf_config["SPID"]["nB"])
        self.vA = float(self.inf_config["SPID"]["vA"])
        self.vB = float(self.inf_config["SPID"]["vB"])
        
        self.resonant_mode = inf_config['interferometer']['resonant_mode']
        
        self.Q = BF(inf_config['interferometer']['number_diamonds'])
        self.S_phi = float(self.inf_config['interferometer']['S_phi'])

    def get_peterson_noise(self, type):
        if type == 'low':
            # data of peterson model with period in s, PSD in db re (m^2/s^4)/Hz
            per_nlnm, nlnm_db = get_nlnm()
            f_nlnm = 1.0 / np.asarray(per_nlnm, dtype=float)
            nlnm_db = np.asarray(nlnm_db, dtype=float)
            asd_nlnm = np.sqrt(10**(nlnm_db / 10) / ((2 * np.pi * f_nlnm)**4))
            f = interp1d(f_nlnm, asd_nlnm, kind='cubic', fill_value='extrapolate')
            return f
        elif type == 'high':
            per_nhnm, nhnm_db = get_nhnm()
            f_nhnm = 1.0 / np.asarray(per_nhnm, dtype=float)
            nhnm_db = np.asarray(nhnm_db, dtype=float)
            asd_nhnm = np.sqrt(10**(nhnm_db / 10) / (2 * np.pi * f_nhnm)**4)
            f = interp1d(f_nhnm, asd_nhnm, kind='cubic', fill_value='extrapolate')
            return f

    def get_bouwman_noise(self, type):
        if type == 'low':
            f_kris_low, asd_kris_low = load_csv_data("Data/bouwman_low_noise_pressure.csv", ["frequency", "psd"])
            kristofsen_low = interp1d(f_kris_low, asd_kris_low, kind = "slinear", fill_value='extrapolate')
            return kristofsen_low
        else:
            f_kris_high, asd_kris_high = load_csv_data("Data/bouwman_high_noise_pressure.csv", ["frequency", "psd"])
            kristofsen_high = interp1d(f_kris_high, asd_kris_high, kind = "slinear", fill_value='extrapolate')
            return kristofsen_high
            
    def get_kristofsen_noise(self, type):
        if type == 'low':
            f_kris_low, asd_kris_low = load_csv_data("Data/Kristofsen_low_noise_infrasound.csv", ["frequency", "psd"])
            kristofsen_low = interp1d(f_kris_low, asd_kris_low, kind = "spline", fill_value='extrapolate')
            return kristofsen_low
        else:
            f_kris_high, asd_kris_high = load_csv_data("Data/Kristofsen_high_noise_infrasound.csv", ["frequency", "psd"])
            kristofsen_high = interp1d(f_kris_high, asd_kris_high, kind = "spline", fill_value='extrapolate')
            return kristofsen_high
        
    def get_temp_noise(self, type):
        # returns function for atmo noise for frequency -> rad / sqrt(Hz)
        if type == 'low':
            dat = np.loadtxt("Data/AtmoTempLowNoise_new_noise_model.txt")
            asd = interp1d(dat[:,0], dat[:,1], kind = "cubic", fill_value='extrapolate')
            return asd
        else:
            dat = np.loadtxt("Data/AtmoTempHighNoise_new_noise_model.txt")
            asd = interp1d(dat[:,0], dat[:,1], kind = "cubic", fill_value='extrapolate')
            return asd
        
    def x(self, t, t0, v0, x0):
        gamma = 2.5487638770578886e-06
        g0 = 9.81261974162877 
        return v0 * (t-t0) + x0 - 1/2 *g0 *(t - t0)**2 - 1/2 *gamma*(x0*(t-t0)**2 + v0 * (t-t0)**3/3 - 1/12 * g0 * (t-t0)**4) 

    def v(self, t, t0, v0, x0):
        g0 = 9.81261974162877 
        gamma = 2.5487638770578886e-06
        return  v0 - g0 * (t- t0) - 1/2 *gamma*(2*x0*(t-t0) + v0 * (t-t0)**2 - 1/3 * g0 * (t-t0)**3) 

    def G_seismic(self, t, w, t0, v0, x0, type = None):
        z = self.x(t, t0, v0 , x0)
        cH = self.inf_config["noise"]["ggn_noise"]["c_h"]
        q = self.inf_config["noise"]["ggn_noise"]["q"]
        s = self.inf_config["noise"]["ggn_noise"]["s"]
        k = w / cH
        #return -mp.exp(- np.abs(z) * k) /k * (1 + (q**2 -1)/(q**2 + q) * (1+s**2)/(1 - s**2))
        A = (q**2-1)/q * (1+s**2)/(1-s**2)
        if z >= 0:
            return -mp.exp(- np.abs(z) * k) /k * (1 + A/(1 + q))
        else:
            # TODO: double check claude's calculation, I think there is an error in Badurina et al... 
            return -1/k * ( mp.exp(-np.abs(z)* k) + A * (
                mp.exp(-q * k * np.abs(z))/(1+q) + (mp.exp(-q * k * np.abs(z)) - mp.exp(- k * np.abs(z)))/(1-q)  ))

    
    def G_atomospheric(self, t, w, t0, v0, x0, type = None):
        z = self.x(t, t0, v0 , x0)
        U = 343 # m/s, wind velocity control again!
        k = w / U 
        theta = 7/16 * np.pi
        kr = k * mp.cos(theta)
        kz = k * mp.sin(theta)
        if z >=0:
            return (mp.exp(- kr* z) - 2 * mp.cos( kz * z)) /k**2
        elif z<0:
            return - mp.exp(- kr* np.abs(z) )/k**2

    def G_seismic_Badurina(self, t, w, t0, v0, x0, type):
        z =  self.x(t, t0, v0 , x0)
        q = self.inf_config["noise"]["ggn_noise"]["q"]
        s = self.inf_config["noise"]["ggn_noise"]["s"]
        cH = self.inf_config["noise"]["ggn_noise"]["c_h"]
        return ((1 + mp.sqrt(q/s) )* mp.exp(- w * z / cH) - 2* mp.exp(- q * w *z / cH))* cH / (q *w)

    def g_ratio_firstpulse(self, w, G, particle, type = None):
        m1 = self.atom_config[particle[0]]["m0"] 
        m2 = self.atom_config[particle[1]]["m0"]
        if self.inf_config["interferometer"]["transition"] == "bragg":
            k1 =  2*self.nA * 2*np.pi/float(self.atom_config[particle[0]]["lambda"])
            k2 = 2*self.nB * 2*np.pi/float(self.atom_config[particle[1]]["lambda"])
        else: 
            k1 =  self.nA * 2*np.pi/float(self.atom_config[particle[0]]["lambda"])
            k2 = self.nB * 2*np.pi/float(self.atom_config[particle[1]]["lambda"])
        v_k1 = k1 * HBAR_kg / (m1* M_P)
        v_k2 = k2 * HBAR_kg / (m2*M_P)
        x1 = self.z1 
        x2 = self.z2 
        v1 = self.vA
        v2 = self.vB 
        ratio = lambda t: (m1* ( G(t, w, 0, v1 + v_k1, x1, type) - G(t, w, 0, v1, x1, type) ) - 
                   m2*( G(t, w, 0, v2 + v_k2, x2, type) - G(t, w, 0, v2, x2, type)))
        return ratio

    def g_ratio_secondpulse(self, w, G, particle, type = "None"):
        m1 = self.atom_config[particle[0]]["m0"] 
        m2 = self.atom_config[particle[1]]["m0"]
        if self.inf_config["interferometer"]["transition"] == "bragg":
            k1 =  2*self.nA * 2*np.pi/float(self.atom_config[particle[0]]["lambda"])
            k2 = 2*self.nB * 2*np.pi/float(self.atom_config[particle[1]]["lambda"])
        else: 
            k1 = self.nA * 2*np.pi/float(self.atom_config[particle[0]]["lambda"])
            k2 = self.nB * 2*np.pi/float(self.atom_config[particle[1]]["lambda"])
        v_k1 = k1 * HBAR_kg / (m1* M_P)
        v_k2 = k2 * HBAR_kg / (m2* M_P)
        x1 = self.z1 
        x2 = self.z2 
        v1 = self.vA 
        v2 = self.vB 
        T = self.T
        vup1_0 = self.v(T, 0, v1 + v_k1, x1) - v_k1
        vup2_0 = self.v(T, 0, v2 + v_k2, x2) - v_k2
        v_down1 = self.v(T, 0, v1, x1) + v_k1
        v_down2 = self.v(T, 0, v2, x2) + v_k2
        ratio = lambda t: (m1* ( G(t, w, T, vup1_0, self.x(T, 0, v1 + v_k1, x1), type) - 
                                G(t, w, T, v_down1, self.x(T, 0, v1, x1), type) ) - 
                    m2*( ( G(t, w, T, vup2_0, self.x(T, 0, v2 + v_k2, x2), type) - 
                                G(t, w, T, v_down2, self.x(T, 0, v2, x2), type) )))
        return ratio

    def integrate_potential2(self, w, G, particle, type = None):
        g1 = self.g_ratio_firstpulse(w, G, particle, type)
        g2 = self.g_ratio_secondpulse(w, G, particle, type)
        T = self.inf_config["interferometer"]["T"]
        mp.ds = 30
        phiA1 = mp.quad(lambda t: g1(t) * mp.cos(w * t),[0,T])
        phiA2 = mp.quad(lambda t: g2(t) * mp.cos(w * t), [T, 2*T])
        phiB1 = mp.quad(lambda t: g1(t) * mp.sin(w * t), [0,T])
        phiB2 = mp.quad(lambda t: g2(t) * mp.sin(w * t),[T, 2*T] )

        return (phiA1 + phiA2 ), (phiB1 + phiB2)
        
    def integrate_potential(self, w, G, particle,n, v0, z0 = None, type = None):
        m0 = self.atom_config[particle]["m0"] 
        if self.inf_config["interferometer"]["transition"] == "bragg":
            keff =  2*n * 2*np.pi/float(self.atom_config[particle]["lambda"])
        else: 
            keff = n * 2*np.pi /float(self.atom_config[particle]["lambda"])
        T = self.inf_config["interferometer"]["T"]
        v_k = keff * HBAR_kg / (m0* M_P)
        if z0 is None:
            x0 = self.inf_config["interferometer"]["z1"]
        else: 
            x0 = float(z0)
        # integrate over the phase
        mp.ds = 40
        phi1 = mp.quad(lambda t:  G(t, w, 0, v0 + v_k, x0)*mp.cos(w * t) - 
                                G(t, w, 0, v0, x0)* mp.cos(w * t), [0, T])
                        
        phi12 = mp.quad(lambda t:  mp.cos(w*t) * (G(t, w, T, self.v(T, 0, v0 + v_k, x0) - v_k, self.x(T, 0, v0 + v_k, x0)) - 
                                G(t, w, T, self.v(T, 0, v0, x0) + v_k, self.x(T, 0, v0, x0))), [T, 2* T]) 
        phi2 = mp.quad(lambda t: mp.sin(w*t)*(G(t, w, 0, v0 + v_k, x0) - 
                               G(t, w, 0, v0, x0)), [0, T])
        phi22 = mp.quad(lambda t: mp.sin(w*t)*(G(t, w, T, self.v(T, 0, v0 + v_k, x0) - v_k, self.x(T, 0, v0 + v_k, x0)) - 
                                G(t, w, T, self.v(T, 0, v0, x0) + v_k, self.x(T, 0, v0, x0))), [T, 2* T]) 
        return (phi1 + phi12) * m0, (phi2 + phi22) * m0

    def numerical_noise_ggn(self, w, particle, type, noise ):
        if noise =="seismic":
            prefactor =2* np.pi*  G* GROUND_DENSITY *  M_P/HBAR_kg
            spectral_density = self.get_peterson_noise(type)
            noise = np.zeros(w.shape)
            for i in range(w.shape[0]):
                #A1, B1 = self.integrate_potential(w[i], self.G_seismic, particle[0], self.nA,
                #                                  self.inf_config["SPID"]["vA"], self.inf_config["interferometer"]["z1"])
                #A2, B2 = self.integrate_potential(w[i], self.G_seismic, particle[1], self.nB, 
                #                                  self.inf_config["SPID"]["vB"], self.inf_config["interferometer"]["z2"])
                #noise[i] = ((A1 - A2)**2 + (B1 - B2)**2) * prefactor**2 * spectral_density(w[i]/(2*np.pi))**2
                A, B = self.integrate_potential2(w[i], self.G_seismic, particle)
                noise[i] =1/4 *  (A**2 + B**2) * prefactor**2 * spectral_density(w[i]/(2*np.pi))**2
            return noise 
        elif noise == "atmospheric":
            gamma_p = 1.4
            p0 = 1.013 # bar
            prefactor = (G* AIR_DENSITY/(gamma_p * p0))*M_P/HBAR_kg * (2*np.pi)
            # use bouwman given in Pa/Hz -> don't need 1/f^2 factor
            # if kristoffsen is used, add 1/f!!!
            data_funtion = self.get_bouwman_noise(type) # bouwman noise in Pa^2 / Hz
            #data_funtion = self.get_kristofsen_noise(type) # kristofsen noise in Pa (rms amplitude!)
            
            noise = np.zeros(w.shape)
            for i in range(w.shape[0]):
                f = w[i] / (2*np.pi)
                spectral_density = (data_funtion(f)*(1e-5)**2)
                #TODO: check if the new version to calculate the noise makes sense...
                #A1, B1 = self.integrate_potential(w[i], self.G_atomospheric, particle[0], self.nA, self.inf_config["SPID"]["vA"],
                #                                   self.inf_config["interferometer"]["z1"])
                #A2, B2 = self.integrate_potential(w[i], self.G_atomospheric, particle[1], self.nB,
                #                                  self.inf_config["SPID"]["vB"],  self.inf_config["interferometer"]["z2"])
                #noise[i] = ((A1 - A2)**2 + (B1 - B2)**2) * prefactor**2 * spectral_density
                A, B = self.integrate_potential2(w[i], self.G_atomospheric, particle) 
                noise[i] = (A**2 + B**2) * prefactor**2 * spectral_density 
            return np.abs(noise) 
        elif noise == "badurina":
            s = self.inf_config["noise"]["ggn_noise"]["s"]
            prefactor =    1 / 2 *G* GROUND_DENSITY *  (1+s**2)/(1 - s**2)* M_P/HBAR_kg
            spectral_density = self.get_peterson_noise(type)
            noise = np.zeros(w.shape)
            for i in range(w.shape[0]):
                #A1, B1 = self.integrate_potential(w[i], self.G_seismic, particle[0], self.nA,
                #                                  self.inf_config["SPID"]["vA"], self.inf_config["interferometer"]["z1"])
                #A2, B2 = self.integrate_potential(w[i], self.G_seismic, particle[1], self.nB, 
                #                                  self.inf_config["SPID"]["vB"], self.inf_config["interferometer"]["z2"])
                #noise[i] = ((A1 - A2)**2 + (B1 - B2)**2) * prefactor**2 * spectral_density(w[i]/(2*np.pi))**2
                A, B = self.integrate_potential2(w[i], self.G_seismic_Badurina, particle, type)
                noise[i] = (A**2 + B**2) * prefactor**2 * spectral_density(w[i]/(2*np.pi))**2 
            return noise 


    def ggn_angle(self, w, z, particle = None, n = 1):
        s = BF(self.inf_config['noise']['ggn_noise']['s'])
        q = BF(self.inf_config['noise']['ggn_noise']['q'])
        c_h = BF(self.inf_config['noise']['ggn_noise']['c_h'])
        if particle is None: 
            print("Specify a particle")
            return None

        mom_kick = BF(self.atom_config[particle]["w0"])/( 2*np.pi*C) # 
        if n ==1:
            N = self.n 
        else: 
            N = n
        # Envelope term: min(w*T/2, 1/√2)²
        if self.inf_config['interferometer']['angle_approximation']:
            envelope = np.where(w * self.T / 2 <= 1 / np.sqrt(2), w * self.T / 2, 1 / np.sqrt(2))**2
        else:
            envelope = np.sin(w * self.T / 2)**2
        # Calculate coefficient A
        A = (N * mom_kick * 16 * np.pi * GROUND_DENSITY * G * 
            (1 + s**2) / (1 - s**2) * envelope / w**2)
        # Calculate coefficient B
        B = (-N * mom_kick * 8 * np.pi * G * GROUND_DENSITY / (q * w**2) * 
            (1 + s**2) / (1 - s**2) * (1 + np.sqrt(q/s)) * envelope)
        # Calculate phi with exponential terms
        phi = A * np.exp(-q * w * np.abs(z) / c_h) + B * np.exp(-w * np.abs(z) / c_h)
        return phi

    

    def angle_uldm(self, wa, m, particle = None, dm_func = None):
        """
        Calculate the full Phi1 function with sine oscillations.
        
        Parameters:
        -----------
        m : float
            DM mass (eV)
        wa : float
            Angular frequency contribution from DM (1/s)

        Returns:
        --------
        phi1 : float
            Phi1 angle contribution (with or without the envelope approximation)
        """
        if self.inf_config['interferometer']['angle_approximation']:
            envelope = np.where(wa * self.T  / 2 <= 1 / np.sqrt(2), 
                                wa * self.T  / 2, 
                                1 / np.sqrt(2))**2
            s = self.n * self.L / (2*C) * envelope
        else:
            s = (np.sin(wa * self.n * self.L / (2*C)) * 
             np.sin(wa * self.T / 2) * 
             np.sin(wa * (self.T  - (self.n - 1) * self.L /C ) / 2))/ wa # in unit s from wa
        
        if self.resonant_mode:
            Q = self.Q
            s = s * np.sin(Q * wa * self.T) / np.sin(wa * self.T)
        w_atom  = float(self.atom_config[particle]["w0"])
        delw = w_atom * np.sqrt(8 * np.pi * G_N * RHO_DM / M_TO_EV**3)/ m # 1 / s
        c = 8 * delw * s * np.abs(self.z1 - self.z2)/ self.L
        return c

    def spid_angle(self, w,m, DM_parameters, isotope): 
        """
            Calculate the SPID angle contribution for a given angular frequency w and a function that 
            calculates the dark matter mass and frequency charges (QMA, QMB) and the DM frequency (w_dm) based on w.
            
            Parameters:
            ----------- 
            w : float
                Angular frequency of the DM field (rad/s)
            DM_parameters : function
                A function that takes w as input and returns QMA, QMB, and w_dm
            Returns:
            --------
            spid_angle : float
                The calculated SPID angle contribution for the given w
        
        """
        angle_dm_kick = BF(self.inf_config["SPID"]["angle_dm_kick"])
        QMA, _, w_dm = DM_parameters(w,m, particle = isotope[0])
        QMB, _, _ = DM_parameters(w,m, particle = isotope[1])
        wa0 = BF(self.atom_config[isotope[0]]["w0"])
        wb0 = BF(self.atom_config[isotope[1]]["w0"])
        if self.inf_config["SPID"]["close_k"]:
            spid_prefactor = 4 * wa0 * self.n *np.abs(V_DM * angle_dm_kick * (QMA - QMB))
        else:
            spid_prefactor = 4 *  self.n *np.abs(V_DM * angle_dm_kick * (wa0 *QMA - wb0 * QMB))
        
        s = np.sin(w_dm * self.T / 2)* np.sin(w_dm /2 * (self.L /C *(self.n -1) - self.T))/w_dm

        if self.resonant_mode:
            Q = self.Q
            s = s * np.sin(Q * w_dm * self.T) / np.sin(w_dm * self.T)
        return spid_prefactor * s
    
    def dual_species_angle_approx(self, w, m, DM_parameters, isotope):
        """
        Calculate the dual species angle contribution for a given angular frequency w and a function that 
        calculates the dark matter mass and frequency charges (QMA, QMB) and the DM frequency (w_dm) based on w.
        
        Parameters:
        -----------
        w : float
            Angular frequency of the DM field (rad/s)
        DM_parameters : function
            A function that takes w as input and returns QMA, QMB, and w_dm
        isotope : list
            List containing two isotopes for dual species calculation
        
        Returns:
        --------
        dual_species_angle : float
            The calculated dual species angle contribution for the given w
        """
        angle_dm_kick = BF(self.inf_config["SPID"]["angle_dm_kick"])
        QMA, _, w_dm = DM_parameters(w,m, particle = isotope[0])
        QMB, _, _ = DM_parameters(w,m, particle = isotope[1])
        kLA = BF(self.atom_config[isotope[0]]["kL"])
        kLB = BF(self.atom_config[isotope[1]]["kL"])
        nA = self.nA
        nB = self.nB
        vA = self.vA 
        vB = self.vB 
         
        prefactor = 4  *np.abs(V_DM * angle_dm_kick * (
             nA *kLA*C *QMA*(1+ vA/V_0*1e-3) - nB *kLB *C * QMB*(1+vB/V_0*1e-3)))
        if self.inf_config["interferometer"]["transition"] =="bragg":
            prefactor = prefactor *2 # times two for keff = 2 n kL
        s = np.sin(w_dm * self.T / 2)**2 /w_dm
        if self.resonant_mode:
            Q = self.Q
            s = s * np.sin(Q * w_dm * self.T) / np.sin(w_dm * self.T)
        return prefactor * s
            
    
    def dual_species_angle(self, w, m, DM_parameters, isotope):
        """
        Calculate the dual species angle contribution for a given angular frequency w and a function that 
        calculates the dark matter mass and frequency charges (QMA, QMB) and the DM frequency (w_dm) based on w.
        
        Parameters:
        -----------
        w : float
            Angular frequency of the DM field (rad/s)
        DM_parameters : function
            A function that takes w as input and returns QMA, QMB, and w_dm
        isotope : list
            List containing two isotopes for dual species calculation
        
        Returns:
        --------
        dual_species_angle : float
            The calculated dual species angle contribution for the given w
        """
        angle_dm_kick = BF(self.inf_config["SPID"]["angle_dm_kick"])
        nA = self.nA
        nB = self.nB
        klA = BF(self.atom_config[isotope[0]]["kL"])
        klB = BF(self.atom_config[isotope[1]]["kL"])
        vA = self.vA 
        vB = self.vB 
        QMA, QWA, w_dm = DM_parameters(w,m, particle = isotope[0])
        QMB, QWB, _ = DM_parameters(w,m, particle = isotope[1])
        ma0 = BF(self.atom_config[isotope[0]]["m0"])*M_P # in kg
        mb0 = BF(self.atom_config[isotope[1]]["m0"])*M_P # in kg
        T = self.T
        L = self.L
        
        phi1 = 16 * V_DM * C /( L *w_dm**2) * np.sin(w_dm * T /2) * (
            klA* QMA*(1+vA/V_0*1e-3)* (L * nA * w_dm/(2*C)) * np.sin((L/C * nA -T)*w_dm/2) 
            - klB* QMB*(1+vB/V_0*1e-3)* (L * nB * w_dm/(2*C)) * np.sin((L/C * nB -T)*w_dm/2)
        )* angle_dm_kick
        phi2 = 64 / (L * w_dm**2) * (
            QMA * klA**2 *nA * HBAR_kg / ma0 * np.sin(L * nA * w_dm/(4*C)) * np.sin((L/C * nA -T)*w_dm/2) * np.sin((L/C * nA - 2*T)*w_dm/4)
            - QMB * klB**2 *nB * HBAR_kg / mb0 * np.sin(L * nB * w_dm/(4*C)) * np.sin((L/C * nB -T)*w_dm/2) * np.sin((L/C * nB - 2*T)*w_dm/4)
        )
        phi3 = 16 /w_dm * np.sin(T * w_dm /2)* (
            klA * QWA * np.sin(L * nA * w_dm/(2*C)) * np.sin((L/C * nA -T)*w_dm/2)
            - klB * QWB * np.sin(L * nB * w_dm/(2*C)) * np.sin((L/C * nB -T)*w_dm/2)
        )
        
        # check this factor 1/2 for Bragg again!
        s = C* (phi1 + phi2 + phi3)/2 # what is the total keff = 2 n k_L  or just n k_L?

        if self.resonant_mode:
            Q = self.Q
            s = s * np.sin(Q * w_dm * self.T) / np.sin(w_dm * self.T)
        return np.abs( s )
    
    

    def spid_gradiometer_angle(self, w,m, DM_parameters, isotope):
        grad1 = self.gradiometer_angle_extended(w,m, DM_parameters, particle = isotope[0])
        grad2 = self.gradiometer_angle_extended(w,m, DM_parameters, particle = isotope[1])

        return grad1 - grad2

    def axion_parameters(self, w,m, particle): 
        # w in rad/s
        w_dm = w * 2
        rho_dm = BF(0.4) * BF(1e15) # eV/m^3
        Z = self.atom_config[particle]["Z"]
        A = self.atom_config[particle]["A"]
        QMA_0 = axion_mass_charge(A, Z)
        QWA_0 = BF(self.atom_config[particle]["QwA"])
        QMA = QMA_0 * HBAR * rho_dm * C**3 / w**2
        QWA = QWA_0 * HBAR * rho_dm * C**3 / w**2
        return QMA, QWA,  w_dm
       
    def dilaton_parameters(self, w, m , particle, coupling = "m"):
        # w is given in rad /s 
        A = self.atom_config[particle]["A"]
        Z = self.atom_config[particle]["Z"]
        rho_dm = BF(0.4) * BF(1e15) # eV/m^3
        prefactor = np.sqrt(BF(8) * np.pi * G_N * rho_dm  / M_TO_EV**BF(3))/ (w ) * S_TO_EV
        if coupling == "m":
            Qm = dilaton_Mm_mass_charge(A, Z)
            Qw = BF(self.atom_config[particle]["Qwdm"])
        elif coupling == "me":
            Qm = dilaton_me_mass_charge(A, Z)
            Qw = 1
        elif coupling == "e":
            Qm = dilaton_e_mass_charge(A, Z)
            Qw = BF(self.atom_config[particle]["Qwde"])
        elif coupling == "deltam":
            Qm = dilaton_deltam_mass_charge(A, Z)
            Qw = BF(self.atom_config[particle]["Qwdeltam"])
        else:
            print("Invalid coupling type. Choose from 'm', 'me', 'e', or 'deltam'.")
            return 0
        return prefactor* Qm, prefactor * Qw, w
        
    def uldm_parameters(self, w, m,  particle_void = None):
        delw = np.sqrt(BF(8) * np.pi * G_N * RHO_DM / M_TO_EV**3)/ m # 1 / s
        if self.inf_config["ULDM"]["dme"] == True:
            return delw, delw , w 
        elif self.inf_config["ULDM"]["de"] == True:
            return 2*delw, 2*delw, w 
        else: 
            print("set dme or de to true to calculate the DM electron or DM photon coupling ")
            return 0 
    
    def gradiometer_angle(self, w,m, DM_parameters, particle = None):
        if particle is None: 
            print("Specify a particle")
            return None
        _, QWA, wDM = DM_parameters(w,m, particle)
        w_atom = float(self.atom_config[particle]["w0"])
        prefactor = 8 *  w_atom/wDM * np.abs(self.z2 - self.z1) / self.L *np.abs(QWA) *np.sin(self.n * self.L * wDM /(2 * C))
        if self.resonant_mode:
            Q = self.Q
            prefactor = prefactor * np.sin(Q * wDM * self.T) / np.sin(wDM * self.T)
        return prefactor  * np.sin(wDM * self.T / 2)* np.sin(wDM/2 * (self.L/C*(self.n-1)-self.T))
    
    def gradiometer_angle_extended(self, wdm,m, DM_parameters, particle = None):
        if particle is None: 
            print("Specify a particle")
            return None
        w_atom = self.atom_config[particle]["w0"]
        vk0 = w_atom / S_TO_EV/(BF(self.atom_config[particle]["m0"])*M_u_EV)
        v_0 = V_0 * BF(1e3) /C 
        
        QMA, QWA, w = DM_parameters(wdm,m, particle)
        prefactor = BF(4) * w_atom * np.abs(self.z2 - self.z1)  * np.sin(BF(1)/BF(2) * w* (self. L /C * (-BF(1)+self.n)- self.T)) * C / (self.L**2 * w**2 )
        factor1 = np.sin(self.n* w * self.L / (BF(2)*C))*( self.L/C * w * (BF(2) * QMA *v_0**2 - QWA *v_0**BF(2) + BF(2) *QWA)* np.sin(self.T * w /BF(2)) -
                                 BF(2)* v_0 * vk0 *(QMA - QWA)*np.cos(self.T * w /BF(2)))
        factor2 = self.L /C * self.n * v_0 * vk0 *(QMA - QWA)*np.cos(BF(1)/BF(2) * w * (self.n * self.L/C - self.T))
        return prefactor*(factor1 + factor2)
    
    def signal_psd(self, m, vrel, angle_func, DM_parameters, particle= None):
        A_a = np.abs(angle_func(vrel*m*S_TO_EV, m, DM_parameters, particle))

        delta_v =  BF(2)* np.pi/ ((V_0*BF(1e3)/C)* self.T_int * S_TO_EV*m) *C *BF(1e-3) # in km/s
        v_k = np.sqrt(BF(2.0) * (vrel - BF(1.0))) * C* BF(1e-3) # in km/s
        # Use quad_vec for array bounds, quad for scalar bounds
        if np.ndim(v_k) == 1:
            
            F, _ = quad(f_dm, BF(v_k[0] - delta_v/BF(2)), BF(v_k[0] + delta_v/BF(2)))
            if np.isnan(F):
                print("NaN in F calculation for m: ", m, " set F to 2")
                F = 2
            
        else:
            F= np.array([quad_vec(f_dm, v_k_i - delta_v/2, v_k_i + delta_v/2) for v_k_i in v_k])[:,0]
        
        S_k = self.T_int / 4  *  A_a**2 * F # in s
        return S_k

    def uldm_signal_psd(self, m, vrel, particle):
        """
        Calculate the ULDM signal power spectral density (PSD) at DM mass m.
        
        Parameters:
        -----------
        m : float
            DM mass (eV)
        vrel : float or np.ndarray
            Relative velocity (can be scalar or array) in units of c
        
        Returns:
        --------
        psd_uldm : float or np.ndarray
            ULDM signal PSD at DM mass m in 1/Hz
        """
        
        A_a = self.angle_uldm(m, vrel*m * S_TO_EV, particle) # use S_to_ev to calculate ev into 1/s, A_a should be in 1/eV
        
        delta_v =  BF(2)* np.pi/ ((V_0*BF(1e3)/C)* self.T_int * S_TO_EV*m) *C *BF(1e-3) # in km/s
        v_k = np.sqrt(BF(2.0) * (vrel - BF(1.0))) * C* BF(1e-3) # in km/s
        # Use quad_vec for array bounds, quad for scalar bounds
        if np.ndim(v_k) == 0:
            F, _ = quad(f_dm, BF(v_k - delta_v/BF(2)), BF(v_k + delta_v/BF(2)))
        else:
            F= np.array([quad_vec(f_dm, v_k_i - delta_v/2, v_k_i + delta_v/2) for v_k_i in v_k])[:,0]
        
        S_k = self.T_int / 4  *  A_a**2 * F # in s
        return S_k
    
    def reduced_coupling_sensitivity(self, w, angle_func, DM_parameters, particle = None):
        SNR = 1
        S_phi = self.S_phi
        T_int = float(self.T_int)
        sigma_dm = 5e-4
        tau = ( 2 * np.pi / w ) /sigma_dm**2  # coherence time of DM field
        m = w / S_TO_EV
        X = np.abs(angle_func(w, m, DM_parameters, particle))
        T_eff = np.where(T_int < tau, T_int/2.7**2 , np.sqrt(T_int * tau)) 
        
        return np.sqrt(SNR * S_phi / T_eff)/X
    
    def reduced_coupling_with_noise(self, w, angle_func, DM_parameters,
                                     particle = None, asn = True, seismic = False,
                                       atmos = False, temp = False, noise_type = "low", temp_data = None):
        SNR = 1
        S_phi = self.inf_config['interferometer']['S_phi']
        T_int = self.T_int
        sigma_dm = 5e-4
        tau = ( 2 * np.pi / w ) /sigma_dm**2  # coherence time of DM field
        m = w / S_TO_EV
        X = np.abs(angle_func(w, m, DM_parameters, particle))
        
        T_eff = np.where(T_int < tau, T_int/2.7**2 , np.sqrt(T_int * tau)) 
        S_n = np.zeros(w.shape)
        if temp:
            dat = np.loadtxt(temp_data)
            asd = interp1d(dat[:,0], dat[:,1], kind = "cubic", fill_value='extrapolate')
            S_n += asd(w / (2*np.pi))**2
        if asn:
           
            asn = float(S_phi)
            S_n += np.ones(w.shape) * asn
        if seismic:
            S_seismic = self.numerical_noise_ggn(w, particle, noise_type, "seismic")
            S_n += S_seismic
        if atmos:
            S_atmos = self.numerical_noise_ggn(w, particle, noise_type, "atmospheric")
            S_n += S_atmos
        

        return np.sqrt(SNR * S_n / T_eff)/X

    def ggn_noise_psd(self, w, noise_type, inf_type = "grad", particle = None):
        """
        Calculate the gravity gradient noise power spectral density (PSD) at frequency w.
        
        Parameters:
        -----------
        w : float or np.ndarray
            Angular frequency (rad/s)
        
        Returns:
        --------
        psd_ggn : float or np.ndarray
            Gravity gradient noise PSD at frequency w in 1/Hz
        """
        if inf_type =="grad":
            phi1 = self.ggn_angle(w, self.z1, particle)
            phi2 = self.ggn_angle(w, self.z2, particle)
            del_phi = phi1-phi2
        elif inf_type =="spid":
           
            phi1 = self.ggn_angle(w, self.z1, particle[0])
            phi2 = self.ggn_angle(w, self.z1, particle[1])
            del_phi= phi1-phi2
        elif inf_type == "w_dual":
           
            phi1 = self.ggn_angle(w, self.z1, particle[0], self.nA)
            phi2 = self.ggn_angle(w, self.z2, particle[1], self.nB)
            del_phi = (phi1 - phi2)
            
        else:
            print("chose a different interferomter type in the noise profile")
            del_phi = 0
        
        s_w = self.get_peterson_noise(noise_type)
        
        return (del_phi)**2 * s_w(w/(2 * np.pi))**2 *np.pi/4

    def test_statistics_badurina(self, m, angle_func, DM_parameters, particle = None, inf_type = "grad", 
                                 noise_type = None, asn = None, seismic = None, laser = None, atmos = None):
        if noise_type is None:
            noise_type = self.inf_config['noise']['ggn_noise']['type']
        if asn is None:
            asn = self.inf_config['noise']['include_asn']
        if seismic is None:
            seismic = self.inf_config['noise']['include_ggn']
        q = BF(0.0)
        
        # Calculate velocity range
        delta_v = BF(2) * np.pi / (V_0 * BF(1e3) * M_TO_EV * self.T_int * m) # in units of c
        v_range = np.arange(BF(0), V_ESC * BF(1e3) / C, delta_v) # in untits of c
        v_rel_range = v_range**2 + BF(1.0) # in units of c
       
        # Pre-compute ASN noise
        asn_noise = self.delta_t / self.N_atom
        if inf_type == "w_dual" or inf_type == "VLBAI":
            if laser is None:
                laser = self.inf_config['noise']['laser_noise']
        else:
            laser = False
        laser_noise = BF(self.inf_config['interferometer']['laser_noise_density'])
        w = v_rel_range * m * S_TO_EV
        w2 = np.array(w)
        # Accumulate test statistics
        if asn and not seismic and not laser and not atmos:
            q = - np.sum(self.signal_psd(m, v_rel_range, angle_func, DM_parameters, particle)**2) / asn_noise**2 
        elif seismic and not asn and not laser and not atmos:
            
            if inf_type =="VLBAI":
                seismic = self.numerical_noise_ggn(w2, particle, noise_type, "seismic")
            else:
                seismic = self.ggn_noise_psd(w,noise_type, inf_type, particle )
            q = -np.sum(self.signal_psd(m, v_rel_range, angle_func, DM_parameters, particle)**2 / 
                       seismic**2)
        elif asn and seismic and laser and not atmos:
            if inf_type =="VLBAI":
                
                seismic = self.numerical_noise_ggn(w2, particle, noise_type, "seismic")
            else:
                seismic = self.ggn_noise_psd(w, noise_type, inf_type, particle )
            q = -np.sum(self.signal_psd(m, v_rel_range, angle_func, DM_parameters, particle)**2 / 
                       (seismic + asn_noise + laser_noise)**2)
        elif asn and seismic and not laser and not atmos:
            if inf_type =="VLBAI":
                seismic = self.numerical_noise_ggn(w2, particle, noise_type, "seismic")
            else:
                seismic = self.ggn_noise_psd(w, noise_type, inf_type, particle )
            q = -np.sum(self.signal_psd(m, v_rel_range, angle_func, DM_parameters, particle)**2 / 
                       (seismic + asn_noise)**2)
        elif asn and seismic and atmos and not laser:
            atmos = self.numerical_noise_ggn(w2, particle, noise_type, "atmospheric")
            if inf_type =="VLBAI":
                seismic = self.numerical_noise_ggn(w2, particle, noise_type, "seismic")
            else:
                seismic = self.ggn_noise_psd(w, noise_type, inf_type, particle )
            #self.signal_psd(m, v_rel_range, self.phase_gravitiy_VLBAI, DM_parameters, particle)
            q = -np.sum(self.signal_psd(m, v_rel_range, angle_func, DM_parameters, particle)**2 / 
                       (seismic + asn_noise + atmos)**2)
        elif asn and laser and not seismic and not atmos:
            q = - np.sum(self.signal_psd(m, v_rel_range, angle_func, DM_parameters, particle)**2) / (asn_noise + laser_noise)**2 
        tau_c = BF(2) * np.pi / (((V_0 * BF(1e3)) / C)**2 * m)
        
        if self.T_int * S_TO_EV > tau_c:
            q_factor = Q_TEST_STATISTICS1
        else:
            q_factor = Q_TEST_STATISTICS2
        
        coupling_coeff = (q_factor / q)**(1/4)
        return coupling_coeff
    

    def test_statistics_uldm(self, m, noise_type= None, asn=None, ggn=None, particle = None):
        """
        Calculate the test statistics q for ULDM coupling strength.
        
        Parameters:
        -----------
        m : float
            DM mass (eV)
        noise_type : str
            'high' or 'low' (default defined in YAML config)
        asn : bool
            Include Atom Shot Noise (default defined in YAML config)
        ggn : bool
            Include Gravity Gradient Noise (default defined in YAML config)
        
        Returns:
        --------
        q : float
            Test statistics value
        """

        if noise_type is None:
            noise_type = self.inf_config['noise']['ggn_noise']['type']
        if asn is None:
            asn = self.inf_config['noise']['include_asn']
        if ggn is None:
            ggn = self.inf_config['noise']['include_ggn']
        q = BF(0.0)
        
        # Calculate velocity range
        delta_v = BF(2) * np.pi / (V_0 * BF(1e3) * M_TO_EV * self.T_int * m) # in units of c
        v_range = np.arange(BF(0), V_ESC * BF(1e3) / C, delta_v) # in untits of c
        v_rel_range = v_range**2 + BF(1.0) # in units of c
        # Pre-compute ASN noise
        asn_noise = self.delta_t / self.N_atom
        
        # Accumulate test statistics
        if asn and not ggn:
            q = - np.sum(self.uldm_signal_psd(m, v_rel_range, particle)**2) / asn_noise**2 
        elif ggn and not asn:
            q = -np.sum(self.uldm_signal_psd(m, v_rel_range, particle)**2 / 
                       self.ggn_noise_psd(2 * np.pi * v_rel_range * m, noise_type, particle = particle)**2)
        elif asn and ggn:
            q = -np.sum(self.uldm_signal_psd(m, v_rel_range, particle)**2 / 
                       (self.ggn_noise_psd( v_rel_range * m * S_TO_EV, noise_type, particle = particle) + asn_noise)**2)
        
        tau_c = BF(2) * np.pi / (((V_0 * BF(1e3)) / C)**BF(2) * m)
        
        if self.T_int * S_TO_EV > tau_c:
            q_factor = Q_TEST_STATISTICS1
        else:
            q_factor = Q_TEST_STATISTICS2
        
        coupling_coeff = (q_factor / q)**(1/4)
        return coupling_coeff
    
    def dilaton_exclusion(self, dilaton_coupling, m_axion):
        mu_exp = BF(9.1e-15)
        mu_exp2 = BF(-(1+27)) * BF(1e-15)
        r = BF(7e6) * M_TO_EV # in eV^-1
        
        if dilaton_coupling == "m":
            Q_ti2 = BF(-10.42e-3)
            Q_ti = BF(-10.52e-3)
            Q_pt = BF(-7.83e-3)
            return eot_wash_coupling_m(mu_exp2, m_axion, r, Q_pt, Q_ti)
        elif dilaton_coupling == "me":
            Q_ti2 = BF(-2.24e-5)
            Q_ti = BF(-5.30e-5)
            Q_pt = BF(-2.17e-5)
            return eot_wash_coupling_me(mu_exp2, m_axion, r, Q_pt, Q_ti)
        elif dilaton_coupling == "e":
            Q_ti2 = BF(2.01e-3)
            Q_ti = BF(3.92e-3)
            Q_pt = BF(1.98e-3)
            return eot_wash_coupling_e(mu_exp2, m_axion, r, Q_pt, Q_ti)
            
        elif dilaton_coupling == "deltam":
            Q_ti2 = BF(1.38e-4)
            Q_ti = BF(3.28e-4)
            Q_pt = BF(1.34e-4)
            return eot_wash_coupling_deltam(mu_exp2, m_axion, r, Q_pt, Q_ti)
        else:        
            print("Invalid coupling type. Choose from 'm', 'me', 'e', or 'deltam'.")
            return 0

    def hl_envelopes_idx(self, s, dmin=1, dmax=1, split=False):
        s = np.array(s)

        # locals min      
        lmin = (np.diff(np.sign(np.diff(s))) > 0).nonzero()[0] + 1 
        # locals max
        lmax = (np.diff(np.sign(np.diff(s))) < 0).nonzero()[0] + 1

        if split:
            # s_mid is zero if s centered around x-axis or more generally mean of signal
            s_mid = np.mean(s) 
            # pre-sorting of locals min based on relative position with respect to s_mid 
            lmin = lmin[s[lmin]<s_mid]
            # pre-sorting of local max based on relative position with respect to s_mid 
            lmax = lmax[s[lmax]>s_mid]

        # global min of dmin-chunks of locals min 
        lmin = lmin[[i+np.argmin(s[lmin[i:i+dmin]]) for i in range(0,len(lmin),dmin)]]
        # global max of dmax-chunks of locals max 
        lmax = lmax[[i+np.argmax(s[lmax[i:i+dmax]]) for i in range(0,len(lmax),dmax)]]

        return lmin,lmax
    def get_envelope(self, mass, signal, buffer = 10):
        envelope_indices_min, envelope_indices_max = self.hl_envelopes_idx(signal)
        min2, max2 = self.hl_envelopes_idx(signal[envelope_indices_min])
        envelope_indices_min = np.delete(envelope_indices_min, max2)
        interpol = np.poly1d(np.polyfit(np.log10(mass[envelope_indices_min]), np.log10(signal[envelope_indices_min]), deg=1))   
        envelope = np.append(signal[1:envelope_indices_max[0]-buffer], 10**interpol(np.log10(mass[envelope_indices_min])))
        mass_envelope = np.append(mass[1:envelope_indices_max[0]- buffer], mass[envelope_indices_min])
        return mass_envelope, envelope

