from numpy import cosh, sinh, exp, sqrt, abs
from Constants import M_TO_EV
# define earth radius in meters
Re = 6.357e6 * M_TO_EV  #  in eV^-1 

def gue_axion_mass_charge(A, Z):
    return -0.0070 + 1e-3*(3.98/A**(1/3) + 2.22 * (A - 2*Z)**2/A**2 + 0.015*Z*(Z-1)/A**(4/3))
def axion_mass_charge(A, Z):
    return -0.0114 + 1e-3*(3.94/A**(1/3) + 2.22 * (A - 2*Z)**2/A**2 + 0.015*Z*(Z-1)/A**(4/3))

def dilaton_Mm_mass_charge(A,Z):
    return 0.093 - 0.036 / A**(1/3) - 0.02 * (A - 2* Z)**2/A**2 - 1.4e-4*Z*(Z-1)/A**(4/3)

def dilaton_deltam_mass_charge(A,Z):
    return 0.0017*(A - 2*Z)/A

def dilaton_me_mass_charge(A, Z):
    return 5.5e-4 * Z /A 

def dilaton_e_mass_charge(A, Z):
    return (-1.4 + 8.2 * Z/A + 7.7 *Z *(Z-1)/A**(4/3))*1e-4

def Psi(x):
    return 3*(x*cosh(x) - sinh(x))/x**3

def eot_wash_dilaton_m_charge(A,Z):
    return -0.036/A**(1/3) - 0.02*(A-2*Z)**2/A**2 - 1.4e-4*Z*(Z-1)/A**(4/3)

def eot_wash_dilaton_me_charge(A,Z):
    return 0.0017 * (A - 2*Z)/A

def eot_wash_dilaton_e_charge(A,Z):
    return 4.1e-4 *(A - 2*Z)/A + 7.7e-4 * Z*(Z-1)/A**(4/3)

def eot_wash_dilaton_deltam_charge(A,Z):
    return 0.0017 * (A - 2*Z)/A

def eot_wash_coupling_e(mu_exp, m_dilaton, r, Q_pt, Q_ti):
    psi = Psi(m_dilaton * Re)
    mu_m = exp(-m_dilaton * r) *(1 + m_dilaton * r) * psi * 2.7e-4 * (Q_pt - Q_ti)
    return sqrt(abs(mu_exp/ mu_m))

def eot_wash_coupling_me(mu_exp, m_dilaton, r, Q_pt, Q_ti):
    psi = Psi(m_dilaton * Re)
    mu_m = exp(-m_dilaton * r) * (1 + m_dilaton * r) * psi * 2.75e-4 * (Q_pt - Q_ti)
    return sqrt(abs(mu_exp / mu_m))

def eot_wash_coupling_m(mu_exp, m_dilaton, r, Q_pt, Q_ti):
    psi = Psi(m_dilaton * Re)
    mu= 0.0093 * (Q_pt - Q_ti) * exp(- m_dilaton * r) *(1 + m_dilaton * r) * psi
    return sqrt(abs(mu_exp/mu))

def eot_wash_coupling_deltam(mu_exp, m_dilaton, r, Q_pt, Q_ti):
    psi = Psi(m_dilaton * Re)
    mu = (Q_pt - Q_ti) * exp(-m_dilaton * r) * (1 + m_dilaton * r) * psi
    #mu_m = mu_exp * exp(m_dilaton * r) / ((1 + m_dilaton * r) * psi)
    return sqrt(abs(mu_exp/mu))

"""
print("mass charge Ca40: ", dilaton_e_mass_charge(40, 20)/1e-3, "1e-3")
print("mass charge Ca44: ", dilaton_e_mass_charge(44, 20)/1e-3, "1e-3")
print("mass charge Ca40: ", dilaton_me_mass_charge(40, 20)/1e-4, "1e-4")
print("mass charge Ca44: ", dilaton_me_mass_charge(44, 20)/1e-4, "1e-4")
print("mass charge Ca40: ", dilaton_Mm_mass_charge(40, 20)/1e-3, "1e-3")
print("mass charge Ca44: ", dilaton_Mm_mass_charge(44, 20)/1e-3, "1e-3")
print("mass charge Ca40: ", dilaton_deltam_mass_charge(40, 20)/1e-4, "1e-4")
print("mass charge Ca44: ", dilaton_deltam_mass_charge(44, 20)/1e-4, "1e-4")
"""