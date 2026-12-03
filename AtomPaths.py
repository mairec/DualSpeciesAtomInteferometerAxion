import numpy as np
import yaml
import matplotlib.pyplot as plt
from Interferometer import Interferometer
from Constants import *
inf = "ConfigurationFiles/VLBAI_10_Setup.yaml"
#inf = "ConfigurationFiles/VLBAI_Normal_Sequence.yaml"
iso = "ConfigurationFiles/Isotopes.yaml"

AI = Interferometer(inf, iso)

inf_config = AI.inf_config
atom_config = AI.atom_config
particle1 = "Rb87"
particle2 = "Yb170"

if AI.inf_config["interferometer"]["transition"] == "bragg":
    k1 =  2* 2*np.pi/float(AI.atom_config[particle1]["lambda"])
    k2 = 2 * 2*np.pi/float(AI.atom_config[particle2]["lambda"])
else: 
    k1 =   2*np.pi/float(AI.atom_config[particle1]["lambda"])
    k2 =  2*np.pi/float(AI.atom_config[particle2]["lambda"])

g = 9.81261974162877 
m0 = atom_config[particle1]["m0"] * M_u
v_k = AI.nA * k1 * HBAR_kg / m0

# test the atom paths

v0 = inf_config["SPID"]["vA"]


T = AI.T

# define the kick velocity from the keff

x0 = 0 #inf_config["interferometer"]["z1"]
t1 = np.linspace(0, T, 10000)
t2 = np.linspace(T, 2* T, 10000)
# calculate first atom path
z1RB_up = AI.x(t1, 0, v0 + v_k, x0)
z2RB_up = AI.x(t2, T, AI.v(T, 0, v0 + v_k, z1RB_up[-1])- v_k, z1RB_up[-1])
z1RB_down = AI.x(t1, 0, v0, x0)
z2RB_down = AI.x(t2, T, AI.v(T, 0, v0, z1RB_down[-1])+ v_k, z1RB_down[-1])
# calculate second atom path

v0 = inf_config["SPID"]["vB"]
m0 = atom_config[particle2]["m0"] * M_u

# define the kick velocity from the keff
v_k = AI.nB * k2 * HBAR_kg / m0
x0 = 0 #inf_config["interferometer"]["z2"]
z1Yb_up = AI.x(t1, 0, v0 + v_k, x0)
z2Yb_up = AI.x(t2, T, AI.v(T, 0, v0 + v_k, z1Yb_up[-1])- v_k, z1Yb_up[-1])
z1Yb_down = AI.x(t1, 0, v0, x0)
z2Yb_down = AI.x(t2, T, AI.v(T, 0, v0, z1Yb_down[-1])+ v_k, z1Yb_down[-1])


average_path_yb1 = (z1Yb_up + z1Yb_down)/2
average_path_yb2 = (z2Yb_up + z2Yb_down)/2
average_path_rb1 = (z1RB_up + z1RB_down)/2
average_path_rb2 = (z2RB_up + z2RB_down)/2

fig1, ax1 = plt.subplots()

ax1.plot(t1[1:], z1Yb_up[1:] - z1Yb_down[1:])
ax1.plot(t2[:-1], z2Yb_up[:-1] - z2Yb_down[:-1])
ax1.plot(t1[1:], z1RB_up[1:] - z1RB_down[1:])
ax1.plot(t2[:-1], z2RB_up[:-1] - z2RB_down[:-1])
ax1.set_yscale("log")
plt.show()


fig, ax = plt.subplots()
ax.plot(t1, z1Yb_up, c = "b", label = "Yb")
ax.plot(t2, z2Yb_up, c = "b")
ax.plot(t1, z1Yb_down, c = "b", ls = "--")
ax.plot(t2, z2Yb_down, c = "b", ls = "--")
ax.plot(t1, z1RB_up, c = "r", label = "Rb")
ax.plot(t2, z2RB_up, c = "r")
ax.plot(t1, z1RB_down, c = "r", ls = "--")
ax.plot(t2, z2RB_down, c = "r", ls = "--")
ax.plot(t1, average_path_rb1, c = "k", ls = ":", label = "average path")
ax.plot(t2, average_path_rb2, c = "k", ls = ":")
ax.plot(t1, average_path_yb1, c = "k", ls = ":")
ax.plot(t2, average_path_yb2, c = "k", ls = ":")

ax.axhline(0, c = "k")
ax.legend(loc = "best")
plt.show()

G_testRb1 = np.zeros(t1.shape)
G_testRb2 = np.zeros(t2.shape)
G_testYb1 = np.zeros(t1.shape)
G_testYb2 = np.zeros(t2.shape)
for i in range(len(t1)):
    G_testRb1[i] = AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z1RB_up[i]) -  AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z1RB_down[i])
    G_testRb2[i] = AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z2RB_up[i]) -  AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z2RB_down[i])
    G_testYb1[i] = AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z1Yb_up[i]) -  AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z1Yb_down[i])
    G_testYb2[i] = AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z2Yb_up[i]) -  AI.G_seismic(0, 1e-2*2*np.pi, 0, 0, z2Yb_down[i])

fig2, ax2 = plt.subplots()
ax2.plot(average_path_rb1, (G_testYb1 * atom_config["Yb170"]["m0"] - G_testRb1 * atom_config["Rb87"]["m0"]),c = "b", label = "difference")

ax2.plot(average_path_yb1, atom_config["Yb170"]["m0"]*G_testYb1, label = "Yb", c = "r")

ax2.plot(average_path_rb1, atom_config["Rb87"]["m0"]*G_testRb1, c = "g", label = "Rb")

ax2.legend(loc = "best")
ax2.set_xlim(-1, 1)
ax2.set_ylim(-50, 50)
ax2.set_xlabel("z")
ax2.set_ylabel("G")
plt.show()