#!/usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""

"""

import os, sys; sys.path.append('../src/common')

import numpy as np
import matplotlib.pyplot as plt
import toml

from util import read_input
from parameter import Parameter
from preprocess import preprocess

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

param = Parameter(fpath_param)
preprocess(param)

# Make required directory
dirpath_img = '../img/evaluate_strouhal_number'
os.makedirs(dirpath_img, exist_ok=True)

########################################
# Parameters
########################################

D = 1                   # Characteristic length
U = 1                   # Characteristic velocity
n = 8                   # Window size of moving average
dt = 5e-3               # Time step size of original simulation
out_freq = 50           # Output frequency in number of timesteps
spacing = dt * out_freq # Time spacing of snapshots in seconds

########################################
# Main
########################################

#---------------------------------------
# Load flow field
#---------------------------------------

# Xorg: Original flow field
Xorg = read_input(param.step_sta, param.step_end, param.step_spc, param.end1-param.sta1, param.end2-param.sta2, param.ncellsz, param.ndim, dirpath=param.dirpath_flowfield)
#print('Shape of Xorg = {0}'.format(Xorg.shape))

#---------------------------------------
# Extract velocity V
#---------------------------------------
shape = Xorg.shape
V = Xorg[:, shape[1] * 3 // 4, shape[2] // 2, shape[3] // 2, 1]
W = Xorg[:, shape[1] * 3 // 4, shape[2] // 2, shape[3] // 2, 2]
#print('Shape of V = {0}'.format(V.shape))
#print('V = {0}'.format(V))

#---------------------------------------
# Calculate normalized value
#---------------------------------------
Vmin = V.min()
Vmax = V.max()
Wmin = W.min()
Wmax = W.max()

V_aster = (V - Vmin) / (Vmax - Vmin)
W_aster = (W - Wmin) / (Wmax - Wmin)
#print('V_aster = {0}'.format(V_aster))
#V_aster.tofile('V_aster.ary')

#---------------------------------------
# Calculate moving average
#---------------------------------------
a = np.ones(n) / n
V_aster_mmean = np.convolve(V_aster, a)
W_aster_mmean = np.convolve(W_aster, a)

plt.plot([spacing * x for x in range(len(V_aster_mmean))], V_aster_mmean)
plt.grid()
plt.hlines(0.5, 0, 5e-3 * 50 * len(V_aster_mmean))
plt.xlabel('Time [sec.]')
plt.ylabel('Normarized flow velocity v')
fname = 'time_series_normarized_v.png'
plt.savefig(os.path.join(dirpath_img, fname))

plt.figure()
plt.plot([spacing * x for x in range(len(W_aster_mmean))], W_aster_mmean)
plt.grid()
plt.hlines(0.5, 0, 5e-3 * 50 * len(W_aster_mmean))
plt.xlabel('Time [sec.]')
plt.ylabel('Normarized flow velocity w')
fname = 'time_series_normarized_w.png'
plt.savefig(os.path.join(dirpath_img, fname))

#---------------------------------------
# Evaluate period of oscillation
#---------------------------------------
val_pre = V_aster_mmean[0]
lst_freq = []
flag_in = False
for i, val in enumerate(V_aster_mmean):
    time = spacing * i
    if val_pre < 0.5 and val >= 0.5:
        if flag_in:
            time_end = time
            lst_freq.append(time_end - time_sta)
            time_sta = time
        else:
            time_sta = time
        flag_in = True
    val_pre = val

#---------------------------------------
# Calculate physical quantity
#---------------------------------------
T = np.array(lst_freq).mean()
f = 1 / T
St = f * D / U

print("**** Evaluated by v on X-Y plane ****")
print("Period of oscillation   T = {0} [s]".format(T))
print("Frequency               f = {0} [Hz]".format(f))
print("Characteristic length   D = {0} [m]".format(D))
print("Characteristic velocity U = {0} [m/s]".format(U))
print("Strouhal number        St = {0}".format(St))

#---------------------------------------
# Evaluate period of oscillation
#---------------------------------------
val_pre = W_aster_mmean[0]
lst_freq = []
flag_in = False
for i, val in enumerate(W_aster_mmean):
    time = spacing * i
    if val_pre < 0.5 and val >= 0.5:
        if flag_in:
            time_end = time
            lst_freq.append(time_end - time_sta)
            time_sta = time
        else:
            time_sta = time
        flag_in = True
    val_pre = val

#---------------------------------------
# Calculate physical quantity
#---------------------------------------
T = np.array(lst_freq).mean()
f = 1 / T
St = f * D / U

print("**** Evaluated by w on X-Z plane ****")
print("Period of oscillation   T = {0} [s]".format(T))
print("Frequency               f = {0} [Hz]".format(f))
print("Characteristic length   D = {0} [m]".format(D))
print("Characteristic velocity U = {0} [m/s]".format(U))
print("Strouhal number        St = {0}".format(St))
