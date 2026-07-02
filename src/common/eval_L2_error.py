#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
Evaluate L2 error
"""

import os, sys; sys.path.append('../src/common')
import logging
import toml

import numpy as np
#import matplotlib
#matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import mpl_toolkits.axes_grid1

from util import read_input
from parameter import Parameter
from preprocess import preprocess

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

nproc = 1
rank = 0

# Make required directory
dirpath_output = '../results/eval_L2_error'
dirpath_img = '../img/eval_L2_error'
dirpath_log = '../log/eval_L2_error'
os.makedirs(dirpath_output, exist_ok=True)
os.makedirs(dirpath_img, exist_ok=True)
os.makedirs(dirpath_log, exist_ok=True)

param = Parameter(fpath_param)

if param.loglevel == 'DEBUG':
    level_ = logging.DEBUG
elif param.loglevel == 'INFO':
    level_ = logging.INFO
elif param.loglevel == 'WARNING':
    level_ = logging.WARNING
elif param.loglevel == 'ERROR':
    level_ = logging.ERROR
elif param.loglevel == 'CRITCAL':
    level_ = logging.CRITCAL

logging.basicConfig(filename=os.path.join(dirpath_log, 'log.{0:06d}'.format(rank)), filemode='w', level=level_)
logger = logging.getLogger(__name__)

preprocess(param)

########################################
# Load flow field
########################################

# Xorg: Original flow field
Xorg = read_input(param.step_sta, param.step_end, param.step_spc, param.xend-param.xsta, param.yend-param.ysta, param.ncellsz, param.ndim, dirpath=param.dirpath_flowfield[0])

Xorg = Xorg[...,1:]

# Xrec: Reconstructed flow field
Xrec = read_input(param.step_sta, param.step_end, param.step_spc, param.xend-param.xsta, param.yend-param.ysta, param.ncellsz, param.ndim, dirpath=param.dirpath_flowfield[1])

L2 = ((Xrec-Xorg)**2).mean()
print("L2 error: {0}".format(L2))

print('Output image of field of L2 norm')
for q in range(param.ndim):
    plt.figure()
    fig, axes = plt.subplots(1, 1, sharey=True)
    if param.ndim == 2:
        mappable = plt.imshow((((Xrec[:,:,:,q]-Xorg[:,:,:,q])**2).sum(axis=0) / Xorg.shape[0]).T, vmin=0.00, vmax=0.3 ,cmap=cm.hot_r)
    elif param.ndim == 3:
        if q == 2:
            mappable = plt.imshow((((Xrec[:,:,int(Xrec.shape[2]/2),:,q]-Xorg[:,:,int(Xorg.shape[2]/2),:,q])**2).sum(axis=0) / Xorg.shape[0]).T, vmin=0.00, vmax=0.03 ,cmap=cm.hot_r)
        else:
            mappable = plt.imshow((((Xrec[:,:,:,int(Xrec.shape[3]/2),q]-Xorg[:,:,:,int(Xorg.shape[3]/2),q])**2).sum(axis=0) / Xorg.shape[0]).T, vmin=0.00, vmax=0.03 ,cmap=cm.hot_r)
    divider = mpl_toolkits.axes_grid1.make_axes_locatable(axes)
    cax = divider.append_axes('right', '5%', pad='3%')
    fig.colorbar(mappable, ax=axes, cax=cax)
    fname = 'L2norm_{0}.png'.format(param.list_qname[q])
    plt.savefig(os.path.join(dirpath_img, fname))

print('Output image of time series of L2 norm')
plt.figure()
fig, axes = plt.subplots(1, 1, sharey=True)
if param.ndim == 2:
    axes.plot([param.step_spc * x for x in range(Xorg.shape[0])], ((Xrec-Xorg)**2).mean(axis=(1,2,3)))
elif param.ndim == 3:
    axes.plot([param.step_spc * x for x in range(Xorg.shape[0])], ((Xrec-Xorg)**2).mean(axis=(1,2,3,4)))
axes.set_ylim(bottom=0.00)
axes.set_ylim(top=0.02)
axes.grid()
axes.set_xlabel('Time step')
axes.set_ylabel('L2 error')
fname = 'L2norm_timeseries.png'
plt.savefig(os.path.join(dirpath_img, fname))

print('Output numpy array of time series of L2 norm')
if param.ndim == 2:
    ((Xrec-Xorg)**2).mean(axis=(1,2,3)).tofile(os.path.join(dirpath_output, 'L2norm_timeseries.ary'))
elif param.ndim == 3:
    ((Xrec-Xorg)**2).mean(axis=(1,2,3,4)).tofile(os.path.join(dirpath_output, 'L2norm_timeseries.ary'))
