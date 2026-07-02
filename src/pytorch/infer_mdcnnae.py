#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""
Inference script for MD-CNN-AE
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

import torch

from network import *
from util import read_input
from parameter import Parameter
from preprocess import preprocess
from network import *

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

# Make required directory
dirpath_input = '../results/xmean'
dirpath_img = '../img/infer_mdcnnae'
dirpath_output = '../results/infer_mdcnnae'
os.makedirs(dirpath_img, exist_ok=True)
os.makedirs(dirpath_output, exist_ok=True)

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

logging.basicConfig(filename='{0}_infer'.format(param.logfilename), filemode='w', level=level_)
logger = logging.getLogger(__name__)

preprocess(param)

########################################
# Load flow field
########################################

width = param.xend-param.xsta
height = param.yend-param.ysta
depth = param.zend-param.zsta
logger.debug('width = {0}, height = {1}, depth = {2}'.format(width, height, depth))

# Xorg: Original flow field
Xorg = read_input(param.step_sta, param.step_end, param.step_spc, param.xend-param.xsta, param.yend-param.ysta, param.zend-param.zsta, param.ndim, dirpath=param.dirpath_flowfield)
if (Xorg.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
    Xorg = Xorg[:,:,:,:,1:]

# Input Xmean
# Xmean: Time mean value of original flow field
print('Load Xmean ...')
with open(os.path.join(dirpath_input, 'xmean.ary'), 'rb') as f:
    if param.ndim == 2:
        Xmean = np.fromfile(f, np.float32).reshape(width, height, -1)
    elif param.ndim == 3:
        Xmean = np.fromfile(f, np.float32).reshape(width, height, depth, -1)

if (Xmean.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
    Xmean = Xmean[...,1:]

# X: fluctuation component of flow field (Eq.10)
X = Xorg - Xmean

# Convert 3D data to 2D
if param.ndim == 3:
    if param.enable_3DAS2D:
        X = X.transpose(0,1,2,4,3).reshape(X.shape[0], width, height, -1)

# Transpose input data to fit to model
if param.ndim == 3 and param.enable_3DAS2D == False:
    X_ = X.transpose(0, 4, 1, 2, 3)
else:
    X_ = X.transpose(0, 3, 1, 2)

if param.ndim == 2:
    model = MDCNNAE(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, use_vae=param.use_vae)
elif param.ndim == 3:
    if param.enable_3DAS2D:
        model = MDCNNAE3DAS2D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth), use_vae=param.use_vae)
        #model = CCNNAE3DAS2D(use_pressure=param.use_pressure, shape=(width, height, depth))
        #model = TransAE3DAS2D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
    else:
        model = MDCNNAE3D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
        #model = CCNNAE3D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
        #model = TransAE3D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure,, shape=(width, height, depth))

fpath = os.path.join(param.dirpath_model, "model.pth")
print('Load weight of learned network: {0}'.format(fpath))
model.load_state_dict(torch.load(fpath))
model.eval()

print('Inference')
with torch.no_grad():
    if param.use_vae:
        tmp, mu, log_var = model(torch.from_numpy(X_), training=False)
    else:
        tmp = model(torch.from_numpy(X_), training=False)
    y = tmp.detach().numpy()

# Invert 2D data to 3D
        
if param.ndim == 2:
    y = y.transpose(0, 2, 3, 1)
elif param.ndim == 3:
    if param.enable_3DAS2D == True:
        y = y.transpose(0, 2, 3, 1).reshape(X.shape[0], width, height, -1, depth).transpose(0, 1, 2, 4, 3)
    else:
        y = y.transpose(0, 2, 3, 4, 1)

print('Output reconstructed flow field data as numpy array')
for i in range(y.shape[0]):
    fname = 'na_nn_{0:010d}.ary'.format(param.step_sta + i * param.step_spc)
    (y[i] + Xmean).astype(np.float32).tofile(os.path.join(dirpath_output, fname))

print('Output field of L2 norm')
for q in range(param.ndim):
    plt.figure()
    if param.ndim == 2:
        plt.imshow((((y[:,:,:,q]-X[:,:,:,q])**2).sum(axis=0) / X.shape[0]).T, vmin=0.00, vmax=0.3 ,cmap=cm.hot_r)
    elif param.ndim == 3:
        plt.imshow((((y[:,:,:,int((param.zend-param.zsta)/2),q]-Xorg[:,:,:,int((param.zend-param.zsta)/2),q])**2).sum(axis=0) / Xorg.shape[0]).T, vmin=0.00, vmax=0.3 ,cmap=cm.hot_r)
    fname = 'L2norm_{0}.png'.format(param.list_qname[q])
    plt.savefig(os.path.join(dirpath_img, fname))

print('Output image of reconstructed flow field')
q = 0
for i in range(y.shape[0]):
    fig_ = plt.figure()
    fig, axes = plt.subplots(1, 1, sharey=True)
    if param.ndim == 2:
        mappable0 = axes.imshow((y[i,:,:,q]+Xmean[:,:,q]).T, vmin=param.list_cb_lower[q], vmax=param.list_cb_upper[q] ,cmap=cm.jet)
    elif param.ndim == 3:
        mappable0 = axes.imshow((y[i,:,:,int((param.zend-param.zsta)/2),q]+Xmean[:,:,int((param.zend-param.zsta)/2),q]).T, vmin=param.list_cb_lower[q], vmax=param.list_cb_upper[q] ,cmap=cm.jet)
    divider = mpl_toolkits.axes_grid1.make_axes_locatable(axes)
    cax = divider.append_axes('right', '5%', pad='3%')
    fig.colorbar(mappable0, ax=axes, cax=cax)
    axes.set_title('Reference, u')
    fname = 'field_u_xy_reconst_{0:04d}.png'.format(i)
    print('Making {0}'.format(fname))
    plt.savefig(os.path.join(dirpath_img, fname))
    plt.close(fig_)
    plt.close(fig)

