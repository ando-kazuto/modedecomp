#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""

"""

import os, sys; sys.path.append('../src/common')
import numpy as np
import matplotlib
import matplotlib.cm as cm
import mpl_toolkits.axes_grid1
matplotlib.use('Agg')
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
dirpath_input = '../results/xmean'
dirpath_img = '../img/mk_flow_field_images'
os.makedirs(dirpath_img, exist_ok=True)

if param.use_pressure == True:
    nq = param.ndim + 1
else:
    nq = param.ndim

########################################
# Main
########################################

# Output flow field images
for step_sta in range(param.step_sta, param.step_end, param.step_spc):
    step_end = step_sta + param.step_spc
    # Load flow field
    Xorg = read_input(step_sta, step_end, param.step_spc, param.xend-param.xsta, param.yend-param.ysta, param.zend-param.zsta, param.ndim, dirpath=param.dirpath_flowfield, na_header=param.na_header)
    if (Xorg.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
        Xorg = Xorg[...,1:]
    for q in range(nq):
        # X-Y Plane
        fig_ = plt.figure()
        fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15,5))
        if param.ndim == 2:
            mappable0 = axes.imshow(Xorg[0,:,:,q].T, vmin=-0.2, vmax=1.4 ,cmap=cm.jet, origin='lower')
        elif param.ndim == 3:
            mappable0 = axes.imshow(Xorg[0,:,:,int((param.zend-param.zsta)/2),q].T, vmin=param.list_cb_lower[q], vmax=param.list_cb_upper[q] ,cmap=cm.jet, origin='lower')
        divider = mpl_toolkits.axes_grid1.make_axes_locatable(axes)
        cax = divider.append_axes('right', '5%', pad='3%')
        fig.colorbar(mappable0, ax=axes, cax=cax)
        axes.set_title('Flow field {0}'.format(param.list_qname[q]))
        fname = os.path.join(dirpath_img, 'flow_field_{0}_xy_{1:010d}.png'.format(param.list_qname[q], step_sta))
        print('Making {0}'.format(fname))
        plt.savefig(fname)
        plt.close(fig_)
        plt.close(fig)

        if param.ndim == 3:
            # X-Z Plane
            fig_ = plt.figure()
            fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15,5))
            mappable0 = axes.imshow(Xorg[0,:,int((param.yend-param.ysta)/2),:,q].T, vmin=param.list_cb_lower[q], vmax=param.list_cb_upper[q] ,cmap=cm.jet, origin='lower')
            divider = mpl_toolkits.axes_grid1.make_axes_locatable(axes)
            cax = divider.append_axes('right', '5%', pad='3%')
            fig.colorbar(mappable0, ax=axes, cax=cax)
            axes.set_title('Flow field {0}'.format(param.list_qname[q]))
            fname = os.path.join(dirpath_img, 'flow_field_{0}_xz_{1:010d}.png'.format(param.list_qname[q], step_sta))
            print('Making {0}'.format(fname))
            plt.savefig(fname)
            plt.close(fig_)
            plt.close(fig)

