#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
MD-CNN-AE: Pytorch implementation
"""

import os, sys; sys.path.append('../src/common')
import csv
import logging
import cProfile
import pstats

import time

import numpy as np
import toml
import mpi4py
from mpi4py import MPI

import torch
import torch.nn as nn
from torch import optim as optimizers
import torch.nn.functional as F

from network import *
from util import read_input
from parameter import Parameter
from preprocess import preprocess

from communicate import *

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

comm_world = MPI.COMM_WORLD
nproc_world = comm_world.Get_size()
rank_world = comm_world.Get_rank()

# Make required directory
dirpath_input = '../results/xmean'
dirpath_output = '../results/infer_mdcnnae'
dirpath_img = '../img/infer_mdcnnae'
dirpath_log = '../log/infer_mdcnnae'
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

logging.basicConfig(filename=os.path.join(dirpath_log, 'log.{0:06d}'.format(rank_world)), filemode='w', level=level_)
logger = logging.getLogger(__name__)

preprocess(param)

color = rank_world // (param.pod_nmode_use + 1)
key = rank_world
comm_mp = comm_world.Split(color, key)       # Communicator for model parallel
nproc_mp = comm_mp.Get_size()                   # Number of processes for model parallel
rank_mp = comm_mp.Get_rank()                    # Rank number for model paralell
logger.debug("nproc_mp = {0}, rank_mp = {1}".format(nproc_mp, rank_mp))

color_md = rank_world // (param.pod_nmode_use + 1)
if rank_mp == 0:
    color_md = MPI.UNDEFINED
key_md = rank_world
comm_md = comm_world.Split(color_md, key_md) # Communicator for each mode
nproc_md = comm_md.Get_size()                # Number of processes for each mode
rank_md = comm_md.Get_rank()                 # Rank number for each mode
logger.debug("nproc_md = {0}, rank_md = {1}".format(nproc_md, rank_md))

########################################
# Load flow field
########################################

width = param.xend-param.xsta
height = param.yend-param.ysta
depth = param.zend-param.zsta
logger.debug('width = {0}, height = {1}, depth = {2}'.format(width, height, depth))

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

# Select network for 2/3-dimension
if param.ndim == 2:
    model_encoder = Encoder2D(nmode=param.nmode_family, use_pressure=param.use_pressure, shape=(width, height))
    model_decoder = Decoder2D(use_pressure=param.use_pressure, shape=(width, height))
elif param.ndim == 3:
    model_encoder = Encoder3DAS2DLN(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth), use_vae=param.use_vae)
    model_decoder = Decoder3DAS2DLN(use_pressure=param.use_pressure, shape=(width, height, depth))
logger.debug(model_encoder)
logger.debug(model_decoder)

fpath_encoder = os.path.join(param.dirpath_model, "model_encoder.pth.{0:06d}".format(rank_world))
fpath_decoder = os.path.join(param.dirpath_model, "model_decoder.pth.{0:06d}".format(rank_world))
if rank_mp == 0:
    print('Load weight of learned network: {0}'.format(fpath_encoder))
    model_encoder.load_state_dict(torch.load(fpath_encoder))
    model_encoder.eval()
else:
    print('Load weight of learned network: {0}'.format(fpath_decoder))
    model_decoder.load_state_dict(torch.load(fpath_decoder))
    model_decoder.eval()

print('Inference')
logger.info('Inference')
nsteps = int((param.step_end - param.step_sta) / param.step_spc)
for step_sta in range(param.step_sta, param.step_end, param.step_spc * param.batchsize):
    step_end = step_sta + param.step_spc * param.batchsize

    if rank_mp == 0:
        # Xorg: Original flow field
        Xorg = read_input(step_sta, step_end, param.step_spc, width, height, depth, param.ndim, dirpath=param.dirpath_flowfield)

        # X: fluctuation component of flow field (Eq.10)
        if (Xorg.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
            Xorg = Xorg[:,:,:,:,1:]
        X = Xorg - Xmean
        logger.debug("Shape of X = {0}".format(X.shape))

        # Convert 3D data to 2D
        if param.ndim == 3:
            if param.enable_3DAS2D:
                X = X.transpose(0,1,2,4,3).reshape(X.shape[0], width, height, -1)

        # Transpose input data to fit to model
        if param.ndim == 3 and param.enable_3DAS2D == False:
            X_ = X.transpose(0, 4, 1, 2, 3)
        else:
            X_ = X.transpose(0, 3, 1, 2)

    with torch.no_grad():
        if rank_mp == 0:
            logger.info('--- Forward (Encoder) ---')
            if param.use_vae:
                x1, mu, log_var = model_encoder(torch.from_numpy(X_), training=False)
            else:
                x1 = model_encoder(torch.from_numpy(X_))
            data = x1
        else:
            data = None
        data = comm_mp.bcast(data, root=0)
        if rank_mp != 0:
            x1 = data
        del data

        if rank_mp != 0:
            logger.info('--- Forward (Decoder) ---')
            x1_ = x1[:,rank_mp-1].clone().detach().requires_grad_(True)
            x2 = model_decoder(x1_)

            logger.info('--- Allreduce decomposed field ---')
            yy = allreduce_tensor(comm_md, x2)
            del x2

    if rank_md == 0:
        #y = yy.detach().numpy().transpose(0, 2, 3, 1)

        ## Invert 2D data to 3D
        #if param.ndim == 3:
        #    y = y.reshape(y.shape[0], width, height, -1, depth).transpose(0, 1, 2, 4, 3)

        print('Output time series of latent vector as numpy array')
        for i in range(x1.shape[0]):
            fname = 'latent_vector_{0:010d}.ary'.format(step_sta + i * param.step_spc)
            x1[i,:].detach().numpy().tofile(os.path.join(dirpath_output, fname))

