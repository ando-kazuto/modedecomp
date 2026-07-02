#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
Decoder script: Latent vector -> Flow field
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
from util import *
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
dirpath_output = '../results/infer_decoded_field'
dirpath_img = '../img/infer_decoded_field'
dirpath_log = '../log/infer_decoded_field'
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

if rank_mp == 0:
    color_md = MPI.UNDEFINED
    rank_md = MPI.UNDEFINED
else:
    color_md = rank_world // (param.pod_nmode_use + 1)
key_md = rank_world
comm_md = comm_world.Split(color_md, key_md) # Communicator for each mode
if rank_mp != 0:
    nproc_md = comm_md.Get_size()                # Number of processes for each mode
    rank_md = comm_md.Get_rank()                 # Rank number for each mode
    logger.debug("nproc_md = {0}, rank_md = {1}".format(nproc_md, rank_md))

########################################
# Load latent vector
########################################

nproc = 1
rank = 0

width = param.xend-param.xsta
height = param.yend-param.ysta
depth = param.zend-param.zsta

step_sta_rank = param.step_sta + param.step_spc * rank
step_end_rank = min(param.step_end + param.step_spc * rank, param.step_end)
step_spc_rank = param.step_spc * nproc
logger.debug('rank = {0}, step_sta_rank = {1}, step_end_rank = {2}, step_spc_rank = {3}'.format(rank, step_sta_rank, step_end_rank, step_spc_rank))

if rank_mp == 0:
    X_ = read_latent_vector(param.dirpath_latent, step_sta_rank, step_end_rank, step_spc_rank)

if rank_mp != 0:

    # Input Xmean (Time mean value of original flow field)
    print('Load Xmean ...')
    with open(os.path.join(dirpath_input, 'xmean.ary'), 'rb') as f:
        if param.ndim == 2:
            Xmean = np.fromfile(f, np.float32).reshape(width, height, -1)
        elif param.ndim == 3:
            Xmean = np.fromfile(f, np.float32).reshape(width, height, depth, -1)

    if (Xmean.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
        Xmean = Xmean[:,:,:,1:]

# Select network for 2/3-dimension
if param.ndim == 2:
    model_decoder = Decoder2D(use_pressure=param.use_pressure, shape=(width, height))
elif param.ndim == 3:
    model_decoder = Decoder3DAS2DLN(use_pressure=param.use_pressure, shape=(width, height, depth))

fpath = os.path.join(param.dirpath_model, "model_decoder.pth.{0:06d}".format(rank_world))
print('Load weight of learned network: {0}'.format(fpath))
if rank_mp == 0:
    pass
else:
    model_decoder.load_state_dict(torch.load(fpath))
    model_decoder.eval()

print('Inference')
logger.info('Inference')
nsteps = int((step_end_rank - step_sta_rank) / step_spc_rank)
for i in range(nsteps):
    with torch.no_grad():
        logger.info('--- Bcast latent vector ---')
        if rank_mp == 0:
            x1 = torch.from_numpy(X_[i:i+1])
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
            logger.debug("Shape of x2 = {0}".format(x2.shape))

            if rank_mp != 0 and rank_md + 1 <= param.nmode_decomp_output:
                x2_ = x2.detach().numpy()
                logger.debug("Shape of x2_ = {0}".format(x2_.shape))
                x21 = x2_.transpose(0, 2, 3, 1)
                logger.debug("Shape of x21 = {0}".format(x21.shape))
                x22 = x21.reshape(1, Xmean.shape[0], Xmean.shape[1], Xmean.shape[3], Xmean.shape[2])
                logger.debug("Shape of x22 = {0}".format(x22.shape))
                x2__ = x22.transpose(0, 1, 2, 4, 3)
                logger.debug("Shape of x2 = {0}".format(x2.shape))

                print('Output decomposed flow field data as numpy array')
                fname = 'na_nn_decomp_mode{0}_{1:010d}.ary'.format(rank_md + 1, param.step_sta + i * param.step_spc)
                if param.add_xmean:
                    na_output = x2__[0] + Xmean
                else:
                    na_output = x2__[0]
                na_output.astype(np.float32).tofile(os.path.join(dirpath_output, fname))

            logger.info('--- Allreduce decomposed field ---')
            yy = allreduce_tensor(comm_md, x2)

    if rank_md == 0:
        y = yy.detach().numpy().transpose(0, 2, 3, 1)

        # Invert 2D data to 3D
        if param.ndim == 3:
            y = y.reshape(y.shape[0], width, height, -1, depth).transpose(0, 1, 2, 4, 3)

        print('Output reconstructed flow field data as numpy array')
        fname = 'na_nn_{0:010d}.ary'.format(param.step_sta + i * param.step_spc)
        if param.add_xmean:
            y = y[0] + Xmean
        else:
            y = y[0]
        y.astype(np.float32).tofile(os.path.join(dirpath_output, fname))

    if rank_mp != 0:
        del x2

