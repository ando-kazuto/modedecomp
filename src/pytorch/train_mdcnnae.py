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

import torch
import torch.nn as nn
from torch import optim as optimizers
import torch.nn.functional as F

from network import *
from util import read_input, clipping
from parameter import Parameter
from preprocess import preprocess

from log import Logger
from loss import *
#import fapp

from LARC import LARC

#from memory_profiler import profile

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

nproc = 1
rank = 0

# Make required directory
dirpath_input = '../results/xmean'
dirpath_output = '../results/train_mdcnnae'
dirpath_log = '../log/train_mdcnnae'
os.makedirs(dirpath_output, exist_ok=True)
os.makedirs(dirpath_log, exist_ok=True)

param = Parameter(fpath_param)
preprocess(param)

logger = Logger(dirpath_log, param, rank).logger

logger.info(torch.__config__.parallel_info())

device_name = param.device_name
device = torch.device(device_name)
if device_name == 'cuda':
    use_cuda = True
else:
    use_cuda = False

########################################
# Function
########################################

lst_loss = [['loss','val_loss','epoch']]
if param.restart == True:
    if rank == 0:
        logger.info("Load loss history")
        with open(os.path.join(dirpath_output, 'history.csv'), 'r') as f:
            for line in f.readlines():
                if 'loss' not in line:
                    items = line.replace('\n', '').split(',')
                    lst_loss.append(items)
    iepoch_start = len(lst_loss) - 1
else:
    lst_loss = [['loss','val_loss','epoch']]
    iepoch_start = 0

#@profile
def train_my_NN_batch(model, optimizer, x, y, nepoch = 10**3, batchsize = 1):
    """ Train neural network """
    trainsize = int(len(x)*7/10)
    validsize = len(x) - trainsize

    if rank == 0:
        logger.info('#' * 40)
        logger.info('Training')
        logger.info('#' * 40 + '\n')
        logger.info('*' * 40)
        logger.info('Parameter')
        logger.info('*' * 40 + '\n')
        logger.info('Number of samples: {} (train {} valid {})'.format(len(x), trainsize, validsize))
        logger.info('Number of epochs: {}'.format(param.nepoch))
        logger.info('Batch size: {}'.format(batchsize))
        if param.use_larc:
            logger.info('Optimizer method: {} with LARC'.format(param.opt_method))
        else:
            logger.info('Optimizer method: {}'.format(param.opt_method))
        logger.info('Ratio of loss function: Absolute value {} 1st order differential {}'.format(1 - param.ratio_diff, param.ratio_diff))
        logger.info(f'Use VAE (Variational Autoencoder): {param.use_vae}')
        logger.info('')

    perm = np.random.permutation(len(x))
    xperm = x[perm]
    yperm = y[perm]
    xtrain = xperm[:trainsize]
    ytrain = yperm[:trainsize]
    xvalid = torch.from_numpy(xperm[trainsize:])
    yvalid = torch.from_numpy(yperm[trainsize:])
    if param.precision == 'single':
        xvalid = xvalid.to(device)
        yvalid = yvalid.to(device)
    elif param.precision == 'half':
        xvalid = xvalid.to(device).half()
        yvalid = yvalid.to(device).half()
    loss_valid_min = 10000
    for i in range(nepoch):
        iepoch = iepoch_start + i
        if rank == 0:
            logger.info('*' * 40)
            logger.info('Epoch {}'.format(iepoch+1))
            logger.info('*' * 40)
        perm = np.random.permutation(len(xtrain))
        lst_loss_train = []
        for id_batch, j in enumerate(range(0, len(xtrain), batchsize)):
            if rank == 0:
                sample_max = min(j + batchsize, len(xtrain))
                logger.info('batch {}: {} ~ {}'.format(id_batch+1, j + 1, sample_max))
            x = torch.from_numpy(xtrain[perm[j:j + batchsize]])
            y = torch.from_numpy(ytrain[perm[j:j + batchsize]])
            if param.precision == 'single':
                x = x.to(device)
                y = y.to(device)
            elif param.precision == 'half':
                x = x.to(device).half()
                y = y.to(device).half()
            model.zero_grad()

            logger.info('--- Forward ---')
            #fapp.fapp_sta(b"forward", 1, 0)
            if param.use_vae:
                tmp, mu, log_var = model(x)
                loss_train = loss_func_vae(tmp, y, mu, log_var)
            else:
                loss_train = loss_func(model(x), y, param.ratio_diff)
            #fapp.fapp_end(b"forward", 1, 0)
            lst_loss_train.append(float(loss_train))

            logger.info('--- Backward ---')
            #fapp.fapp_sta(b"backward", 1, 0)
            loss_train.backward()
            #fapp.fapp_end(b"backward", 1, 0)

            #logger.info('--- Clipping ---')
            ##fapp.fapp_sta(b"clipping", 1, 0)
            #for param_ in model.parameters():
            #    clipping(param_.grad.data, param.max_norm)
            ##fapp.fapp_end(b"clipping", 1, 0)

            logger.info('--- Update ---')
            #fapp.fapp_sta(b"update", 1, 0)
            optimizer.step()
            #fapp.fapp_end(b"update", 1, 0)

            if rank == 0:
                logger.info('')
        if rank == 0:
            with torch.no_grad():
                loss_valid = 0.0
                for k in range(int(len(xvalid) / batchsize)):
                    imin = k*batchsize
                    imax = min((k+1)*batchsize, len(xvalid))
                    vx = xvalid[imin:imax]
                    vy = yvalid[imin:imax]
                    if param.use_vae:
                        yy, mu, log_var = model(vx) # <- Problem point in memory usage
                        loss_valid += float(loss_func_vae(yy, vy, mu, log_var)) * (imax - imin)
                    else:
                        yy = model(vx) # <- Problem point in memory usage
                        loss_valid += float(loss_func(yy, vy, param.ratio_diff)) * (imax - imin)
                    del yy
                loss_valid = loss_valid / len(xvalid)
            lst_tmp = [sum(lst_loss_train) / len(lst_loss_train), loss_valid, iepoch]
            lst_loss.append(lst_tmp)
            logger.info('Train loss: {0}, Validation loss: {1}'.format(*lst_tmp[:-1]))

            if loss_valid < loss_valid_min:
                loss_valid_min = loss_valid
                # Save model
                logger.info('Output model: model.pth')
                torch.save(model.state_dict(), os.path.join(dirpath_output, "model.pth"))

    return model

########################################
# Load flow field
########################################

width = param.xend-param.xsta
height = param.yend-param.ysta
depth = param.zend-param.zsta
logger.debug('width = {0}, height = {1}, depth = {2}'.format(width, height, depth))

# Construct parameters using for input
batchsize_rank = int(param.batchsize / nproc)
logger.debug('batchsize_rank = {0}'.format(batchsize_rank))

step_sta_rank = param.step_sta + param.step_spc * rank
step_end_rank = min(param.step_end + param.step_spc * rank, param.step_end)
step_spc_rank = param.step_spc * nproc
logger.debug('rank = {0}, step_sta_rank = {1}, step_end_rank = {2}, step_spc_rank = {3}'.format(rank, step_sta_rank, step_end_rank, step_spc_rank))

# Load flow field
# Xorg: Original flow field
Xorg = read_input(step_sta_rank, step_end_rank, step_spc_rank, param.xend-param.xsta, param.yend-param.ysta, param.zend-param.zsta, param.ndim, dirpath=param.dirpath_flowfield)

# Input Xmean
# Xmean: Time mean value of original flow field
logger.info('Load Xmean ...')
with open(os.path.join(dirpath_input, 'xmean.ary'), 'rb') as f:
    if param.ndim == 2:
        Xmean = np.fromfile(f, np.float32).reshape(width, height, -1)
    elif param.ndim == 3:
        Xmean = np.fromfile(f, np.float32).reshape(width, height, depth, -1)

# X: fluctuation component of flow field (Eq.10)
X = Xorg - Xmean

if (X.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
    X = X[:,:,:,:,1:]
logger.debug('X.shape = {0}'.format(X.shape))
########################################
# Training
########################################

# Print device name to use
if rank == 0:
    logger.info('')
    logger.info('#' * 40)
    logger.info('System')
    logger.info('#' * 40 + '\n')
    logger.info('Device: {0}'.format(device_name))
    logger.info('Precision: {0}'.format(param.precision))
    logger.info('')

# Select network for 2/3-dimension
if param.ndim == 2:
    model = MDCNNAE(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, use_vae=param.use_vae)
elif param.ndim == 3:
    if param.enable_3DAS2D:
        model = MDCNNAE3DAS2D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth), use_vae=param.use_vae)
        #model = MDCNNAE3DAS2DBN(nmode=param.pod_nmode_use, use_pressure=param.use_pressure)
        #model = CCNNAE3DAS2D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
        #model = TransAE3DAS2D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
    else:
        model = MDCNNAE3D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
        #model = CCNNAE3D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))
        #model = TransAE3D(nmode=param.pod_nmode_use, use_pressure=param.use_pressure, shape=(width, height, depth))

if param.precision == 'single':
    model = model.to(device)
elif param.precision == 'half':
    model = model.to(device).half()

sum_params = 0
for i, p in enumerate(model.parameters()):
    if p.requires_grad:
        params = p.numel()
        logger.debug(f'Layer {i}, Number of params = {params}')
        sum_params += params
logger.info(f'Total number of params: {sum_params}')

# Print network structure
if rank == 0:
    logger.info('#' * 40)
    logger.info('Network structure')
    logger.info('#' * 40 + '\n')
    logger.info(model)
    logger.info('')

# Select algorithm of optimizer
if param.opt_method == 'SGD':
    optimizer = optimizers.SGD(model.parameters(), lr=0.1)
elif param.opt_method == 'Momentum':
    optimizer = optimizers.MomentumSGD()
elif param.opt_method == 'AdaGrad':
    optimizer = optimizers.AdaGrad()
elif param.opt_method == 'Adam':
    optimizer = optimizers.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), eps=1e-07)

if param.use_larc:
    optimizer = LARC(optimizer)

# Load model if this run is restart
if param.restart == True:
    logger.info("Load model file for restart")
    model.load_state_dict(torch.load(os.path.join(dirpath_output, "model.pth")))

# Convert 3D data to 2D
if param.ndim == 3:
    if param.enable_3DAS2D:
        X = X.transpose(0,1,2,4,3).reshape(X.shape[0], width, height, -1)

# Transpose input data to fit to model
if param.ndim == 3 and param.enable_3DAS2D == False:
    X_ = X.transpose(0, 4, 1, 2, 3)
else:
    X_ = X.transpose(0, 3, 1, 2)

if param.prof == 'cProfile':
    pr = cProfile.Profile()
    pr.enable()

tsta = time.perf_counter()

#fapp.fapp_sta(b"train", 1, 0)
if param.prof == 'Tracer':
    with torch.autograd.profiler.profile(use_cuda=use_cuda, record_shapes=True) as prof:
        model = train_my_NN_batch(model, optimizer, X_.astype(np.float32), X_.astype(np.float32), nepoch = param.nepoch, batchsize = batchsize_rank)
else:
        model = train_my_NN_batch(model, optimizer, X_.astype(np.float32), X_.astype(np.float32), nepoch = param.nepoch, batchsize = batchsize_rank)
#fapp.fapp_end(b"train", 1, 0)

tend = time.perf_counter()

if param.prof == 'cProfile':
    pr.disable()

if param.prof == 'cProfile':
    stats = pstats.Stats(pr)
    print("sort by cumtime")
    stats.sort_stats('cumtime')
    print(stats.print_stats())
    stats.dump_stats('cprof.stats.{0:06d}'.format(rank))
elif param.prof == 'Tracer':
    print(prof.key_averages().table(sort_by="self_cpu_time_total"))
    prof.export_chrome_trace("./trace.json.{0:06d}".format(rank))

logger.info('Elapsed time = {0} sec.\n'.format(tend - tsta))

# Output training history
if rank == 0:
    with open(os.path.join(dirpath_output, 'history.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerows(lst_loss)

