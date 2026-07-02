#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
Training script for Reduced Order Model(ROM) using LSTM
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
from util import *
from parameter import Parameter
from preprocess import preprocess

from loss import loss_func
import fapp

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

nproc = 1
rank = 0

# Make required directory
dirpath_output = '../results/train_rom_lstm'
dirpath_log = '../log/train_rom_lstm'
os.makedirs(dirpath_output, exist_ok=True)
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

logger.debug('nproc = {0}'.format(nproc))
logger.debug('rank = {0}'.format(rank))

preprocess(param)

print(torch.__config__.parallel_info())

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
        print("Load loss history\n")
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

def train_my_NN_batch(model, optimizer, x, y, nepoch = 10**3, batchsize = 1):
    """ Train neural network """
    trainsize = int(len(x)*7/10)
    validsize = len(x) - trainsize

    if rank == 0:
        print('#' * 40)
        print('Training')
        print('#' * 40 + '\n')
        print('*' * 40)
        print('Parameter')
        print('*' * 40 + '\n')
        print('Number of samples: {} (train {} valid {})'.format(len(x), trainsize, validsize))
        print('Number of epochs: {}'.format(param.nepoch))
        print('Batch size: {}'.format(batchsize))
        print('Sequence length for LSTM: {}'.format(param.lstm_seq_len))
        print('Number of layers for LSTM: {}'.format(param.lstm_num_layers))
        print('Number of modes: {}'.format(param.pod_nmode_use))
        print('Optimizer method: {}'.format(param.opt_method))
        print('')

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
            print('*' * 40)
            print('Epoch {}'.format(iepoch+1))
            print('*' * 40 + '\n')
            logger.info('Epoch {}'.format(iepoch+1))
        perm = np.random.permutation(len(xtrain))
        lst_loss_train = []
        for id_batch, j in enumerate(range(0, len(xtrain), batchsize)):
            if rank == 0:
                sample_max = min(j + batchsize, len(xtrain))
                print('batch {}: {} ~ {}'.format(id_batch+1, j + 1, sample_max))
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
            fapp.fapp_sta(b"forward", 1, 0)
            loss_train = model.loss(x,y)
            fapp.fapp_end(b"forward", 1, 0)
            lst_loss_train.append(float(loss_train))

            logger.info('--- Backward ---')
            fapp.fapp_sta(b"backward", 1, 0)
            loss_train.backward()
            fapp.fapp_end(b"backward", 1, 0)

            logger.info('--- Update ---')
            fapp.fapp_sta(b"update", 1, 0)
            optimizer.step()
            fapp.fapp_end(b"update", 1, 0)

            if rank == 0:
                print('')
        if rank == 0:
            with torch.no_grad():
                loss_valid = 0.0
                for k in range(int(len(xvalid) / batchsize)):
                    imin = k*batchsize
                    imax = min((k+1)*batchsize, len(xvalid))
                    vx = xvalid[imin:imax]
                    vy = yvalid[imin:imax]
                    yy = model(vx) # <- Problem point in memory usage
                    #loss_valid += float(loss_func(yy, vy)) * (imax - imin)
                    loss_valid += float(F.mse_loss(yy, vy)) * (imax - imin)
                    del yy
                loss_valid = loss_valid / len(xvalid)
            lst_tmp = [sum(lst_loss_train) / len(lst_loss_train), loss_valid, iepoch]
            lst_loss.append(lst_tmp)
            print('Train loss: {0}, Validation loss: {1}'.format(*lst_tmp[:-1]))
            logger.info('Train loss: {0}, Validation loss: {1}'.format(*lst_tmp[:-1]))

            if loss_valid < loss_valid_min:
                loss_valid_min = loss_valid
                # Save model
                fname_model = "model.pth"
                print('Save model: {0}\n'.format(fname_model))
                logger.info('Save model: {0}\n'.format(fname_model))
                torch.save(model.state_dict(), os.path.join(dirpath_output, fname_model))
                # Save optimizer
                fname_optimizer = "optimizer.pth"
                print('Save optimizer: {0}\n'.format(fname_optimizer))
                logger.info('Save optimizer: {0}\n'.format(fname_optimizer))
                torch.save(optimizer.state_dict(), os.path.join(dirpath_output, fname_optimizer))

    return model, optimizer

########################################
# Load flow field
########################################

# Construct parameters using for input
batchsize_rank = int(param.batchsize / nproc)
logger.debug('batchsize_rank = {0}'.format(batchsize_rank))

step_sta_rank = param.step_sta + param.step_spc * rank
step_end_rank = min(param.step_end + param.step_spc * rank, param.step_end)
step_spc_rank = param.step_spc * nproc
logger.debug('rank = {0}, step_sta_rank = {1}, step_end_rank = {2}, step_spc_rank = {3}'.format(rank, step_sta_rank, step_end_rank, step_spc_rank))

nsteps = int((step_end_rank - step_sta_rank) / step_spc_rank)
logger.debug('nsteps = {0}'.format(nsteps))

print('Read time series of latent vector ...')
logger.info('Read time series of latent vector ...')
X = read_latent_vector(param.dirpath_latent, step_sta_rank, step_end_rank, step_spc_rank)

# Rearrange data for batch execution of LSTM
X_ = np.zeros(((nsteps-param.lstm_seq_len+1)-1, param.lstm_seq_len, param.pod_nmode_use), dtype=np.float32)
Y_ = np.zeros(((nsteps-param.lstm_seq_len+1)-1, param.lstm_seq_len, param.pod_nmode_use), dtype=np.float32)
for istep in range((nsteps-param.lstm_seq_len+1)-1):
    X_[istep, :, :] = X[istep:istep+param.lstm_seq_len, :]
    Y_[istep, :, :] = X[istep+1:istep+param.lstm_seq_len+1, :]

logger.debug('X_.shape = {0}'.format(X_.shape))
logger.debug('Y_.shape = {0}'.format(Y_.shape))

########################################
# Training
########################################

# Print device name to use
if rank == 0:
    print('')
    print('#' * 40)
    print('System')
    print('#' * 40 + '\n')
    print('Device: {0}'.format(device_name))
    print('Precision: {0}'.format(param.precision))
    print('')

# Select network for 2/3-dimension
if param.ndim == 2:
    pass
elif param.ndim == 3:
    model = ROMLSTMParallel(nmode=param.pod_nmode_use, num_layers=param.lstm_num_layers)

if param.precision == 'single':
    model = model.to(device)
elif param.precision == 'half':
    model = model.to(device).half()

# Print network structure
if rank == 0:
    print('#' * 40)
    print('Network structure')
    print('#' * 40 + '\n')
    print(model)
    print('')

# Select algorithm of optimizer
if param.opt_method == 'SGD':
    optimizer = optimizers.SGD()
elif param.opt_method == 'Momentum':
    optimizer = optimizers.MomentumSGD()
elif param.opt_method == 'AdaGrad':
    optimizer = optimizers.AdaGrad()
elif param.opt_method == 'Adam':
    optimizer = optimizers.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), eps=1e-07)

# Load model if this run is restart
if param.restart == True:
    # Load model
    fname_model = "model_res.pth"
    print('Load model for restart: {0}\n'.format(fname_model))
    logger.info('Load model for restart: {0}\n'.format(fname_model))
    model.load_state_dict(torch.load(os.path.join(dirpath_output, fname_model)))
    # Load optimizer
    fname_optimizer = "optimizer_res.pth"
    print('Load optimizer for restart: {0}\n'.format(fname_optimizer))
    logger.info('Load optimizer for restart: {0}\n'.format(fname_optimizer))
    optimizer.load_state_dict(torch.load(os.path.join(dirpath_output, fname_optimizer)))

# Training
if param.prof == 'cProfile':
    pr = cProfile.Profile()
    pr.enable()

tsta = time.perf_counter()

fapp.fapp_sta(b"train", 1, 0)
if param.prof == 'Tracer':
    with torch.autograd.profiler.profile(use_cuda=use_cuda, record_shapes=True) as prof:
        model, optimizer = train_my_NN_batch(model, optimizer, X_.astype(np.float32), Y_.astype(np.float32), nepoch = param.nepoch, batchsize = batchsize_rank)
else:
        model, optimizer = train_my_NN_batch(model, optimizer, X_.astype(np.float32), Y_.astype(np.float32), nepoch = param.nepoch, batchsize = batchsize_rank)
fapp.fapp_end(b"train", 1, 0)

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

print('Elapsed time = {0} sec.\n'.format(tend - tsta))

# Output training history
if rank == 0:
    # Save model
    fname_model = "model_res.pth"
    print('Save model for restart: {0}\n'.format(fname_model))
    logger.info('Save model for restart: {0}\n'.format(fname_model))
    torch.save(model.state_dict(), os.path.join(dirpath_output, fname_model))
    # Save optimizer
    fname_optimizer = "optimizer_res.pth"
    print('Save optimizer for restart: {0}\n'.format(fname_optimizer))
    logger.info('Save optimizer for restart: {0}\n'.format(fname_optimizer))
    torch.save(optimizer.state_dict(), os.path.join(dirpath_output, fname_optimizer))

# Output training history
if rank == 0:
    with open(os.path.join(dirpath_output, 'history.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerows(lst_loss)

