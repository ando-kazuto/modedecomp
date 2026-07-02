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
from util import *
from parameter import Parameter
from preprocess import preprocess

from log import Logger

from communicate import *

from loss import *
import fapp

from LARC import LARC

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
dirpath_output = '../results/train_mdcnnae'
dirpath_log = '../log/train_mdcnnae'
os.makedirs(dirpath_output, exist_ok=True)
os.makedirs(dirpath_log, exist_ok=True)

param = Parameter(fpath_param)
preprocess(param)

if param.disable_log_out: logging.disable(logging.FATAL)

logger = Logger(dirpath_log, param, rank_world).logger

logger.debug('nproc_world = {0}'.format(nproc_world))
logger.debug('rank_world = {0}'.format(rank_world))

logger.info(torch.__config__.parallel_info())

device_name = param.device_name
device = torch.device(device_name)
if device_name == 'cuda':
    use_cuda = True
else:
    use_cuda = False

if param.rank_mp_major:
    logger.info(f'Order of rank numbers.: Model parallel major')
    color = rank_world // (param.pod_nmode_use + 1)
    key = rank_world
    comm_mp = comm_world.Split(color, key)       # Communicator for model parallel
    nproc_mp = comm_mp.Get_size()                   # Number of processes for model parallel
    rank_mp = comm_mp.Get_rank()                    # Rank number for model paralell
    logger.debug("nproc_mp = {0}, rank_mp = {1}".format(nproc_mp, rank_mp))
    
    color_dp = rank_world % (param.pod_nmode_use + 1)
    key_dp = rank_world
    comm_dp = comm_world.Split(color_dp, key_dp) # Communicator for data parallel
    nproc_dp = comm_dp.Get_size()                # Number of processes for data parallel
    rank_dp = comm_dp.Get_rank()                 # Rank number for data paralell
    logger.debug("nproc_dp = {0}, rank_dp = {1}".format(nproc_dp, rank_dp))
    
    color_md = rank_world // (param.pod_nmode_use + 1)
    if rank_mp == 0:
        color_md = MPI.UNDEFINED
    key_md = rank_world
    comm_md = comm_world.Split(color_md, key_md) # Communicator for each mode
    nproc_md = comm_md.Get_size()                # Number of processes for each mode
    rank_md = comm_md.Get_rank()                 # Rank number for each mode
    logger.debug("nproc_md = {0}, rank_md = {1}".format(nproc_md, rank_md))
else:
    logger.info(f'Order of rank numbers.: Data parallel major')
    nproc_dp = nproc_world / (param.pod_nmode_use + 1)

    color_dp = rank_world // nproc_dp
    key_dp = rank_world
    comm_dp = comm_world.Split(color_dp, key_dp) # Communicator for data parallel
    nproc_dp = comm_dp.Get_size()                # Number of processes for data parallel
    rank_dp = comm_dp.Get_rank()                 # Rank number for data paralell
    logger.debug("nproc_dp = {0}, rank_dp = {1}".format(nproc_dp, rank_dp))
    
    color = rank_world % nproc_dp
    key = rank_world
    comm_mp = comm_world.Split(color, key)       # Communicator for model parallel
    nproc_mp = comm_mp.Get_size()                   # Number of processes for model parallel
    rank_mp = comm_mp.Get_rank()                    # Rank number for model paralell
    logger.debug("nproc_mp = {0}, rank_mp = {1}".format(nproc_mp, rank_mp))
    
    color_md = rank_world % nproc_dp
    if rank_mp == 0:
        color_md = MPI.UNDEFINED
    key_md = rank_world
    comm_md = comm_world.Split(color_md, key_md) # Communicator for each mode
    nproc_md = comm_md.Get_size()                # Number of processes for each mode
    rank_md = comm_md.Get_rank()                 # Rank number for each mode
    logger.debug("nproc_md = {0}, rank_md = {1}".format(nproc_md, rank_md))

########################################
# Function
########################################

lst_loss = [['loss','val_loss','epoch']]
if param.restart == True:
    if rank_world == 0:
        logger.info("Load loss history")
        with open(os.path.join(dirpath_output, 'history.csv'), 'r') as f:
            for line in f.readlines():
                if 'loss' not in line:
                    items = line.replace('\n', '').split(',')
                    lst_loss.append(items)
    if rank_world == 0:
        data = lst_loss
    else:
        data = None
    data = comm_world.bcast(data, root=0)
    lst_loss = data
    iepoch_start = len(lst_loss) - 1
else:
    iepoch_start = 0

#def train_my_NN_batch(model, optimizer, x, y, nepoch = 10**3, batchsize = 1):
def train_my_NN_batch(model_encoder, model_decoder, optimizer_encoder, optimizer_decoder, x, y, lvp, nepoch = 10**3, batchsize = 1):
    """ Train neural network """
    trainsize = int(len(x)*7/10)
    validsize = len(x) - trainsize

    logger.info('#' * 40)
    logger.info('Training')
    logger.info('#' * 40 + '\n')
    logger.info('*' * 40)
    logger.info('Parameter')
    logger.info('*' * 40 + '\n')
    logger.info('Use pressure data?: {0}'.format(param.use_pressure))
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
    if rank_mp == 0:
        if param.restart == True:
            print("Load permutaion file for restart\n")
            logger.info("Load permutation file for restart")
            fname = "perm.ary.{0:06d}".format(rank_dp)
            with open(os.path.join(dirpath_output, fname), 'rb') as f:
                perm = np.fromfile(f, np.int64)
        else:
            print("Save permutaion file for restart\n")
            logger.info("Save permutation file for restart")
            perm = np.random.permutation(len(x))
            fname = "perm.ary.{0:06d}".format(rank_dp)
            perm.tofile(os.path.join(dirpath_output, fname))
        data = perm
    else:
        data = None
    data = comm_mp.bcast(data, root=0)
    perm = data
    xperm = x[perm]
    yperm = y[perm]
    if param.hierarchical == True:
        lvpperm = lvp[perm]
    xtrain = xperm[:trainsize]
    ytrain = yperm[:trainsize]
    if param.hierarchical == True:
        lvptrain = lvpperm[:trainsize]
    #if param.precision == 'single':
    #    xtrain = xtrain.to(device)
    #    ytrain = ytrain.to(device)
    #elif param.precision == 'half':
    #    xtrain = xtrain.to(device).half()
    #    ytrain = ytrain.to(device).half()
    xvalid = torch.from_numpy(x[trainsize:])
    yvalid = torch.from_numpy(y[trainsize:])
    if param.hierarchical == True:
        lvpvalid = torch.from_numpy(lvp[trainsize:])
    if param.precision == 'single':
        xvalid = xvalid.to(device)
        yvalid = yvalid.to(device)
        if param.hierarchical == True:
            lvpvalid = lvpvalid.to(device)
    elif param.precision == 'half':
        xvalid = xvalid.to(device).half()
        yvalid = yvalid.to(device).half()
        if param.hierarchical == True:
            lvpvalid = lvpvalid.to(device).half()
    loss_valid_min = sys.float_info.max

    logger.info('--- Sharing states of weight and optimizer (Encoder) ---')
    bcast_state(comm_dp, model_encoder)
    bcast_state(comm_dp, optimizer_encoder)

    logger.info('--- Sharing states of weight and optimizer (Decoder) ---')
    bcast_state(comm_dp, model_decoder)
    bcast_state(comm_dp, optimizer_decoder)

    logger.info('--- Sharing state of optimizer ---')

    fapp.fapp_sta(b"train", 1, 0)
    for i in range(nepoch):
        iepoch = iepoch_start + i
        perm = np.random.permutation(len(xtrain))
        if rank_mp == 0:
            data = perm
        else:
            data = None
        data = comm_mp.bcast(data, root=0)
        perm = data
        lst_loss_train = []

        for id_batch, j in enumerate(range(0, len(xtrain), batchsize)):
            sample_max = min(j + batchsize, len(xtrain))
            logger.info('Epoch {0} Batch {1}: Snapshot {2} ~ {3}'.format(iepoch + 1, id_batch + 1, j + 1, sample_max))

            x = torch.from_numpy(xtrain[perm[j:j + batchsize]])
            y = torch.from_numpy(ytrain[perm[j:j + batchsize]])
            if param.hierarchical == True:
                lvp = torch.from_numpy(lvptrain[perm[j:j + batchsize]])
            #x = xtrain[perm[j:j + batchsize]]
            #y = ytrain[perm[j:j + batchsize]]
            #if param.precision == 'single':
            #    x = x.to(device)
            #    y = y.to(device)
            #elif param.precision == 'half':
            #    x = x.to(device).half()
            #    y = y.to(device).half()

            if rank_mp == 0:
                logger.info('--- Forward (Encoder) ---')
                fapp.fapp_sta(b"forward_encoder", 1, 0)
                logger.debug('before model_encoder(x)')
                if param.use_vae:
                    x1, mu, log_var = model_encoder(x)
                else:
                    x1 = model_encoder(x)
                logger.debug('after model_encoder(x)')
                fapp.fapp_end(b"forward_encoder", 1, 0)

            if rank_mp == 0:
                if param.hierarchical == True:
                    sdata = torch.cat((torch.zeros((x.shape[0], 1), dtype=torch.float), lvp, x1), 1)
                else:
                    sdata = torch.cat((torch.zeros((x.shape[0], 1), dtype=torch.float), x1), 1)
            else:
                sdata = torch.zeros((x.shape[0], nproc_mp), dtype=torch.float)

            rdata = torch.zeros(x.shape[0], dtype=torch.float)
            logger.debug('Before MPI_Scatter:')
            logger.debug(sdata.shape)
            #sbuf = sdata.detach().numpy()
            #rbuf = rdata.detach().numpy()
            #if rank_mp == 0:
            #    sbuf = sbuf.T.copy()
            fapp.fapp_sta(b"scatter_latent_vector", 1, 0)
            #comm_mp.Scatter(sbuf, rbuf, root=0)
            scatter_tensor(comm_mp, sdata, rdata)
            fapp.fapp_end(b"scatter_latent_vector", 1, 0)
            logger.debug('After MPI_Scatter:')
            logger.debug(rdata.shape)
            if rank_mp != 0:
                #x1 = torch.from_numpy(rbuf)
                x1 = rdata
            del sdata, rdata

            if param.use_vae:
                if rank_mp == 0:
                    data = mu
                else:
                    data = None
                logger.debug('Before MPI_Bcast:')
                logger.debug(data)
                data = comm_mp.bcast(data, root=0)
                logger.debug('After MPI_Bcast:')
                logger.debug(data)
                mu = data
                if rank_mp == 0:
                    data = log_var
                else:
                    data = None
                data = comm_mp.bcast(data, root=0)
                log_var = data

            if rank_mp != 0:
                logger.info('--- Forward (Decoder) ---')
                x1_ = x1.clone().detach().requires_grad_(True)
                fapp.fapp_sta(b"forward_decoder", 1, 0)
                x2 = model_decoder(x1_)
                fapp.fapp_end(b"forward_decoder", 1, 0)

                logger.info('--- Allreduce decomposed field ---')
                fapp.fapp_sta(b"allreduce_decomposed_field", 1, 0)
                x3 = allreduce_tensor(comm_md, x2)
                #x3 = x2
                del x2
                fapp.fapp_end(b"allreduce_decomposed_field", 1, 0)

                logger.info('--- Estimate loss ---')
                fapp.fapp_sta(b"estimate_loss", 1, 0)
                if param.use_vae:
                    loss_train = loss_func_vae(x3, y, mu, log_var)
                else:
                    loss_train = loss_func(x3, y, param.ratio_diff)
                del x3
                fapp.fapp_end(b"estimate_loss", 1, 0)
                lst_loss_train.append(float(loss_train))

                logger.info('--- Backward (Decoder) ---')
                model_encoder.zero_grad()
                model_decoder.zero_grad()
                fapp.fapp_sta(b"backward_decoder", 1, 0)
                loss_train.backward()
                fapp.fapp_end(b"backward_decoder", 1, 0)

                #logger.info('--- Clipping (Decoder) ---')
                #fapp.fapp_sta(b"clipping_decoder", 1, 0)
                #for param_ in model_decoder.parameters():
                #    clipping(param_.grad.data, param.max_norm)
                #fapp.fapp_end(b"clipping_decoder", 1, 0)

                logger.info('--- Allreduce gradient (Decoder) ---')
                fapp.fapp_sta(b"allreduce_grad_decoder", 1, 0)
                allreduce_grad(comm_dp, model_decoder)
                fapp.fapp_end(b"allreduce_grad_decoder", 1, 0)

                logger.info('--- Update (Decoder) ---')
                fapp.fapp_sta(b"update_decoder", 1, 0)
                optimizer_decoder.step()
                fapp.fapp_end(b"update_decoder", 1, 0)
            del x
            del y
            if param.hierarchical == True:
                del lvp

            logger.info('--- Gather error signal (Encoder) ---')
            if rank_mp == 0:
                x1__ = torch.zeros([x1.shape[0], 1])
            else:
                x1__ = x1_.grad.clone().detach().requires_grad_(True).reshape(-1, 1)
                del x1_
            logger.debug("gather_error_signal")
            fapp.fapp_sta(b"gather_error_signal", 1, 0)
            tmp = comm_mp.gather(x1__, root=0)
            fapp.fapp_end(b"gather_error_signal", 1, 0)
            del x1__
            if rank_mp == 0:
                #tmp2 = torch.cat(tmp[1:], 1)
                tmp2 = torch.cat(tmp[-param.nmode_family:], 1)
                x1___ = tmp2.requires_grad_(True)

                logger.info('--- Backward (Encoder) ---')
                model_encoder.zero_grad()
                model_decoder.zero_grad()
                fapp.fapp_sta(b"backward_encoder", 1, 0)
                x1.backward(x1___)
                del x1___
                fapp.fapp_end(b"backward_encoder", 1, 0)

                #logger.info('--- Clipping (Encoder) ---')
                #fapp.fapp_sta(b"clipping_encoder", 1, 0)
                #for param_ in model_encoder.parameters():
                #    clipping(param_.grad.data, param.max_norm)
                #fapp.fapp_end(b"clipping_encoder", 1, 0)

                logger.info('--- Allreduce gradient (Encoder) ---')
                fapp.fapp_sta(b"allreduce_grad_encoder", 1, 0)
                allreduce_grad(comm_dp, model_encoder)
                fapp.fapp_end(b"allreduce_grad_encoder", 1, 0)

                logger.info('--- Update (Encoder) ---')
                fapp.fapp_sta(b"update_encoder", 1, 0)
                optimizer_encoder.step()
                fapp.fapp_end(b"update_encoder", 1, 0)
            del tmp
            del x1

            if rank_world == 0:
                logger.info('')
        if not param.disable_validation:
            with torch.no_grad():
                logger.info('Epoch {0} Validation'.format(iepoch + 1))
                loss_valid = 0.0
                batchsize_ = min(batchsize, len(xvalid))
                niter = int(len(xvalid) / batchsize_)
                for k in range(niter):
                    imin = k*batchsize_
                    imax = min((k+1)*batchsize_, len(xvalid))
                    vx = xvalid[imin:imax]
                    vy = yvalid[imin:imax]
                    if param.hierarchical == True:
                        vlvp = lvpvalid[imin:imax]

                    if rank_mp == 0:
                        logger.info('--- Forward (Validation {0} / {1}) ---'.format(k + 1, niter))
                        if param.use_vae:
                            x_, mu, log_var = model_encoder(vx)
                        else:
                            x_ = model_encoder(vx)
                        #data = x_
                        data = x_
                        if param.hierarchical == True:
                            data = torch.cat((vlvp, x_), 1)
                        else:
                            data = x_
                    else:
                        data = None
                    data = comm_mp.bcast(data, root=0)
                    if rank_mp != 0:
                        x_ = data

                    if param.use_vae:
                        if rank_mp == 0:
                            data = mu
                        else:
                            data = None
                        data = comm_mp.bcast(data, root=0)
                        mu = data
                        if rank_mp == 0:
                            data = log_var
                        else:
                            data = None
                        data = comm_mp.bcast(data, root=0)
                        log_var = data

                    if rank_mp != 0:
                        yy = model_decoder(x_[:,rank_mp-1])

                        logger.info('--- Allreduce decomposed field (Validation {0} / {1}) ---'.format(k + 1, niter))
                        yy2 = allreduce_tensor(comm_md, yy)
                        if param.use_vae:
                            loss_valid_tmp = loss_func_vae(yy2, vy, mu, log_var)
                        else:
                            loss_valid_tmp = loss_func(yy2, vy, param.ratio_diff)
                        loss_valid += float(loss_valid_tmp) * (imax - imin)
                        del yy
                        del yy2
                    del data
                    del x_
                    del vx, vy
                    if param.hierarchical == True:
                        del vlvp
            loss_valid_local_mean = loss_valid / len(xvalid)
            if len(lst_loss_train) == 0:
                loss_train_local_mean = 0
            else:
                loss_train_local_mean = sum(lst_loss_train) / len(lst_loss_train)
            sendbuf = np.array(loss_train_local_mean, dtype="float32")
            recvbuf = np.empty(sendbuf.shape, dtype="float32")
            comm_dp.Allreduce(sendbuf, recvbuf)
            loss_train_global_mean = recvbuf / nproc_dp
            sendbuf = np.array(loss_valid_local_mean, dtype="float32")
            recvbuf = np.empty(sendbuf.shape, dtype="float32")
            comm_dp.Allreduce(sendbuf, recvbuf)
            loss_valid_global_mean = recvbuf / nproc_dp
            if rank_mp == 1:
                lst_tmp = [loss_train_global_mean, loss_valid_global_mean, iepoch]
                data = lst_tmp
            else:
                data = None
            data = comm_mp.bcast(data, root=1)
            lst_tmp = data
            lst_loss.append(lst_tmp)
            if rank_mp == 0:
                loss_valid = lst_tmp[1]
            logger.info('Train loss: {0}, Validation loss: {1}'.format(*lst_tmp[:-1]))

        if not param.disable_model_out:
            if rank_dp == 0:
                if loss_valid < loss_valid_min:
                    loss_valid_min = loss_valid
                    if rank_mp == 0:
                        fname_model_encoder = "model_encoder.pth.{0:06d}".format(rank_mp)
                        fname_optimizer_encoder = "optimizer_encoder.pth.{0:06d}".format(rank_mp)
                        # Save model
                        logger.info('Output model: {0}'.format(fname_model_encoder))
                        torch.save(model_encoder.state_dict(), os.path.join(dirpath_output, fname_model_encoder))
                        torch.save(optimizer_encoder.state_dict(), os.path.join(dirpath_output, fname_optimizer_encoder))
                    else:
                        fname_model_decoder = "model_decoder.pth.{0:06d}".format(rank_mp)
                        fname_optimizer_decoder = "optimizer_decoder.pth.{0:06d}".format(rank_mp)
                        # Save model
                        logger.info('Output model: {0}'.format(fname_model_decoder))
                        torch.save(model_decoder.state_dict(), os.path.join(dirpath_output, fname_model_decoder))
                        torch.save(optimizer_decoder.state_dict(), os.path.join(dirpath_output, fname_optimizer_decoder))
    fapp.fapp_end(b"train", 1, 0)

    #return model
    return model_encoder

########################################
# Load flow field
########################################

width = param.xend-param.xsta
height = param.yend-param.ysta
depth = param.zend-param.zsta
logger.debug('width = {0}, height = {1}, depth = {2}'.format(width, height, depth))

# Construct parameters using for input
batchsize_rank = int(param.batchsize / nproc_dp)
logger.debug('batchsize_rank = {0}'.format(batchsize_rank))

if param.block_decomp: # Block decomposition
    step_sta_rank, step_end_rank, step_spc_rank = get_par_data_index_block(param.step_sta, param.step_end, param.step_spc, nproc_dp, rank_dp)
else: # Cyclic decomposition
    step_sta_rank, step_end_rank, step_spc_rank = get_par_data_index_cyclic(param.step_sta, param.step_end, param.step_spc, nproc_dp, rank_dp)
logger.debug('rank_dp = {0}, step_sta_rank = {1}, step_end_rank = {2}, step_spc_rank = {3}'.format(rank_dp, step_sta_rank, step_end_rank, step_spc_rank))

# Load flow field
# Xorg: Original flow field
Xorg = read_input(step_sta_rank, step_end_rank, step_spc_rank, param.xend-param.xsta, param.yend-param.ysta, param.zend-param.zsta, param.ndim, dirpath=param.dirpath_flowfield)
logger.debug('Xorg.shape = {0}'.format(Xorg.shape))

# Input Xmean
# Xmean: Time mean value of original flow field
logger.info('Load Xmean ...')
with open(os.path.join(dirpath_input, 'xmean.ary'), 'rb') as f:
    if param.ndim == 2:
        Xmean = np.fromfile(f, np.float32).reshape(width, height, -1)
    elif param.ndim == 3:
        Xmean = np.fromfile(f, np.float32).reshape(width, height, depth, -1)
logger.debug('Xmean.shape = {0}'.format(Xmean.shape))

# X: fluctuation component of flow field (Eq.10)
X = Xorg - Xmean

if (X.shape[-1] == param.ndim + 1) and (param.use_pressure == False):
    X = X[:,:,:,:,1:]
logger.debug('X.shape = {0}'.format(X.shape))

# Input time series of latent vector of parent hierarchy
if param.hierarchical:
    logger.info('Read time series of latent vector of parent hierarchy ...')
    logger.info('Read time series of latent vector of parent hierarchy ...')
    latent_vector_parent = read_latent_vector(param.dirpath_latent, step_sta_rank, step_end_rank, step_spc_rank)
else:
    latent_vector_parent = None

########################################
# Training
########################################

# Print device name to use
if rank_world == 0:
    logger.info('')
    logger.info('#' * 40)
    logger.info('System')
    logger.info('#' * 40 + '\n')
    logger.info('Device: {0}'.format(device_name))
    logger.info('Precision: {0}'.format(param.precision))
    logger.info('')

# Select network for 2/3-dimension
if param.ndim == 2:
    model_encoder = Encoder2D(nmode=param.nmode_family, use_pressure=param.use_pressure, shape=(width, height))
    model_decoder = Decoder2D(use_pressure=param.use_pressure, shape=(width, height))
elif param.ndim == 3:
    if param.enable_3DAS2D:
        model_encoder = Encoder3DAS2DLN(nmode=param.nmode_family, use_pressure=param.use_pressure, shape=(width, height, depth), use_vae=param.use_vae)
        model_decoder = Decoder3DAS2DLN(use_pressure=param.use_pressure, shape=(width, height, depth))
    else:
        model_encoder = Encoder3D(nmode=param.nmode_family, use_pressure=param.use_pressure, shape=(width, height, depth))
        model_decoder = Decoder3D(use_pressure=param.use_pressure, shape=(width, height, depth))

if param.precision == 'single':
    #model = model.to(device)
    model_encoder = model_encoder.to(device)
    model_decoder = model_decoder.to(device)
elif param.precision == 'half':
    model_encoder = model_encoder.to(device).half()
    model_decoder = model_decoder.to(device).half()

sum_params = 0
for i, p in enumerate(model_encoder.parameters()):
    if p.requires_grad:
        params = p.numel()
        logger.debug(f'Layer {i}, Number of params = {params}')
        sum_params += params
for i, p in enumerate(model_decoder.parameters()):
    if p.requires_grad:
        params = p.numel()
        logger.debug(f'Layer {i}, Number of params = {params}')
        sum_params += params
logger.info(f'Total number of params: {sum_params}')

# Print network structure
if rank_world == 0:
    logger.info('#' * 40)
    logger.info('Network structure')
    logger.info('#' * 40 + '\n')
    #logger.info(model)
    logger.info(model_encoder)
    logger.info(model_decoder)
    logger.info('')

# Select algorithm of optimizer
if param.opt_method == 'SGD':
    optimizer_encoder = optimizers.SGD(model_encoder.parameters(), lr=0.1)
    optimizer_decoder = optimizers.SGD(model_decoder.parameters(), lr=0.1)
elif param.opt_method == 'Momentum':
    optimizer = optimizers.MomentumSGD()
elif param.opt_method == 'AdaGrad':
    optimizer = optimizers.AdaGrad()
elif param.opt_method == 'Adam':
    #optimizer = optimizers.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), eps=1e-07)
    optimizer_encoder = optimizers.Adam(model_encoder.parameters(), lr=0.001, betas=(0.9,0.999), eps=1e-07)
    optimizer_decoder = optimizers.Adam(model_decoder.parameters(), lr=0.001, betas=(0.9,0.999), eps=1e-07)

if param.use_larc:
    optimizer_encoder = LARC(optimizer_encoder)
    optimizer_decoder = LARC(optimizer_decoder)

# Load model if this run is restart
if param.restart == True:
    if rank_mp == 0:
        # Load model
        fname_model_encoder = "model_encoder_res.pth.{0:06d}".format(rank_world)
        logger.info(f"Load model data for restart: {fname_model_encoder}")
        model_encoder.load_state_dict(torch.load(os.path.join(dirpath_output, fname_model_encoder)))
        # Load optimizer
        fname_optimizer_encoder = "optimizer_encoder_res.pth.{0:06d}".format(rank_world)
        logger.info(f"Load optimizer data for restart: {fname_optimizer_encoder}")
        optimizer_encoder.load_state_dict(torch.load(os.path.join(dirpath_output, fname_optimizer_encoder)))
    else:
        # Load model
        fname_model_decoder = "model_decoder_res.pth.{0:06d}".format(rank_world)
        logger.info(f"Load model data for restart: {fname_model_decoder}")
        model_decoder.load_state_dict(torch.load(os.path.join(dirpath_output, fname_model_decoder)))
        # Load optimizer
        fname_optimizer_decoder = "optimizer_decoder_res.pth.{0:06d}".format(rank_world)
        logger.info(f"Load optimizer data for restart: {fname_optimizer_decoder}")
        optimizer_decoder.load_state_dict(torch.load(os.path.join(dirpath_output, fname_optimizer_decoder)))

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

if param.prof == 'Tracer':
    with torch.autograd.profiler.profile(use_cuda=use_cuda, record_shapes=True) as prof:
        #model = train_my_NN_batch(model, optimizer, X_.astype(np.float32), X_.astype(np.float32), nepoch = param.nepoch, batchsize = batchsize_rank)
        _ = train_my_NN_batch(model_encoder, model_decoder, optimizer_encoder, optimizer_decoder, X_.astype(np.float32), X_.astype(np.float32), latent_vector_parent, nepoch = param.nepoch, batchsize = batchsize_rank)
else:
        model = train_my_NN_batch(model_encoder, model_decoder, optimizer_encoder, optimizer_decoder, X_.astype(np.float32), X_.astype(np.float32), latent_vector_parent, nepoch = param.nepoch, batchsize = batchsize_rank)

tend = time.perf_counter()

if param.prof == 'cProfile':
    pr.disable()

if param.prof == 'cProfile':
    stats = pstats.Stats(pr)
    print("sort by cumtime")
    stats.sort_stats('cumtime')
    print(stats.print_stats())
    stats.dump_stats('cprof.stats.{0:06d}'.format(rank_world))
elif param.prof == 'Tracer':
    print(prof.key_averages().table(sort_by="self_cpu_time_total"))
    prof.export_chrome_trace("./trace.json.{0:06d}".format(rank_world))

logger.info('Elapsed time = {0} sec.\n'.format(tend - tsta))

# Output model and optimier of last step for restart
if rank_mp == 0:
    # Save model
    fname_model_encoder = "model_encoder_res.pth.{0:06d}".format(rank_world)
    logger.info(f"Save model data for restart: {fname_model_encoder}")
    torch.save(model_encoder.state_dict(), os.path.join(dirpath_output, fname_model_encoder))
    # Save optimizer
    fname_optimizer_encoder = "optimizer_encoder_res.pth.{0:06d}".format(rank_world)
    logger.info(f"Save optimizer data for restart: {fname_optimizer_encoder}")
    torch.save(optimizer_encoder.state_dict(), os.path.join(dirpath_output, fname_optimizer_encoder))
else:
    # Save model
    fname_model_decoder = "model_decoder_res.pth.{0:06d}".format(rank_world)
    logger.info(f"Save model data for restart: {fname_model_decoder}")
    torch.save(model_decoder.state_dict(), os.path.join(dirpath_output, fname_model_decoder))
    # Save optimizer
    fname_optimizer_decoder = "optimizer_decoder_res.pth.{0:06d}".format(rank_world)
    logger.info(f"Save optimizer data for restart: {fname_optimizer_decoder}")
    torch.save(optimizer_decoder.state_dict(), os.path.join(dirpath_output, fname_optimizer_decoder))

# Output training history
if rank_dp == 0 and rank_mp == 0:
    with open(os.path.join(dirpath_output, 'history.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerows(lst_loss)

