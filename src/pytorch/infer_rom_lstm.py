#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
Inference script for Reduced Order Model(ROM) using LSTM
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

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

nproc = 1
rank = 0

# Make required directory
#dirpath_input1 = '../results/infer_mdcnnae_modelpar'
dirpath_input2 = '../results/train_rom_lstm'
dirpath_output = '../results/infer_rom_lstm'
dirpath_log = '../log/infer_rom_lstm'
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
# Load time series of latent vector
########################################

# Construct parameters using for input
step_sta_rank = param.step_sta + param.step_spc * rank
step_end_rank = min(param.step_end + param.step_spc * rank, param.step_end)
step_spc_rank = param.step_spc * nproc
logger.debug('rank = {0}, step_sta_rank = {1}, step_end_rank = {2}, step_spc_rank = {3}'.format(rank, step_sta_rank, step_end_rank, step_spc_rank))

print('Read time series of latent vector ...')
logger.info('Read time series of latent vector ...')
latent_vector_ref = read_latent_vector(param.dirpath_latent, step_sta_rank, step_sta_rank + param.lstm_seq_len * step_spc_rank, step_spc_rank)

########################################
# Inference
########################################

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

# Load model
print("Load model file\n")
logger.info("Load model file")
model.load_state_dict(torch.load(os.path.join(dirpath_input2, "model.pth")))

if param.prof == 'cProfile':
    pr = cProfile.Profile()
    pr.enable()

# Inference

tsta = time.perf_counter()

print('Output inferred time series of latent vector as numpy array')
logger.info('Output inferred time series of latent vector as numpy array')
latent_vector_tmp = latent_vector_ref[:param.lstm_seq_len]
nsteps = int((step_end_rank - step_sta_rank) / step_spc_rank)
for i in range(nsteps-param.lstm_seq_len+1):
    latent_vector_infer_tmp = model(torch.from_numpy(latent_vector_tmp.reshape(latent_vector_tmp.shape[0], 1, latent_vector_tmp.shape[1]))).detach().numpy().reshape(-1, latent_vector_tmp.shape[1])
    fname = 'latent_vector_{0:010d}.ary'.format(step_sta_rank + i * step_spc_rank)
    print('Output {0}'.format(fname))
    logger.info('Output {0}'.format(fname))
    latent_vector_infer_tmp[-1].tofile(os.path.join(dirpath_output, fname))
    latent_vector_tmp = np.concatenate([latent_vector_tmp[1:], latent_vector_infer_tmp[-1:]])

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

