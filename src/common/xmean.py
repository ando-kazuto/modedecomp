#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
Make Xmean file
"""

import os, sys; sys.path.append('../src/common')
import toml

from util import *
from parameter import Parameter
from preprocess import preprocess

from log import Logger

args = sys.argv
if len(args) == 1:
    raise Exception("Specify configuration file!")
elif len(args) >= 3:
    raise Exception("Too many configuration files is specified!")
fpath_param = sys.argv[1]

nproc = 1
rank = 0

# Make required directory
dirpath_output = '../results/xmean'
dirpath_log = '../log/xmean'
os.makedirs(dirpath_output, exist_ok=True)
os.makedirs(dirpath_log, exist_ok=True)

param = Parameter(fpath_param)
preprocess(param)

logger = Logger(dirpath_log, param, rank).logger

lst_steps = [x for x in range(param.step_sta, param.step_end, param.step_spc)]
lst_Xorg = []
for i in range(param.xmean_ndecomp):
    lst_steps_decomp = get_decomposed_list_block(lst_steps, param.xmean_ndecomp, i)
    nsta = lst_steps_decomp[0]
    nend = lst_steps_decomp[-1]

    # Load flow field
    # Xorg: Original flow field
    Xorg = read_input(nsta, nend + param.step_spc, param.step_spc, param.xend-param.xsta, param.yend-param.ysta, param.zend-param.zsta, param.ndim, dirpath=param.dirpath_flowfield)
    lst_Xorg.append(Xorg)

Xorg = np.concatenate(lst_Xorg, axis=0)

# Xmean: Time mean value of original flow field
logger.info("Evaluate time mean of flow field")
Xmean = Xorg.mean(axis=0)

# Output Xmean
logger.info("Output time mean of flow field as numpy array")
Xmean.tofile(os.path.join(dirpath_output, 'xmean.ary'))
