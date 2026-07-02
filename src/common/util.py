#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""

"""

import os, sys; sys.path.append('../src/common')
import logging

import numpy as np

logger = logging.getLogger(__name__)

def read_input(step_sta, step_end, step_spc, width, height, depth=None, ndim=2, dirpath='../flowfield/CUBE.3D.uvw', na_header='na_nn'):
    na_nn=[]
    fname = '{0}/{1}_{2:010d}_{3:010d}.ary'.format(dirpath, na_header, step_sta, step_end - step_spc)
    if os.path.exists(fname): # Concatinated file exists
        logger.info('Reading {0}'.format(fname))
        nsteps = int((step_end - step_sta) / step_spc)
        # load ndarray
        with open(fname, 'rb') as f:
            if ndim == 2:
                na_nn = np.fromfile(f, np.float32).reshape(nsteps, width, height, -1)
            elif ndim == 3:
                na_nn = np.fromfile(f, np.float32).reshape(nsteps, width, height, depth, -1)
    else: # Concatinated file doesn't exist (Read multiple files sequentially)
        lst_na = []
        for i, istep in enumerate(range(step_sta, step_end, step_spc)):
            fname = '{0}/{1}_{2:010d}.ary'.format(dirpath, na_header, istep)
            logger.info('Reading {0}'.format(fname))
            # load ndarray
            with open(fname, 'rb') as f:
                if ndim == 2:
                    obj = np.fromfile(f, np.float32).reshape(1, width, height, -1)
                elif ndim == 3:
                    obj = np.fromfile(f, np.float32).reshape(1, width, height, depth, -1)
            lst_na.append(obj)
        na_nn = np.concatenate(lst_na,axis=0)
    return na_nn

def read_latent_vector(dirpath_input, step_sta, step_end, step_spc):
    fpath = os.path.join(dirpath_input, 'latent_vector_{0:010d}_{1:010d}.ary'.format(step_sta, step_end - step_spc))
    nsteps = int((step_end - step_sta) / step_spc)
    if os.path.exists(fpath): # Concatinated file exists
        logger.debug('{0} is found'.format(fpath))
        logger.info('Reading {0}'.format(fpath))
        with open(fpath, 'rb') as f:
            latent_vector = np.fromfile(f, np.float32).reshape(nsteps, -1)
    else: # Concatinated file doesn't exist (Read multiple files sequentially)
        logger.debug('{0} is not found'.format(fpath))
        lst_na = []
        for i, istep in enumerate(range(step_sta, step_end, step_spc)):
            fpath = os.path.join(dirpath_input, 'latent_vector_{0:010d}.ary'.format(istep))
            logger.info('Reading {0}'.format(fpath))
            lst_na.append(np.fromfile(fpath, 'f'))
        latent_vector = np.array(lst_na)
    return latent_vector

def get_decomposed_list_cyclic(lst, ndecomp, myid):
    return [x for i, x in enumerate(lst) if (i - myid)  % ndecomp == 0]
 
def get_decomposed_list_block(lst, ndecomp, myid):
    bsize = len(lst) // ndecomp
    return [x for i, x in enumerate(lst) if bsize*myid+min(myid,len(lst)%ndecomp)<=i and i<bsize*(myid+1)+min(myid+1,len(lst)%ndecomp)]

def clipping(grads, max_norm=1e+0):
    total_norm = 0
    for grad in grads:
        total_norm += (grad ** 2).sum()
    logger.debug(f'Total norm: {total_norm}')
    rate = max_norm / (total_norm + sys.float_info.min)
    if rate < 1:
        for grad in grads:
            grad *= rate
        logger.debug(f'Gradient is clipped (rate: {rate})')
