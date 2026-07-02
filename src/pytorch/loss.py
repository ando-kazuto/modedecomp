#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
User defined loss function for PyTorch
"""

import torch
import torch.nn.functional as F

import os, sys; sys.path.append('../src/common')
import logging

logger = logging.getLogger(__name__)

#cellsize_x = cellsize_y = 0.02604167
#cellsize_z = 0.10416667
cellsize_x = cellsize_y = 1
cellsize_z = 0.10416667 / 0.02604167

#---------------------------------------
# 1st-order differential
#---------------------------------------

# 1st-order differential loss (1st-order accuracy)
def loss_func_diff1st_acc1st(y_true, y_pred):
    # X-direction
    diff_true_i = (y_true[:,:,:-1,:,:] - y_true[:,:,1:,:,:]) / cellsize_x
    diff_pred_i = (y_pred[:,:,:-1,:,:] - y_pred[:,:,1:,:,:]) / cellsize_x

    # Y-direction
    diff_true_j = (y_true[:,:,:,:-1,:] - y_true[:,:,:,1:,:]) / cellsize_y
    diff_pred_j = (y_pred[:,:,:,:-1,:] - y_pred[:,:,:,1:,:]) / cellsize_y

    # Z-direction
    diff_true_k = (y_true[:,:,:,:,:-1] - y_true[:,:,:,:,1:]) / cellsize_z
    diff_pred_k = (y_pred[:,:,:,:,:-1] - y_pred[:,:,:,:,1:]) / cellsize_z

    # Summarize X, Y, and Z
    eps_gi = torch.abs(diff_true_i - diff_pred_i)
    eps_gj = torch.abs(diff_true_j - diff_pred_j)
    eps_gk = torch.abs(diff_true_k - diff_pred_k)

    #eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1]) / 2.)
    eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1]  + eps_gk[:,:,:-1,:-1,:]) / 3.)

    return eps_g

# 1st-order differential loss (4points accuracy)
def loss_func_diff1st_acc4p(y_true, y_pred):
    # X-direction
    diff_true_i = y_true[:,:,:-1,:,:] - y_true[:,:,1:,:,:]
    diff_pred_i = y_pred[:,:,:-1,:,:] - y_pred[:,:,1:,:,:]

    # Y-direction
    diff_true_j = y_true[:,:,:,:-1,:] - y_true[:,:,:,1:,:]
    diff_pred_j = y_pred[:,:,:,:-1,:] - y_pred[:,:,:,1:,:]

    # Z-direction
    diff_true_k = y_true[:,:,:,:,:-1] - y_true[:,:,:,:,1:]
    diff_pred_k = y_pred[:,:,:,:,:-1] - y_pred[:,:,:,:,1:]

    # XY-plane 1
    diff_true_ij1 = y_true[:,:,:-1,:-1,:] - y_true[:,:,1:,1:,:]
    diff_pred_ij1 = y_pred[:,:,:-1,:-1,:] - y_pred[:,:,1:,1:,:]

    # XY-plane 2
    diff_true_ij2 = y_true[:,:,:-1,1:,:] - y_true[:,:,1:,:-1,:]
    diff_pred_ij2 = y_pred[:,:,:-1,1:,:] - y_pred[:,:,1:,:-1,:]

    # XZ-plane 1
    diff_true_ik1 = y_true[:,:,:-1,:,:-1] - y_true[:,:,1:,:,1:]
    diff_pred_ik1 = y_pred[:,:,:-1,:,:-1] - y_pred[:,:,1:,:,1:]

    # XZ-plane 2
    diff_true_ik2 = y_true[:,:,:-1,:,1:] - y_true[:,:,1:,:,:-1]
    diff_pred_ik2 = y_pred[:,:,:-1,:,1:] - y_pred[:,:,1:,:,:-1]

    # YZ-plane 1
    diff_true_jk1 = y_true[:,:,:,:-1,:-1] - y_true[:,:,:,1:,1:]
    diff_pred_jk1 = y_pred[:,:,:,:-1,:-1] - y_pred[:,:,:,1:,1:]

    # YZ-plane 2
    diff_true_jk2 = y_true[:,:,:,:-1,1:] - y_true[:,:,:,1:,:-1]
    diff_pred_jk2 = y_pred[:,:,:,:-1,1:] - y_pred[:,:,:,1:,:-1]

    # Summarize X, Y, and Z
    eps_gi = torch.abs(diff_true_i - diff_pred_i)
    eps_gj = torch.abs(diff_true_j - diff_pred_j)
    eps_gk = torch.abs(diff_true_k - diff_pred_k)
    eps_gij1 = torch.abs(diff_true_ij1 - diff_pred_ij1)
    eps_gij2 = torch.abs(diff_true_ij2 - diff_pred_ij2)
    eps_gik1 = torch.abs(diff_true_ik1 - diff_pred_ik1)
    eps_gik2 = torch.abs(diff_true_ik2 - diff_pred_ik2)
    eps_gjk1 = torch.abs(diff_true_jk1 - diff_pred_jk1)
    eps_gjk2 = torch.abs(diff_true_jk2 - diff_pred_jk2)
    #eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1]) / 2.)
    #eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1] + eps_gij1[:,:,:,:,:-1] + eps_gij2[:,:,:,:,:-1]) / 4.)
    eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1] + eps_gk[:,:,:-1,:-1,:]\
                      + eps_gij1[:,:,:,:,:-1] + eps_gij2[:,:,:,:,:-1]
                      + eps_gik1[:,:,:,:-1,:] + eps_gik2[:,:,:,:-1,:]
                      + eps_gjk1[:,:,:-1,:,:] + eps_gjk2[:,:,:-1,:,:]) / 9.)
    #eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1]  + eps_gk[:,:,:-1,:-1,:]) / 3.)

    return eps_g

# 1st-order differential loss (4points accuracy)
def loss_func_diff1st_acc4p_2d(y_true, y_pred):
    ## X-direction
    #diff_true_i = y_true[:,:,:-1,:] - y_true[:,:,1:,:]
    #diff_pred_i = y_pred[:,:,:-1,:] - y_pred[:,:,1:,:]

    ## Y-direction
    #diff_true_j = y_true[:,:,:,:-1] - y_true[:,:,:,1:]
    #diff_pred_j = y_pred[:,:,:,:-1] - y_pred[:,:,:,1:]

    ## XY-plane 1
    #diff_true_ij1 = y_true[:,:,:-1,:-1] - y_true[:,:,1:,1:]
    #diff_pred_ij1 = y_pred[:,:,:-1,:-1] - y_pred[:,:,1:,1:]

    ## XY-plane 2
    #diff_true_ij2 = y_true[:,:,:-1,1:] - y_true[:,:,1:,:-1]
    #diff_pred_ij2 = y_pred[:,:,:-1,1:] - y_pred[:,:,1:,:-1]

    ## Summarize X and Y
    #eps_gi = torch.abs(diff_true_i - diff_pred_i)
    #eps_gj = torch.abs(diff_true_j - diff_pred_j)
    #eps_gij1 = torch.abs(diff_true_ij1 - diff_pred_ij1)
    #eps_gij2 = torch.abs(diff_true_ij2 - diff_pred_ij2)
    ##eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1]) / 2.)
    #eps_g = torch.mean((eps_gi[:,:,:,:-1] + eps_gj[:,:,:-1,:] + eps_gij1 + eps_gij2) / 4.)
    ##eps_g = torch.mean((eps_gi[:,:,:,:-1,:-1] + eps_gj[:,:,:-1,:,:-1]  + eps_gk[:,:,:-1,:-1,:]) / 3.)

    #del diff_true_i, diff_pred_i
    #del diff_true_j, diff_pred_j
    #del diff_true_ij1, diff_pred_ij1
    #del diff_true_ij2, diff_pred_ij2
    #del eps_gi, eps_gj, eps_gij1, eps_gij2
    eps_g = torch.mean((torch.abs(y_true[:,:,:-1,:] - y_true[:,:,1:,:] - (y_pred[:,:,:-1,:] - y_pred[:,:,1:,:]))[:,:,:,:-1]
                      + torch.abs(y_true[:,:,:,:-1] - y_true[:,:,:,1:] - (y_pred[:,:,:,:-1] - y_pred[:,:,:,1:]))[:,:,:-1,:]
                      + torch.abs(y_true[:,:,:-1,:-1] - y_true[:,:,1:,1:] - (y_pred[:,:,:-1,:-1] - y_pred[:,:,1:,1:]))
                      + torch.abs(y_true[:,:,:-1,1:] - y_true[:,:,1:,:-1] - (y_pred[:,:,:-1,1:] - y_pred[:,:,1:,:-1]))) / 4.)

    return eps_g

# 1st-order differential loss (4th-order accuracy)
def loss_func_diff1st_acc4th(y_true, y_pred):
    # X-direction
    diff_true_i = (-y_true[:,:,:-4,:,:] + 8 * y_true[:,:,1:-3,:,:] - 8 * y_true[:,:,3:-1,:,:] + y_true[:,:,4:,:,:]) / (12 * cellsize_x)
    diff_pred_i = (-y_pred[:,:,:-4,:,:] + 8 * y_pred[:,:,1:-3,:,:] - 8 * y_pred[:,:,3:-1,:,:] + y_pred[:,:,4:,:,:]) / (12 * cellsize_x)

    # Y-direction
    diff_true_j = (-y_true[:,:,:,:-4,:] + 8 * y_true[:,:,:,1:-3,:] - 8 * y_true[:,:,:,3:-1,:] + y_true[:,:,:,4:,:]) / (12 * cellsize_y)
    diff_pred_j = (-y_pred[:,:,:,:-4,:] + 8 * y_pred[:,:,:,1:-3,:] - 8 * y_pred[:,:,:,3:-1,:] + y_pred[:,:,:,4:,:]) / (12 * cellsize_y)

    # Z-direction
    diff_true_k = (-y_true[:,:,:,:,:-4] + 8 * y_true[:,:,:,:,1:-3] - 8 * y_true[:,:,:,:,3:-1] + y_true[:,:,:,:,4:]) / (12 * cellsize_z)
    diff_pred_k = (-y_pred[:,:,:,:,:-4] + 8 * y_pred[:,:,:,:,1:-3] - 8 * y_pred[:,:,:,:,3:-1] + y_pred[:,:,:,:,4:]) / (12 * cellsize_z)

    # Summarize X, Y, and Z
    eps_gi = torch.abs(diff_true_i - diff_pred_i)
    eps_gj = torch.abs(diff_true_j - diff_pred_j)
    eps_gk = torch.abs(diff_true_k - diff_pred_k)

    eps_g = torch.mean((eps_gi[:,:,:,:-4,:-4] + eps_gj[:,:,:-4,:,:-4]) / 2.)
    #eps_g = torch.mean((eps_gi[:,:,:,:-4,:-4] + eps_gj[:,:,:-4,:,:-4]  + eps_gk[:,:,:-4,:-4,:]) / 3.)

    return eps_g

#---------------------------------------
# 2nd-order differential
#---------------------------------------

# 2nd-order differential loss (2nd-order accuracy)
def loss_func_diff2nd_acc2nd(y_true, y_pred):
    # X-direction
    diff_true_i = (y_true[:,:,:-2,:,:] + y_true[:,:,2:,:,:] - 2 * y_true[:,:,1:-1,:,:]) / (cellsize_x ** 2)
    diff_pred_i = (y_pred[:,:,:-2,:,:] + y_pred[:,:,2:,:,:] - 2 * y_pred[:,:,1:-1,:,:]) / (cellsize_x ** 2)

    # Y-direction
    diff_true_j = (y_true[:,:,:,:-2,:] + y_true[:,:,:,2:,:] - 2 * y_true[:,:,:,1:-1,:]) / (cellsize_y ** 2)
    diff_pred_j = (y_pred[:,:,:,:-2,:] + y_pred[:,:,:,2:,:] - 2 * y_pred[:,:,:,1:-1,:]) / (cellsize_y ** 2)

    # Z-direction
    diff_true_k = (y_true[:,:,:,:,:-2] + y_true[:,:,:,:,2:] - 2 * y_true[:,:,:,:,1:-1]) / (cellsize_z ** 2)
    diff_pred_k = (y_pred[:,:,:,:,:-2] + y_pred[:,:,:,:,2:] - 2 * y_pred[:,:,:,:,1:-1]) / (cellsize_z ** 2)

    # Summarize X, Y, and Z
    eps_gi = torch.abs(diff_true_i - diff_pred_i)
    eps_gj = torch.abs(diff_true_j - diff_pred_j)
    eps_gk = torch.abs(diff_true_k - diff_pred_k)

    #eps_g = torch.mean((eps_gi[:,:,:,:-2,:-2] + eps_gj[:,:,:-2,:,:-2]) / 2.)
    eps_g = torch.mean((eps_gi[:,:,:,:-2,:-2] + eps_gj[:,:,:-2,:,:-2]  + eps_gk[:,:,:-2,:-2,:]) / 3.)

    return eps_g

# 2nd-order differential loss (4points accuracy)
def loss_func_diff2nd_acc4p(y_true, y_pred):
    # X-direction
    diff_true_i = y_true[:,:,:-2,:,:] + y_true[:,:,2:,:,:] - 2 * y_true[:,:,1:-1,:,:]
    diff_pred_i = y_pred[:,:,:-2,:,:] + y_pred[:,:,2:,:,:] - 2 * y_pred[:,:,1:-1,:,:]

    # Y-direction
    diff_true_j = y_true[:,:,:,:-2,:] + y_true[:,:,:,2:,:] - 2 * y_true[:,:,:,1:-1,:]
    diff_pred_j = y_pred[:,:,:,:-2,:] + y_pred[:,:,:,2:,:] - 2 * y_pred[:,:,:,1:-1,:]

    # XY-plane 1
    diff_true_ij1 = y_true[:,:,:-2,:-2,:] + y_true[:,:,2:,2:,:] - 2 * y_true[:,:,1:-1,1:-1,:]
    diff_pred_ij1 = y_pred[:,:,:-2,:-2,:] + y_pred[:,:,2:,2:,:] - 2 * y_pred[:,:,1:-1,1:-1,:]

    # XY-plane 2
    diff_true_ij2 = y_true[:,:,:-2,2:,:] + y_true[:,:,2:,:-2,:] - 2 * y_true[:,:,1:-1,1:-1,:]
    diff_pred_ij2 = y_pred[:,:,:-2,2:,:] + y_pred[:,:,2:,:-2,:] - 2 * y_pred[:,:,1:-1,1:-1,:]

    # Z-direction
    diff_true_k = y_true[:,:,:,:,:-2] + y_true[:,:,:,:,2:] - 2 * y_true[:,:,:,:,1:-1]
    diff_pred_k = y_pred[:,:,:,:,:-2] + y_pred[:,:,:,:,2:] - 2 * y_pred[:,:,:,:,1:-1]

    # Summarize X, Y, and Z
    eps_gi = torch.abs(diff_true_i - diff_pred_i)
    eps_gj = torch.abs(diff_true_j - diff_pred_j)
    eps_gij1 = torch.abs(diff_true_ij1 - diff_pred_ij1)
    eps_gij2 = torch.abs(diff_true_ij2 - diff_pred_ij2)
    eps_gk = torch.abs(diff_true_k - diff_pred_k)

    #eps_g = torch.mean((eps_gi[:,:,:,:-2,:-2] + eps_gj[:,:,:-2,:,:-2]) / 2.)
    eps_g = torch.mean((eps_gi[:,:,:,:-2,:-2] + eps_gj[:,:,:-2,:,:-2] + eps_gij1[:,:,:,:,:-2] + eps_gij2[:,:,:,:,:-2]) / 4.)
    #eps_g = torch.mean((eps_gi[:,:,:,:-2,:-2] + eps_gj[:,:,:-2,:,:-2]  + eps_gk[:,:,:-2,:-2,:]) / 3.)

    return eps_g

#---------------------------------------
# 3rd-order differential
#---------------------------------------

# 3rd-order differential loss (3rd-order accuracy)
def loss_func_diff3rd_acc3rd(y_true, y_pred):
    # X-direction
    diff_true_i = (-y_true[:,:,:-6,:,:] + 3 * y_true[:,:,2:-4,:,:] - 3 * y_true[:,:,4:-2,:,:] + y_true[:,:,6:,:,:]) / ((2 * cellsize_x) ** 3)
    diff_pred_i = (-y_pred[:,:,:-6,:,:] + 3 * y_pred[:,:,2:-4,:,:] - 3 * y_pred[:,:,4:-2,:,:] + y_pred[:,:,6:,:,:]) / ((2 * cellsize_x) ** 3)

    # Y-direction
    diff_true_j = (-y_true[:,:,:,:-6,:] + 3 * y_true[:,:,:,2:-4,:] - 3 * y_true[:,:,:,4:-2,:] + y_true[:,:,:,6:,:]) / ((2 * cellsize_y) ** 3)
    diff_pred_j = (-y_pred[:,:,:,:-6,:] + 3 * y_pred[:,:,:,2:-4,:] - 3 * y_pred[:,:,:,4:-2,:] + y_pred[:,:,:,6:,:]) / ((2 * cellsize_y) ** 3)

    # Z-direction
    diff_true_k = (-y_true[:,:,:,:,:-6] + 3 * y_true[:,:,:,:,2:-4] - 3 * y_true[:,:,:,:,4:-2] + y_true[:,:,:,:,6:]) / ((2 * cellsize_z) ** 3)
    diff_pred_k = (-y_pred[:,:,:,:,:-6] + 3 * y_pred[:,:,:,:,2:-4] - 3 * y_pred[:,:,:,:,4:-2] + y_pred[:,:,:,:,6:]) / ((2 * cellsize_z) ** 3)

    # Summarize X, Y, and Z
    eps_gi = torch.abs(diff_true_i - diff_pred_i)
    eps_gj = torch.abs(diff_true_j - diff_pred_j)
    eps_gk = torch.abs(diff_true_k - diff_pred_k)

    #eps_g = torch.mean((eps_gi[:,:,:,:-6,:-6] + eps_gj[:,:,:-6,:,:-6]) / 2.)
    eps_g = torch.mean((eps_gi[:,:,:,:-6,:-6] + eps_gj[:,:,:-6,:,:-6] + eps_gk[:,:,:-6,:-6,:]) / 3.)

    return eps_g

def loss_func(y_true, y_pred, ratio_diff=0.5):
    #---------------------------------------
    # Mean squared error
    #---------------------------------------
    eps_m = F.mse_loss(y_true, y_pred)

    #---------------------------------------
    # Gradient differential loss
    #---------------------------------------

    # 1st-order differential
    #eps_g1 = loss_func_diff1st_acc1st(y_true, y_pred) # 1st-order accuracy
    #eps_g1 = loss_func_diff1st_acc4p(y_true, y_pred) # 4 points
    eps_g1 = loss_func_diff1st_acc4p_2d(y_true, y_pred) # 4 points
    #eps_g1 = loss_func_diff1st_acc4th(y_true, y_pred) # 4th-order accuracy

    # 2nd-order differential
    #eps_g2 = loss_func_diff2nd_acc2nd(y_true, y_pred) # 2nd-order accuracy
    #eps_g2 = loss_func_diff2nd_acc4p(y_true, y_pred) # 4 points

    # 3rd-order differential
    #eps_g3 = loss_func_diff3rd_acc3rd(y_true, y_pred) # 3rd-order accuracy

    eps_g = eps_g1 # Only 1st-order differential
    #eps_g = eps_g2 # Only 2nd-order differential
    #eps_g = eps_g3 # Only 3rd-order differential
    #eps_g = (eps_g1 + eps_g2) / 2.
    #eps_g = (eps_g2 + eps_g3) / 2. # 2nd- and 3rd-order differential
    #eps_g = (eps_g1 + eps_g2 + eps_g3) / 3. # 1st-, 2nd- and 3rd-order differential

    #---------------------------------------
    # Summary
    #---------------------------------------

    eps = (1. - ratio_diff) * eps_m + ratio_diff * eps_g

    del eps_g1
    del eps_m, eps_g

    del y_true, y_pred

    return eps

def rearrange(x):
    xmin = x.min()
    x_ = x - xmin
    return x_ / x_.max()

def loss_func_vae(y_pred, y_true, mu, log_var):
    """
    For VAE (Variational Autoencoder)
    """

    # Reconstruction term
    #eps1 = F.cross_entropy(y_pred, y_true)
    #eps1 = -(y_true * torch.log(y_pred)).mean()
    #loss_reconst = F.mse_loss(y_pred, y_true)
    loss_reconst = torch.sum((y_pred - y_true) ** 2, [x for x in range(1, y_pred.dim())])
    logger.debug('loss_reconst = {0}'.format(loss_reconst.mean()))

    # Kullback-Leibler divergence
    beta = 1e+0
    loss_kl = beta * -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), 1)
    logger.debug('loss_kl = {0}'.format(loss_kl.mean()))

    eps = (loss_reconst + loss_kl).mean()
    #print(f'eps = {eps}, eps1 = {eps1}, y_pred = {y_pred.mean()}, y_true = {y_true.mean()}, eps2 = {eps2}, mu = {mu.mean()}, var = {log_var.exp().mean()}')

    del y_true, y_pred

    return eps

