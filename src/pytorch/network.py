#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science


"""
MD-CNN-AE: PyTorch implementation
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from itertools import chain

from loss import loss_func
#import fapp

logger = logging.getLogger(__name__)

class MDCNNAE(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, use_vae=False):
        super(MDCNNAE, self).__init__()
        self.nmode = nmode
        cn = 2 if use_pressure == False else 3
        self.use_vae = use_vae
        # Encoder
        self.l1 = nn.Conv2d(cn, 16, 3, 1, 1)
        self.l2 = nn.Conv2d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv2d(8, 8, 3, 1, 1)
        self.l4 = nn.Conv2d(8, 8, 3, 1, 1)
        self.l5 = nn.Conv2d(8, 4, 3, 1, 1)
        self.l6 = nn.Conv2d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear(6*3*4, nmode)
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, 6*3*4))
            lst_ld12.append(nn.Conv2d(4, 4, 3, 1, 1))
            lst_ld13.append(nn.Conv2d(4, 8, 3, 1, 1))
            lst_ld14.append(nn.Conv2d(8, 8, 3, 1, 1))
            lst_ld15.append(nn.Conv2d(8, 8, 3, 1, 1))
            lst_ld16.append(nn.Conv2d(8, 16, 3, 1, 1))
            lst_ld17.append(nn.Conv2d(16, cn, 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        for i in range(nmode):
            initialW(self.ld11[i].weight)
            initialW(self.ld12[i].weight)
            initialW(self.ld13[i].weight)
            initialW(self.ld14[i].weight)
            initialW(self.ld15[i].weight)
            initialW(self.ld16[i].weight)
            initialW(self.ld17[i].weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        for i in range(nmode):
            nn.init.zeros_(self.ld11[i].bias)
            nn.init.zeros_(self.ld12[i].bias)
            nn.init.zeros_(self.ld13[i].bias)
            nn.init.zeros_(self.ld14[i].bias)
            nn.init.zeros_(self.ld15[i].bias)
            nn.init.zeros_(self.ld16[i].bias)
            nn.init.zeros_(self.ld17[i].bias)

        if self.use_vae:
            initialW(self.fc_mu.weight)
            initialW(self.fc_var.weight)

            nn.init.zeros_(self.fc_mu.bias)
            nn.init.zeros_(self.fc_var.bias)

    def __call__(self, x, training=True):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,6*3*4)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            if training:
                # Training
                z = mu + torch.exp(log_var / 2) * eps
            else:
                # Inference
                z = mu
        else:
            z = h8

        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = z[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = torch.tanh(self.ld11[i](l10)).view(-1, 4, 6, 3)
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=h5.shape[2:])
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = torch.tanh(self.ld12[i](h11))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=h4.shape[2:])
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = torch.tanh(self.ld13[i](h12))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=h3.shape[2:])
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = torch.tanh(self.ld14[i](h13))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=h2.shape[2:])
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = torch.tanh(self.ld15[i](h14))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=h1.shape[2:])
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = torch.tanh(self.ld16[i](h15))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=x.shape[2:])
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.ld17[i](h16)
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        if self.use_vae:
            return torch.stack(lst_xd).sum(dim=0), mu, log_var
        else:
            return torch.stack(lst_xd).sum(dim=0)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class Encoder2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, use_vae=False, shape=(384,192)):
        super(Encoder2D, self).__init__()
        self.nmode = nmode
        cn = 2 if use_pressure == False else 3
        self.shape = shape
        self.use_vae = use_vae
        # Encoder
        self.l1 = nn.Conv2d(cn, 16, 3, 1, 1)
        self.l2 = nn.Conv2d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv2d(8, 8, 3, 1, 1)
        self.l4 = nn.Conv2d(8, 8, 3, 1, 1)
        self.l5 = nn.Conv2d(8, 4, 3, 1, 1)
        self.l6 = nn.Conv2d(4, 4, 3, 1, 1)
        #self.l7 = nn.Linear(6*3*4, nmode)
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*4, nmode)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        if self.use_vae:
            initialW(self.fc_mu.weight)
            initialW(self.fc_var.weight)

            nn.init.zeros_(self.fc_mu.bias)
            nn.init.zeros_(self.fc_var.bias)

    def __call__(self, x, training=True):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        #h7 = h6.reshape(-1,6*3*4)
        h7 = h6.reshape(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*4)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            if training:
                # Training
                z = mu + torch.exp(log_var / 2) * eps
            else:
                # Inference
                z = mu
            return z, mu, log_var
        else:
            return h8

class Decoder2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, use_pressure=False, use_vae=False, shape=(384,192)):
        super(Decoder2D, self).__init__()
        cn = 2 if use_pressure == False else 3
        self.shape = shape
        self.use_vae = use_vae
        # Decoder
        #self.ld11 = nn.Linear(1, 6*3*4)
        self.ld11 = nn.Linear(1, (self.shape[0]//2**6)*(self.shape[1]//2**6)*4)
        self.ld12 = nn.Conv2d(4, 4, 3, 1, 1)
        self.ld13 = nn.Conv2d(4, 8, 3, 1, 1)
        self.ld14 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv2d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv2d(16, cn, 3, 1, 1)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        z = x
        del x
        # Decoder
        l10 = z[:].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        #l11 = torch.tanh(self.ld11[i](l10)).view(-1, 4, 6, 3)
        l11 = torch.tanh(self.ld11(l10)).view(-1, 4, self.shape[0]//2**6, self.shape[1]//2**6)
        logger.debug('l11: {0}'.format(l11.shape))
        h11 = F.interpolate(l11, size=(self.shape[0]//2**5, self.shape[1]//2**5))
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        logger.debug('l12: {0}'.format(l12.shape))
        h12 = F.interpolate(l12, size=(self.shape[0]//2**4, self.shape[1]//2**4))
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        logger.debug('l13: {0}'.format(l13.shape))
        h13 = F.interpolate(l13, size=(self.shape[0]//2**3, self.shape[1]//2**3))
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l14, size=(self.shape[0]//2**2, self.shape[1]//2**2))
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=(self.shape[0]//2, self.shape[1]//2))
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=(self.shape[0], self.shape[1]))
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

class CCNNAE(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False):
        super(CCNNAE, self).__init__()
        self.nmode = nmode
        cn = 2 if use_pressure == False else 3
        # Encoder
        self.l1 = nn.Conv2d(cn, 16, 3, 1, 1)
        self.l2 = nn.Conv2d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv2d(8, 8, 3, 1, 1)
        self.l4 = nn.Conv2d(8, 8, 3, 1, 1)
        self.l5 = nn.Conv2d(8, 4, 3, 1, 1)
        self.l6 = nn.Conv2d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear(6*3*4, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, 6*3*4)
        self.ld12 = nn.Conv2d(4, 4, 3, 1, 1)
        self.ld13 = nn.Conv2d(4, 8, 3, 1, 1)
        self.ld14 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv2d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv2d(16, cn, 3, 1, 1)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,6*3*4)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 4, 6, 3)
        logger.debug('l11: {0}'.format(l11.shape))
        h11 = F.interpolate(l11, size=h5.shape[2:])
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        logger.debug('l12: {0}'.format(l12.shape))
        h12 = F.interpolate(l12, size=h4.shape[2:])
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        logger.debug('l13: {0}'.format(l13.shape))
        h13 = F.interpolate(l13, size=h3.shape[2:])
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l14, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)


class Basis(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_):
        super(MDCNNAE, self).__init__()
        # Decoder 1
        self.ld11 = nn.Linear(1, 6*3*4)
        self.ld12 = nn.Conv2d(4, 4, 3, 1, 1)
        self.ld13 = nn.Conv2d(4, 8, 3, 1, 1)
        self.ld14 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv2d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv2d(16, 2, 3, 1, 1)
        # Decoder 2
        self.ld21 = nn.Linear(1, 6*3*4)
        self.ld22 = nn.Conv2d(4, 4, 3, 1, 1)
        self.ld23 = nn.Conv2d(4, 8, 3, 1, 1)
        self.ld24 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld25 = nn.Conv2d(8, 8, 3, 1, 1)
        self.ld26 = nn.Conv2d(8, 16, 3, 1, 1)
        self.ld27 = nn.Conv2d(16, 2, 3, 1, 1)
    def __call__(self, x):
        # Decoder 1
        l10 = x[:,0].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 4, 6, 3)
        logger.debug('l11: {0}'.format(l11.shape))
        h11 = F.interpolate(l11, size=h5.shape[2:])
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        logger.debug('l12: {0}'.format(l12.shape))
        h12 = F.interpolate(l12, size=h4.shape[2:])
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        logger.debug('l13: {0}'.format(l13.shape))
        h13 = F.interpolate(l13, size=h3.shape[2:])
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l14, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        # Decoder 2
        l20 = x[:,1].view(-1,1)
        logger.debug('l20: {0}'.format(l20.shape))
        l21 = torch.tanh(self.ld21(l20)).view(-1, 4, 6, 3)
        logger.debug('l21: {0}'.format(l21.shape))
        h21 = F.interpolate(l21, size=h5.shape[2:])
        logger.debug('h21: {0}'.format(h21.shape))
        l22 = torch.tanh(self.ld22(h21))
        logger.debug('l22: {0}'.format(l22.shape))
        h22 = F.interpolate(l22, size=h4.shape[2:])
        logger.debug('h22: {0}'.format(h22.shape))
        l23 = torch.tanh(self.ld23(h22))
        logger.debug('l23: {0}'.format(l23.shape))
        h23 = F.interpolate(l23, size=h3.shape[2:])
        logger.debug('h23: {0}'.format(h23.shape))
        l24 = torch.tanh(self.ld24(h23))
        logger.debug('l24: {0}'.format(l24.shape))
        h24 = F.interpolate(l24, size=h2.shape[2:])
        logger.debug('h24: {0}'.format(h24.shape))
        l25 = torch.tanh(self.ld25(h24))
        logger.debug('l25: {0}'.format(l25.shape))
        h25 = F.interpolate(l25, size=h1.shape[2:])
        logger.debug('h25: {0}'.format(h25.shape))
        l26 = torch.tanh(self.ld26(h25))
        logger.debug('l26: {0}'.format(l26.shape))
        h26 = F.interpolate(l26, size=x.shape[2:])
        logger.debug('h26: {0}'.format(h26.shape))
        l27 = self.ld27(h26)
        logger.debug('l27: {0}'.format(l27.shape))

        return l17, l27


class MDCNNAE3D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, shape=(384,192,24)):
        super(MDCNNAE3D, self).__init__()
        self.nmode = nmode
        self.shape = shape
        cn = 3 if use_pressure == False else 4
        # Encoder
        self.l1 = nn.Conv3d(cn, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*4, nmode)
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*4))
            lst_ld12.append(nn.Conv3d(4, 4, 3, 1, 1))
            lst_ld13.append(nn.Conv3d(4, 8, 3, 1, 1))
            lst_ld14.append(nn.Conv3d(8, 8, 3, 1, 1))
            lst_ld15.append(nn.Conv3d(8, 8, 3, 1, 1))
            lst_ld16.append(nn.Conv3d(8, 16, 3, 1, 1))
            lst_ld17.append(nn.Conv3d(16, cn, 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        for i in range(nmode):
            initialW(self.ld11[i].weight)
            initialW(self.ld12[i].weight)
            initialW(self.ld13[i].weight)
            initialW(self.ld14[i].weight)
            initialW(self.ld15[i].weight)
            initialW(self.ld16[i].weight)
            initialW(self.ld17[i].weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        for i in range(nmode):
            nn.init.zeros_(self.ld11[i].bias)
            nn.init.zeros_(self.ld12[i].bias)
            nn.init.zeros_(self.ld13[i].bias)
            nn.init.zeros_(self.ld14[i].bias)
            nn.init.zeros_(self.ld15[i].bias)
            nn.init.zeros_(self.ld16[i].bias)
            nn.init.zeros_(self.ld17[i].bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool3d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool3d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool3d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*4)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = h8[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = torch.tanh(self.ld11[i](l10)).view(-1, 4, self.shape[0]//2**6, self.shape[1]//2**6, self.shape[2]//2**3)
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=h5.shape[2:])
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = torch.tanh(self.ld12[i](h11))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=h4.shape[2:])
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = torch.tanh(self.ld13[i](h12))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=h3.shape[2:])
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = torch.tanh(self.ld14[i](h13))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=h2.shape[2:])
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = torch.tanh(self.ld15[i](h14))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=h1.shape[2:])
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = torch.tanh(self.ld16[i](h15))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=x.shape[2:])
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.ld17[i](h16)
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        return torch.stack(lst_xd).sum(dim=0)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return loss_func(tmp, y)

class MDCNNAE3DAS2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, shape=(384,192,24), use_vae=False):
        super(MDCNNAE3DAS2D, self).__init__()
        self.nmode = nmode
        self.shape = shape
        self.use_vae = use_vae
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        # Encoder
        self.l1 = nn.Conv2d(cn*shape[2], 384, 3, 1, 1)
        self.l2 = nn.Conv2d(384, 96, 3, 1, 1)
        self.l3 = nn.Conv2d(96, 48, 3, 1, 1)
        self.l4 = nn.Conv2d(48, 24, 3, 1, 1)
        self.l5 = nn.Conv2d(24, 12, 3, 1, 1)
        self.l6 = nn.Conv2d(12, (shape[2]//2**3)*cn, 3, 1, 1)
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn, nmode)
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn))
            lst_ld12.append(nn.Conv2d((shape[2]//2**3)*cn, 12, 3, 1, 1))
            lst_ld13.append(nn.Conv2d(12, 24, 3, 1, 1))
            lst_ld14.append(nn.Conv2d(24, 48, 3, 1, 1))
            lst_ld15.append(nn.Conv2d(48, 96, 3, 1, 1))
            lst_ld16.append(nn.Conv2d(96, 192, 3, 1, 1))
            lst_ld17.append(nn.Conv2d(192, cn*shape[2], 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        for i in range(nmode):
            initialW(self.ld11[i].weight)
            initialW(self.ld12[i].weight)
            initialW(self.ld13[i].weight)
            initialW(self.ld14[i].weight)
            initialW(self.ld15[i].weight)
            initialW(self.ld16[i].weight)
            initialW(self.ld17[i].weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        for i in range(nmode):
            nn.init.zeros_(self.ld11[i].bias)
            nn.init.zeros_(self.ld12[i].bias)
            nn.init.zeros_(self.ld13[i].bias)
            nn.init.zeros_(self.ld14[i].bias)
            nn.init.zeros_(self.ld15[i].bias)
            nn.init.zeros_(self.ld16[i].bias)
            nn.init.zeros_(self.ld17[i].bias)

    def __call__(self, x, training=True):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*self.cn)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            if training:
                # Training
                z = mu + torch.exp(log_var / 2) * eps
            else:
                # Inference
                z = mu
        else:
            z = h8

        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = z[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = torch.tanh(self.ld11[i](l10)).view(-1, (self.shape[2]//2**3) * self.cn, self.shape[0]//2**6, self.shape[1]//2**6)
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=h5.shape[2:])
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = torch.tanh(self.ld12[i](h11))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=h4.shape[2:])
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = torch.tanh(self.ld13[i](h12))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=h3.shape[2:])
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = torch.tanh(self.ld14[i](h13))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=h2.shape[2:])
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = torch.tanh(self.ld15[i](h14))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=h1.shape[2:])
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = torch.tanh(self.ld16[i](h15))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=x.shape[2:])
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.ld17[i](h16)
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        if self.use_vae:
            return torch.stack(lst_xd).sum(dim=0), mu, log_var
        else:
            return torch.stack(lst_xd).sum(dim=0)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return loss_func(tmp, y)

class MDCNNAE3DAS2DLN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, shape=(384,192,24), use_vae=False):
        super(MDCNNAE3DAS2DLN, self).__init__()
        self.nmode = nmode
        self.shape = shape
        self.use_vae = use_vae
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        # Encoder
        self.l1 = nn.Conv2d(cn*shape[2], 384, 3, 1, 1)
        self.l2 = nn.Conv2d(384, 96, 3, 1, 1)
        self.l3 = nn.Conv2d(96, 48, 3, 1, 1)
        self.l4 = nn.Conv2d(48, 24, 3, 1, 1)
        self.l5 = nn.Conv2d(24, 12, 3, 1, 1)
        self.l6 = nn.Conv2d(12, (shape[2]//2**3)*cn, 3, 1, 1)
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn, nmode)
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn))
            lst_ld12.append(nn.Conv2d((shape[2]//2**3)*cn, 12, 3, 1, 1))
            lst_ld13.append(nn.Conv2d(12, 24, 3, 1, 1))
            lst_ld14.append(nn.Conv2d(24, 48, 3, 1, 1))
            lst_ld15.append(nn.Conv2d(48, 96, 3, 1, 1))
            lst_ld16.append(nn.Conv2d(96, 192, 3, 1, 1))
            lst_ld17.append(nn.Conv2d(192, cn*shape[2], 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        self.ln1 = nn.LayerNorm((384, 384, 192))
        self.ln2 = nn.LayerNorm((96, 192, 96))
        self.ln3 = nn.LayerNorm((48, 96, 48))
        self.ln4 = nn.LayerNorm((24, 48, 24))
        self.ln5 = nn.LayerNorm((12, 24, 12))
        self.ln6 = nn.LayerNorm(((shape[2]//2**3)*cn, 12, 6))
        self.ln7 = nn.LayerNorm((nmode))
        lst_ln8 = []
        lst_ln9 = []
        lst_ln10 = []
        lst_ln11 = []
        lst_ln12 = []
        lst_ln13 = []
        lst_ln14 = []
        for i in range(nmode):
            lst_ln8.append(nn.LayerNorm(((shape[2]//2**3) * cn, shape[0]//2**6, shape[1]//2**6)))
            lst_ln9.append(nn.LayerNorm((12, 12, 6)))
            lst_ln10.append(nn.LayerNorm((24, 24, 12)))
            lst_ln11.append(nn.LayerNorm((48, 48, 24)))
            lst_ln12.append(nn.LayerNorm((96, 96, 48)))
            lst_ln13.append(nn.LayerNorm((192, 192, 96)))
            lst_ln14.append(nn.LayerNorm((cn*shape[2], 384, 192)))
        self.ln8 = nn.ModuleList(lst_ln8)
        self.ln9 = nn.ModuleList(lst_ln9)
        self.ln10 = nn.ModuleList(lst_ln10)
        self.ln11 = nn.ModuleList(lst_ln11)
        self.ln12 = nn.ModuleList(lst_ln12)
        self.ln13 = nn.ModuleList(lst_ln13)
        self.ln14 = nn.ModuleList(lst_ln14)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        for i in range(nmode):
            nn.init.zeros_(self.ld11[i].bias)
            nn.init.zeros_(self.ld12[i].bias)
            nn.init.zeros_(self.ld13[i].bias)
            nn.init.zeros_(self.ld14[i].bias)
            nn.init.zeros_(self.ld15[i].bias)
            nn.init.zeros_(self.ld16[i].bias)
            nn.init.zeros_(self.ld17[i].bias)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        for i in range(nmode):
            initialW(self.ld11[i].weight)
            initialW(self.ld12[i].weight)
            initialW(self.ld13[i].weight)
            initialW(self.ld14[i].weight)
            initialW(self.ld15[i].weight)
            initialW(self.ld16[i].weight)
            initialW(self.ld17[i].weight)


        initialW(self.ln1.weight)
        initialW(self.ln2.weight)
        initialW(self.ln3.weight)
        initialW(self.ln4.weight)
        initialW(self.ln5.weight)
        initialW(self.ln6.weight)
        nn.init.ones_(self.ln7.weight)
        nn.init.zeros_(self.ln1.bias)
        nn.init.zeros_(self.ln2.bias)
        nn.init.zeros_(self.ln3.bias)
        nn.init.zeros_(self.ln4.bias)
        nn.init.zeros_(self.ln5.bias)
        nn.init.zeros_(self.ln6.bias)
        nn.init.zeros_(self.ln7.bias)

        for i in range(nmode):
            initialW(self.ln8[i].weight)
            initialW(self.ln9[i].weight)
            initialW(self.ln10[i].weight)
            initialW(self.ln11[i].weight)
            initialW(self.ln12[i].weight)
            initialW(self.ln13[i].weight)
            initialW(self.ln14[i].weight)
            nn.init.zeros_(self.ln8[i].bias)
            nn.init.zeros_(self.ln9[i].bias)
            nn.init.zeros_(self.ln10[i].bias)
            nn.init.zeros_(self.ln11[i].bias)
            nn.init.zeros_(self.ln12[i].bias)
            nn.init.zeros_(self.ln13[i].bias)
            nn.init.zeros_(self.ln14[i].bias)

    def __call__(self, x, training=True):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.ln1(self.l1(x))), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.ln2(self.l2(h1))), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.ln3(self.l3(h2))), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.ln4(self.l4(h3))), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.ln5(self.l5(h4))), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.ln6(self.l6(h5))), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*self.cn)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.ln7(self.l7(h7)))
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            if training:
                # Training
                z = mu + torch.exp(log_var / 2) * eps
            else:
                # Inference
                z = mu
        else:
            z = h8

        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = z[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = torch.tanh(self.ln8[i](self.ld11[i](l10).view(-1, (self.shape[2]//2**3) * self.cn, self.shape[0]//2**6, self.shape[1]//2**6)))
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=h5.shape[2:])
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = torch.tanh(self.ln9[i](self.ld12[i](h11)))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=h4.shape[2:])
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = torch.tanh(self.ln10[i](self.ld13[i](h12)))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=h3.shape[2:])
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = torch.tanh(self.ln11[i](self.ld14[i](h13)))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=h2.shape[2:])
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = torch.tanh(self.ln12[i](self.ld15[i](h14)))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=h1.shape[2:])
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = torch.tanh(self.ln13[i](self.ld16[i](h15)))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=x.shape[2:])
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.ln14[i](self.ld17[i](h16))
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        if self.use_vae:
            return torch.stack(lst_xd).sum(dim=0), mu, log_var
        else:
            return torch.stack(lst_xd).sum(dim=0)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return loss_func(tmp, y)

class MDCNNAE3DAS2DBN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, use_vae=False):
        super(MDCNNAE3DAS2DBN, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        # Encoder
        self.l1 = nn.Conv2d(cn*24, 384, 3, 1, 1)
        self.l2 = nn.Conv2d(384, 96, 3, 1, 1)
        self.l3 = nn.Conv2d(96, 48, 3, 1, 1)
        self.l4 = nn.Conv2d(48, 24, 3, 1, 1)
        self.l5 = nn.Conv2d(24, 12, 3, 1, 1)
        self.l6 = nn.Conv2d(12, 12, 3, 1, 1)
        self.l7 = nn.Linear(6*3*12, nmode)
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, 6*3*12))
            lst_ld12.append(nn.Conv2d(12, 12, 3, 1, 1))
            lst_ld13.append(nn.Conv2d(12, 24, 3, 1, 1))
            lst_ld14.append(nn.Conv2d(24, 48, 3, 1, 1))
            lst_ld15.append(nn.Conv2d(48, 96, 3, 1, 1))
            lst_ld16.append(nn.Conv2d(96, 192, 3, 1, 1))
            lst_ld17.append(nn.Conv2d(192, cn*24, 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        self.bn1 = nn.BatchNorm2d(384)
        self.bn2 = nn.BatchNorm2d(96)
        self.bn3 = nn.BatchNorm2d(48)
        self.bn4 = nn.BatchNorm2d(24)
        self.bn5 = nn.BatchNorm2d(12)
        self.bn6 = nn.BatchNorm2d(12)
        self.bn7 = nn.BatchNorm2d(12)
        self.bn8 = nn.BatchNorm2d(12)
        self.bn9 = nn.BatchNorm2d(24)
        self.bn10 = nn.BatchNorm2d(48)
        self.bn11 = nn.BatchNorm2d(96)
        self.bn12 = nn.BatchNorm2d(192)
        self.bn13 = nn.BatchNorm2d(cn*24)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        for i in range(nmode):
            initialW(self.ld11[i].weight)
            initialW(self.ld12[i].weight)
            initialW(self.ld13[i].weight)
            initialW(self.ld14[i].weight)
            initialW(self.ld15[i].weight)
            initialW(self.ld16[i].weight)
            initialW(self.ld17[i].weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        for i in range(nmode):
            nn.init.zeros_(self.ld11[i].bias)
            nn.init.zeros_(self.ld12[i].bias)
            nn.init.zeros_(self.ld13[i].bias)
            nn.init.zeros_(self.ld14[i].bias)
            nn.init.zeros_(self.ld15[i].bias)
            nn.init.zeros_(self.ld16[i].bias)
            nn.init.zeros_(self.ld17[i].bias)

        nn.init.ones_(self.bn1.weight)
        nn.init.zeros_(self.bn1.bias)
        nn.init.ones_(self.bn2.weight)
        nn.init.zeros_(self.bn2.bias)
        nn.init.ones_(self.bn3.weight)
        nn.init.zeros_(self.bn3.bias)
        nn.init.ones_(self.bn4.weight)
        nn.init.zeros_(self.bn4.bias)
        nn.init.ones_(self.bn5.weight)
        nn.init.zeros_(self.bn5.bias)
        nn.init.ones_(self.bn6.weight)
        nn.init.zeros_(self.bn6.bias)
        nn.init.ones_(self.bn7.weight)
        nn.init.zeros_(self.bn7.bias)
        nn.init.ones_(self.bn8.weight)
        nn.init.zeros_(self.bn8.bias)
        nn.init.ones_(self.bn9.weight)
        nn.init.zeros_(self.bn9.bias)
        nn.init.ones_(self.bn10.weight)
        nn.init.zeros_(self.bn10.bias)
        nn.init.ones_(self.bn11.weight)
        nn.init.zeros_(self.bn11.bias)
        nn.init.ones_(self.bn12.weight)
        nn.init.zeros_(self.bn12.bias)
        nn.init.ones_(self.bn13.weight)
        nn.init.zeros_(self.bn13.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = self.bn1(F.max_pool2d(torch.tanh(self.l1(x)), 2, 2))
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = self.bn2(F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2))
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = self.bn3(F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2))
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = self.bn4(F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2))
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = self.bn5(F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2))
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = self.bn6(F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2))
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,6*3*12)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            z = mu + torch.exp(log_var / 2) * eps
        else:
            z = h8

        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = z[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = self.bn7(torch.tanh(self.ld11[i](l10)).view(-1, 12, 6, 3))
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=h5.shape[2:])
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = self.bn8(torch.tanh(self.ld12[i](h11)))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=h4.shape[2:])
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = self.bn9(torch.tanh(self.ld13[i](h12)))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=h3.shape[2:])
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = self.bn10(torch.tanh(self.ld14[i](h13)))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=h2.shape[2:])
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = self.bn11(torch.tanh(self.ld15[i](h14)))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=h1.shape[2:])
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = self.bn12(torch.tanh(self.ld16[i](h15)))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=x.shape[2:])
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.bn13(self.ld17[i](h16))
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        if self.use_vae:
            return torch.stack(lst_xd).sum(dim=0), mu, log_var
        else:
            return torch.stack(lst_xd).sum(dim=0)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return loss_func(tmp, y)

class MDCNNAE3DAS2DNtm(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(MDCNNAE3DAS2DNtm, self).__init__()
        self.nmode = nmode
        # Encoder
        self.l1 = nn.Conv2d(72, 384, 3, 1, 1)
        self.l2 = nn.Conv2d(384, 96, 3, 1, 1)
        self.l3 = nn.Conv2d(96, 48, 3, 1, 1)
        self.l4 = nn.Conv2d(48, 24, 3, 1, 1)
        self.l5 = nn.Conv2d(24, 12, 3, 1, 1)
        self.l6 = nn.Conv2d(12, 12, 3, 1, 1)
        self.l7 = nn.Linear(6*3*12, nmode)
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        lst_ld12_ = []
        lst_ld13_ = []
        lst_ld14_ = []
        lst_ld15_ = []
        lst_ld16_ = []
        lst_ld17_ = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, 6*3*12))
            lst_ld12.append(nn.Conv2d(12, 12, 3, 1, 1))
            lst_ld12_.append(nn.Conv2d(12, 12, 3, 1, 1))
            lst_ld13.append(nn.Conv2d(12, 24, 3, 1, 1))
            lst_ld13_.append(nn.Conv2d(24, 24, 3, 1, 1))
            lst_ld14.append(nn.Conv2d(24, 48, 3, 1, 1))
            lst_ld14_.append(nn.Conv2d(48, 48, 3, 1, 1))
            lst_ld15.append(nn.Conv2d(48, 96, 3, 1, 1))
            lst_ld15_.append(nn.Conv2d(96, 96, 3, 1, 1))
            lst_ld16.append(nn.Conv2d(96, 192, 3, 1, 1))
            lst_ld16_.append(nn.Conv2d(192, 192, 3, 1, 1))
            lst_ld17.append(nn.Conv2d(192, 192, 3, 1, 1))
            lst_ld17_.append(nn.Conv2d(192, 72, 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)
        self.ld12_ = nn.ModuleList(lst_ld12_)
        self.ld13_ = nn.ModuleList(lst_ld13_)
        self.ld14_ = nn.ModuleList(lst_ld14_)
        self.ld15_ = nn.ModuleList(lst_ld15_)
        self.ld16_ = nn.ModuleList(lst_ld16_)
        self.ld17_ = nn.ModuleList(lst_ld17_)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        for i in range(nmode):
            initialW(self.ld11[i].weight)
            initialW(self.ld12[i].weight)
            initialW(self.ld13[i].weight)
            initialW(self.ld14[i].weight)
            initialW(self.ld15[i].weight)
            initialW(self.ld16[i].weight)
            initialW(self.ld17[i].weight)
            initialW(self.ld12_[i].weight)
            initialW(self.ld13_[i].weight)
            initialW(self.ld14_[i].weight)
            initialW(self.ld15_[i].weight)
            initialW(self.ld16_[i].weight)
            initialW(self.ld17_[i].weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        for i in range(nmode):
            nn.init.zeros_(self.ld11[i].bias)
            nn.init.zeros_(self.ld12[i].bias)
            nn.init.zeros_(self.ld13[i].bias)
            nn.init.zeros_(self.ld14[i].bias)
            nn.init.zeros_(self.ld15[i].bias)
            nn.init.zeros_(self.ld16[i].bias)
            nn.init.zeros_(self.ld17[i].bias)
            nn.init.zeros_(self.ld12_[i].bias)
            nn.init.zeros_(self.ld13_[i].bias)
            nn.init.zeros_(self.ld14_[i].bias)
            nn.init.zeros_(self.ld15_[i].bias)
            nn.init.zeros_(self.ld16_[i].bias)
            nn.init.zeros_(self.ld17_[i].bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,6*3*12)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = h8[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = torch.tanh(self.ld11[i](l10)).view(-1, 12, 6, 3)
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=h5.shape[2:])
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = torch.relu(self.ld12_[i](torch.tanh(self.ld12[i](h11))))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=h4.shape[2:])
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = torch.relu(self.ld13_[i](torch.tanh(self.ld13[i](h12))))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=h3.shape[2:])
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = torch.relu(self.ld14_[i](torch.tanh(self.ld14[i](h13))))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=h2.shape[2:])
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = torch.relu(self.ld15_[i](torch.tanh(self.ld15[i](h14))))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=h1.shape[2:])
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = torch.relu(self.ld16_[i](torch.tanh(self.ld16[i](h15))))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=x.shape[2:])
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.ld17_[i](self.ld17[i](h16))
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        return torch.stack(lst_xd).sum(dim=0)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return loss_func(tmp, y)

class Encoder3D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, shape=(384,192,24)):
        super(Encoder3D, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        # Encoder
        self.l1 = nn.Conv3d(cn, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn, nmode)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool3d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool3d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool3d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*self.cn)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        return h8

class Decoder3D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, use_pressure=False, shape=(384,192,24)):
        super(Decoder3D, self).__init__()
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        # Decoder
        self.ld11 = nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn)
        self.ld12 = nn.Conv3d(4, 4, 3, 1, 1)
        self.ld13 = nn.Conv3d(4, 8, 3, 1, 1)
        self.ld14 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv3d(16, cn, 3, 1, 1)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        h8 = x
        # Decoder
        l10 = h8[:].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, self.cn, self.shape[0]//2**6, self.shape[1]//2**6, self.shape[2]//2**3)
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        h11 = F.interpolate(l11, size=(self.shape[0]//2**5, self.shape[1]//2**5, self.shape[2]//2**3))
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        h12 = F.interpolate(l12, size=(self.shape[0]//2**4, self.shape[1]//2**4, self.shape[2]//2**3))
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        h13 = F.interpolate(l13, size=(self.shape[0]//2**3, self.shape[1]//2**3, self.shape[2]//2**3))
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        logger.debug('l14: {0}'.format(l14.shape))
        #h14 = F.interpolate(l14, size=h2.shape[2:])
        h14 = F.interpolate(l14, size=(self.shape[0]//2**2, self.shape[1]//2**2, self.shape[2]//2**2))
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        #h15 = F.interpolate(l15, size=h1.shape[2:])
        h15 = F.interpolate(l15, size=(self.shape[0]//2, self.shape[1]//2, self.shape[2]//2))
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        #h16 = F.interpolate(l16, size=x.shape[2:])
        h16 = F.interpolate(l16, size=(self.shape[0], self.shape[1], self.shape[2]))
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

class Encoder3DAS2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, filter_size=(3,3), shape=(384,192,24), use_vae=False):
        super(Encoder3DAS2D, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        self.use_vae = use_vae
        # Encoder
        self.l1 = nn.Conv2d(cn*shape[2], 384, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l2 = nn.Conv2d(384, 96, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l3 = nn.Conv2d(96, 48, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l4 = nn.Conv2d(48, 24, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l5 = nn.Conv2d(24, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l6 = nn.Conv2d((shape[2]//2**3)*cn, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn, nmode)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        if self.use_vae:
            initialW(self.fc_mu.weight)
            initialW(self.fc_var.weight)
            nn.init.zeros_(self.fc_mu.bias)
            nn.init.zeros_(self.fc_var.bias)

    def __call__(self, x, training=True):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        del x
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        del h1
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        del h2
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        del h3
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        del h4
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        del h5
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*self.cn)
        del h6
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        del h7
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            if training:
                # Training
                z = mu + torch.exp(log_var / 2) * eps
            else:
                # Inference
                z = mu
            return z, mu, log_var
        else:
            return h8


    #def activate(self, x):
    #    fapp.fapp_sta(b"activate", 1, 0)
    #    result = torch.tanh(x)
    #    fapp.fapp_end(b"activate", 1, 0)
    #    return result


class Decoder3DAS2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, use_pressure=False, filter_size=(3,3), shape=(384,192,24)):
        super(Decoder3DAS2D, self).__init__()
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        # Decoder
        self.ld11 = nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn)
        self.ld12 = nn.Conv2d((shape[2]//2**3)*cn, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld13 = nn.Conv2d((shape[2]//2**3)*cn, 24, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld14 = nn.Conv2d(24, 48, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld15 = nn.Conv2d(48, 96, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld16 = nn.Conv2d(96, 192, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld17 = nn.Conv2d(192, cn*shape[2], filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        h8 = x
        del x
        # Decoder
        l10 = h8[:].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, (self.shape[2]//2**3) * self.cn, self.shape[0]//2**6, self.shape[1]//2**6)
        del l10
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        h11 = F.interpolate(l11, size=(self.shape[0]//2**5, self.shape[1]//2**5))
        del l11
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        del h11
        logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        h12 = F.interpolate(l12, size=(self.shape[0]//2**4, self.shape[1]//2**4))
        del l12
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        del h12
        logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        h13 = F.interpolate(l13, size=(self.shape[0]//2**3, self.shape[1]//2**3))
        del l13
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        del h13
        logger.debug('l14: {0}'.format(l14.shape))
        #h14 = F.interpolate(l14, size=h2.shape[2:])
        h14 = F.interpolate(l14, size=(self.shape[0]//2**2, self.shape[1]//2**2))
        del l14
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        del h14
        logger.debug('l15: {0}'.format(l15.shape))
        #h15 = F.interpolate(l15, size=h1.shape[2:])
        h15 = F.interpolate(l15, size=(self.shape[0]//2, self.shape[1]//2))
        del l15
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        del h15
        logger.debug('l16: {0}'.format(l16.shape))
        #h16 = F.interpolate(l16, size=x.shape[2:])
        h16 = F.interpolate(l16, size=(self.shape[0], self.shape[1]))
        del l16
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        del h16
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    #def activate(self, x):
    #    fapp.fapp_sta(b"activate", 1, 0)
    #    result = torch.tanh(x)
    #    fapp.fapp_end(b"activate", 1, 0)
    #    return result

class Encoder3DAS2DLN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, filter_size=(3,3), shape=(384,192,24), use_vae=False):
        super(Encoder3DAS2DLN, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        self.use_vae = use_vae
        # Encoder
        self.l1 = nn.Conv2d(cn*shape[2], 384, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l2 = nn.Conv2d(384, 96, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l3 = nn.Conv2d(96, 48, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l4 = nn.Conv2d(48, 24, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l5 = nn.Conv2d(24, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l6 = nn.Conv2d((shape[2]//2**3)*cn, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn, nmode)

        if self.use_vae:
            self.fc_mu = nn.Linear(nmode, nmode)
            self.fc_var = nn.Linear(nmode, nmode)

        self.ln1 = nn.LayerNorm((384, 384, 192))
        self.ln2 = nn.LayerNorm((96, 192, 96))
        self.ln3 = nn.LayerNorm((48, 96, 48))
        self.ln4 = nn.LayerNorm((24, 48, 24))
        self.ln5 = nn.LayerNorm((12, 24, 12))
        self.ln6 = nn.LayerNorm(((shape[2]//2**3)*cn, 12, 6))
        self.ln7 = nn.LayerNorm((nmode))

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        initialW(self.ln1.weight)
        initialW(self.ln2.weight)
        initialW(self.ln3.weight)
        initialW(self.ln4.weight)
        initialW(self.ln5.weight)
        initialW(self.ln6.weight)
        nn.init.ones_(self.ln7.weight)
        nn.init.zeros_(self.ln1.bias)
        nn.init.zeros_(self.ln2.bias)
        nn.init.zeros_(self.ln3.bias)
        nn.init.zeros_(self.ln4.bias)
        nn.init.zeros_(self.ln5.bias)
        nn.init.zeros_(self.ln6.bias)
        nn.init.zeros_(self.ln7.bias)

        if self.use_vae:
            initialW(self.fc_mu.weight)
            initialW(self.fc_var.weight)
            nn.init.zeros_(self.fc_mu.bias)
            nn.init.zeros_(self.fc_var.bias)

    def __call__(self, x, training=True):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(self.ln1(torch.tanh(self.l1(x))), 2, 2)
        del x
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(self.ln2(torch.tanh(self.l2(h1))), 2, 2)
        del h1
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(self.ln3(torch.tanh(self.l3(h2))), 2, 2)
        del h2
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(self.ln4(torch.tanh(self.l4(h3))), 2, 2)
        del h3
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(self.ln5(torch.tanh(self.l5(h4))), 2, 2)
        del h4
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(self.ln6(torch.tanh(self.l6(h5))), 2, 2)
        del h5
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*self.cn)
        del h6
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.ln7(self.l7(h7)))
        del h7
        logger.debug('h8: {0}'.format(h8.shape))

        if self.use_vae:
            mu = self.fc_mu(h8)
            log_var = self.fc_var(h8)
            eps = torch.randn_like(torch.exp(log_var))
            if training:
                # Training
                z = mu + torch.exp(log_var / 2) * eps
            else:
                # Inference
                z = mu
            return z, mu, log_var
        else:
            return h8


class Decoder3DAS2DLN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, use_pressure=False, filter_size=(3,3), shape=(384,192,24)):
        super(Decoder3DAS2DLN, self).__init__()
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        # Decoder
        self.ld11 = nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn)
        self.ld12 = nn.Conv2d((shape[2]//2**3)*cn, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld13 = nn.Conv2d((shape[2]//2**3)*cn, 24, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld14 = nn.Conv2d(24, 48, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld15 = nn.Conv2d(48, 96, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld16 = nn.Conv2d(96, 192, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld17 = nn.Conv2d(192, cn*shape[2], filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))

        self.ln1 = nn.LayerNorm(((shape[2]//2**3) * cn, shape[0]//2**6, shape[1]//2**6))
        self.ln2 = nn.LayerNorm((12, 12, 6))
        self.ln3 = nn.LayerNorm((24, 24, 12))
        self.ln4 = nn.LayerNorm((48, 48, 24))
        self.ln5 = nn.LayerNorm((96, 96, 48))
        self.ln6 = nn.LayerNorm((192, 192, 96))
        self.ln7 = nn.LayerNorm((cn*shape[2], 384, 192))

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

        initialW(self.ln1.weight)
        initialW(self.ln2.weight)
        initialW(self.ln3.weight)
        initialW(self.ln4.weight)
        initialW(self.ln5.weight)
        initialW(self.ln6.weight)
        initialW(self.ln7.weight)
        nn.init.zeros_(self.ln1.bias)
        nn.init.zeros_(self.ln2.bias)
        nn.init.zeros_(self.ln3.bias)
        nn.init.zeros_(self.ln4.bias)
        nn.init.zeros_(self.ln5.bias)
        nn.init.zeros_(self.ln6.bias)
        nn.init.zeros_(self.ln7.bias)

    def __call__(self, x):
        h8 = x
        del x
        # Decoder
        l10 = h8[:].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ln1(self.ld11(l10).view(-1, (self.shape[2]//2**3) * self.cn, self.shape[0]//2**6, self.shape[1]//2**6)))
        del l10
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        h11 = F.interpolate(l11, size=(self.shape[0]//2**5, self.shape[1]//2**5))
        del l11
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ln2(self.ld12(h11)))
        del h11
        logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        h12 = F.interpolate(l12, size=(self.shape[0]//2**4, self.shape[1]//2**4))
        del l12
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ln3(self.ld13(h12)))
        del h12
        logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        h13 = F.interpolate(l13, size=(self.shape[0]//2**3, self.shape[1]//2**3))
        del l13
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ln4(self.ld14(h13)))
        del h13
        logger.debug('l14: {0}'.format(l14.shape))
        #h14 = F.interpolate(l14, size=h2.shape[2:])
        h14 = F.interpolate(l14, size=(self.shape[0]//2**2, self.shape[1]//2**2))
        del l14
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ln5(self.ld15(h14)))
        del h14
        logger.debug('l15: {0}'.format(l15.shape))
        #h15 = F.interpolate(l15, size=h1.shape[2:])
        h15 = F.interpolate(l15, size=(self.shape[0]//2, self.shape[1]//2))
        del l15
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ln6(self.ld16(h15)))
        del h15
        logger.debug('l16: {0}'.format(l16.shape))
        #h16 = F.interpolate(l16, size=x.shape[2:])
        h16 = F.interpolate(l16, size=(self.shape[0], self.shape[1]))
        del l16
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ln7(self.ld17(h16))
        del h16
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

class Encoder3DAS2DBN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, filter_size=(3,3), shape=(384,192,24)):
        super(Encoder3DAS2DBN, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        # Encoder
        self.l1 = nn.Conv2d(cn*shape[2], 384, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l2 = nn.Conv2d(384, 96, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l3 = nn.Conv2d(96, 48, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l4 = nn.Conv2d(48, 24, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l5 = nn.Conv2d(24, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l6 = nn.Conv2d((shape[2]//2**3)*cn, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn, nmode)

        self.bn1 = nn.BatchNorm2d(384)
        self.bn2 = nn.BatchNorm2d(96)
        self.bn3 = nn.BatchNorm2d(48)
        self.bn4 = nn.BatchNorm2d(24)
        self.bn5 = nn.BatchNorm2d((shape[2]//2**3)*cn)
        self.bn6 = nn.BatchNorm2d((shape[2]//2**3)*cn)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        #nn.init.constant_(self.bn1.weight, 1)
        #nn.init.constant_(self.bn1.bias, 0)
        #nn.init.constant_(self.bn2.weight, 1)
        #nn.init.constant_(self.bn2.bias, 0)
        #nn.init.constant_(self.bn3.weight, 1)
        #nn.init.constant_(self.bn3.bias, 0)
        #nn.init.constant_(self.bn4.weight, 1)
        #nn.init.constant_(self.bn4.bias, 0)
        #nn.init.constant_(self.bn5.weight, 1)
        #nn.init.constant_(self.bn5.bias, 0)
        #nn.init.constant_(self.bn6.weight, 1)
        #nn.init.constant_(self.bn6.bias, 0)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = self.bn1(F.max_pool2d(torch.tanh(self.l1(x)), 2, 2))
        del x
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = self.bn2(F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2))
        del h1
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = self.bn3(F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2))
        del h2
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = self.bn4(F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2))
        del h3
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = self.bn5(F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2))
        del h4
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = self.bn6(F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2))
        del h5
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*self.cn)
        del h6
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        del h7
        logger.debug('h8: {0}'.format(h8.shape))

        return h8

class Decoder3DAS2DBN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, use_pressure=False, filter_size=(3,3), shape=(384,192,24)):
        super(Decoder3DAS2DBN, self).__init__()
        if use_pressure:
            cn = 4
        else:
            cn = 3
        self.cn = cn
        self.shape = shape
        # Decoder
        self.ld11 = nn.Linear(1, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*cn)
        self.ld12 = nn.Conv2d((shape[2]//2**3)*cn, (shape[2]//2**3)*cn, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld13 = nn.Conv2d((shape[2]//2**3)*cn, 24, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld14 = nn.Conv2d(24, 48, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld15 = nn.Conv2d(48, 96, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld16 = nn.Conv2d(96, 192, filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))
        self.ld17 = nn.Conv2d(192, cn*shape[2], filter_size, 1, (filter_size[0]//2, filter_size[1] // 2))

        self.bn1 = nn.BatchNorm2d((shape[2]//2**3)*cn)
        self.bn2 = nn.BatchNorm2d((shape[2]//2**3)*cn)
        self.bn3 = nn.BatchNorm2d(24)
        self.bn4 = nn.BatchNorm2d(48)
        self.bn5 = nn.BatchNorm2d(96)
        self.bn6 = nn.BatchNorm2d(192)
        self.bn7 = nn.BatchNorm2d(cn*shape[2])

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

        #nn.init.constant_(self.bn1.weight, 1)
        #nn.init.constant_(self.bn1.bias, 0)
        #nn.init.constant_(self.bn2.weight, 1)
        #nn.init.constant_(self.bn2.bias, 0)
        #nn.init.constant_(self.bn3.weight, 1)
        #nn.init.constant_(self.bn3.bias, 0)
        #nn.init.constant_(self.bn4.weight, 1)
        #nn.init.constant_(self.bn4.bias, 0)
        #nn.init.constant_(self.bn5.weight, 1)
        #nn.init.constant_(self.bn5.bias, 0)
        #nn.init.constant_(self.bn6.weight, 1)
        #nn.init.constant_(self.bn6.bias, 0)
        #nn.init.constant_(self.bn7.weight, 1)
        #nn.init.constant_(self.bn7.bias, 0)

    def __call__(self, x):
        h8 = x
        del x
        # Decoder
        l10 = h8[:].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = self.bn1(torch.tanh(self.ld11(l10)).view(-1, (self.shape[2]//2**3) * self.cn, self.shape[0]//2**6, self.shape[1]//2**6))
        del l10
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        h11 = F.interpolate(l11, size=(self.shape[0]//2**5, self.shape[1]//2**5))
        del l11
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = self.bn2(torch.tanh(self.ld12(h11)))
        del h11
        logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        h12 = F.interpolate(l12, size=(self.shape[0]//2**4, self.shape[1]//2**4))
        del l12
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = self.bn3(torch.tanh(self.ld13(h12)))
        del h12
        logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        h13 = F.interpolate(l13, size=(self.shape[0]//2**3, self.shape[1]//2**3))
        del l13
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = self.bn4(torch.tanh(self.ld14(h13)))
        del h13
        logger.debug('l14: {0}'.format(l14.shape))
        #h14 = F.interpolate(l14, size=h2.shape[2:])
        h14 = F.interpolate(l14, size=(self.shape[0]//2**2, self.shape[1]//2**2))
        del l14
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = self.bn5(torch.tanh(self.ld15(h14)))
        del h14
        logger.debug('l15: {0}'.format(l15.shape))
        #h15 = F.interpolate(l15, size=h1.shape[2:])
        h15 = F.interpolate(l15, size=(self.shape[0]//2, self.shape[1]//2))
        del l15
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = self.bn6(torch.tanh(self.ld16(h15)))
        del h15
        logger.debug('l16: {0}'.format(l16.shape))
        #h16 = F.interpolate(l16, size=x.shape[2:])
        h16 = F.interpolate(l16, size=(self.shape[0], self.shape[1]))
        del l16
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.bn7(self.ld17(h16))
        del h16
        logger.debug('l17: {0}'.format(l17.shape))

        return l17


class Decoder3DAS2DNtm(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_):
        super(Decoder3DAS2DNtm, self).__init__()
        # Decoder
        self.ld11 = nn.Linear(1, 6*3*12)
        self.ld12 = nn.Conv2d(12, 12, 3, 1, 1)
        self.ld12_ = nn.Conv2d(12, 12, 3, 1, 1)
        self.ld13 = nn.Conv2d(12, 24, 3, 1, 1)
        self.ld13_ = nn.Conv2d(24, 24, 3, 1, 1)
        self.ld14 = nn.Conv2d(24, 48, 3, 1, 1)
        self.ld14_ = nn.Conv2d(48, 48, 3, 1, 1)
        self.ld15 = nn.Conv2d(48, 96, 3, 1, 1)
        self.ld15_ = nn.Conv2d(96, 96, 3, 1, 1)
        self.ld16 = nn.Conv2d(96, 192, 3, 1, 1)
        self.ld16_ = nn.Conv2d(192, 192, 3, 1, 1)
        self.ld17 = nn.Conv2d(192, 192, 3, 1, 1)
        self.ld17_ = nn.Conv2d(192, 72, 3, 1, 1)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)
        initialW(self.ld12_.weight)
        initialW(self.ld13_.weight)
        initialW(self.ld14_.weight)
        initialW(self.ld15_.weight)
        initialW(self.ld16_.weight)
        initialW(self.ld17_.weight)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)
        nn.init.zeros_(self.ld12_.bias)
        nn.init.zeros_(self.ld13_.bias)
        nn.init.zeros_(self.ld14_.bias)
        nn.init.zeros_(self.ld15_.bias)
        nn.init.zeros_(self.ld16_.bias)
        nn.init.zeros_(self.ld17_.bias)


    def __call__(self, x):
        h8 = x
        del x
        # Decoder
        l10 = h8[:].view(-1,1)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 12, 6, 3)
        del l10
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        h11 = F.interpolate(l11, size=(12, 6))
        del l11
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.relu(self.ld12_(torch.tanh(self.ld12(h11))))
        del h11
        logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        h12 = F.interpolate(l12, size=(24, 12))
        del l12
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.relu(self.ld13_(torch.tanh(self.ld13(h12))))
        del h12
        logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        h13 = F.interpolate(l13, size=(48, 24))
        del l13
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.relu(self.ld14_(torch.tanh(self.ld14(h13))))
        del h13
        logger.debug('l14: {0}'.format(l14.shape))
        #h14 = F.interpolate(l14, size=h2.shape[2:])
        h14 = F.interpolate(l14, size=(96, 48))
        del l14
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.relu(self.ld15_(torch.tanh(self.ld15(h14))))
        del h14
        logger.debug('l15: {0}'.format(l15.shape))
        #h15 = F.interpolate(l15, size=h1.shape[2:])
        h15 = F.interpolate(l15, size=(192, 96))
        del l15
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.relu(self.ld16_(torch.tanh(self.ld16(h15))))
        del h15
        logger.debug('l16: {0}'.format(l16.shape))
        #h16 = F.interpolate(l16, size=x.shape[2:])
        h16 = F.interpolate(l16, size=(384, 192))
        del l16
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17_(self.ld17(h16))
        del h16
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

class Basis3D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(Basis3D, self).__init__()
        self.nmode = nmode
        # Decoder
        lst_ld11 = []
        lst_ld12 = []
        lst_ld13 = []
        lst_ld14 = []
        lst_ld15 = []
        lst_ld16 = []
        lst_ld17 = []
        for i in range(nmode):
            lst_ld11.append(nn.Linear(1, 6*3*3*4))
            lst_ld12.append(nn.Conv3d(4, 4, 3, 1, 1))
            lst_ld13.append(nn.Conv3d(4, 8, 3, 1, 1))
            lst_ld14.append(nn.Conv3d(8, 8, 3, 1, 1))
            lst_ld15.append(nn.Conv3d(8, 8, 3, 1, 1))
            lst_ld16.append(nn.Conv3d(8, 16, 3, 1, 1))
            lst_ld17.append(nn.Conv3d(16, 3, 3, 1, 1))
        self.ld11 = nn.ModuleList(lst_ld11)
        self.ld12 = nn.ModuleList(lst_ld12)
        self.ld13 = nn.ModuleList(lst_ld13)
        self.ld14 = nn.ModuleList(lst_ld14)
        self.ld15 = nn.ModuleList(lst_ld15)
        self.ld16 = nn.ModuleList(lst_ld16)
        self.ld17 = nn.ModuleList(lst_ld17)
    def __call__(self, x):
        # Decoder
        lst_xd = []
        for i in range(self.nmode):
            l10 = x[:,i].view(-1,1)
            logger.debug('l10: {0}'.format(l10.shape))
            l11 = torch.tanh(self.ld11[i](l10)).view(-1, 4, 6, 3, 3)
            logger.debug('l11: {0}'.format(l11.shape))
            h11 = F.interpolate(l11, size=(12,6,3))
            logger.debug('h11: {0}'.format(h11.shape))
            l12 = torch.tanh(self.ld12[i](h11))
            logger.debug('l12: {0}'.format(l12.shape))
            h12 = F.interpolate(l12, size=(24,12,3))
            logger.debug('h12: {0}'.format(h12.shape))
            l13 = torch.tanh(self.ld13[i](h12))
            logger.debug('l13: {0}'.format(l13.shape))
            h13 = F.interpolate(l13, size=(48,24,3))
            logger.debug('h13: {0}'.format(h13.shape))
            l14 = torch.tanh(self.ld14[i](h13))
            logger.debug('l14: {0}'.format(l14.shape))
            h14 = F.interpolate(l14, size=(96,48,6))
            logger.debug('h14: {0}'.format(h14.shape))
            l15 = torch.tanh(self.ld15[i](h14))
            logger.debug('l15: {0}'.format(l15.shape))
            h15 = F.interpolate(l15, size=(192,96,12))
            logger.debug('h15: {0}'.format(h15.shape))
            l16 = torch.tanh(self.ld16[i](h15))
            logger.debug('l16: {0}'.format(l16.shape))
            h16 = F.interpolate(l16, size=(384,192,24))
            logger.debug('h16: {0}'.format(h16.shape))
            l17 = self.ld17[i](h16)
            logger.debug('l17: {0}'.format(l17.shape))
            lst_xd.append(l17)

        return lst_xd

class CCNNAE3D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False, shape=(384,192,24)):
        super(CCNNAE3D, self).__init__()
        self.nmode = nmode
        self.shape = shape
        if use_pressure:
            cn = 4
        else:
            cn = 3
        # Encoder
        self.l1 = nn.Conv3d(cn, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear((shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*4, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, (shape[0]//2**6)*(shape[1]//2**6)*(shape[2]//2**3)*4)
        self.ld12 = nn.Conv3d(4, 4, 3, 1, 1)
        self.ld13 = nn.Conv3d(4, 8, 3, 1, 1)
        self.ld14 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv3d(16, cn, 3, 1, 1)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool3d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool3d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool3d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.view(-1,(self.shape[0]//2**6)*(self.shape[1]//2**6)*(self.shape[2]//2**3)*4)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 4, self.shape[0]//2**6, self.shape[1]//2**6, self.shape[2]//2**3)
        logger.debug('l11: {0}'.format(l11.shape))
        h11 = F.interpolate(l11, size=h5.shape[2:])
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        logger.debug('l12: {0}'.format(l12.shape))
        h12 = F.interpolate(l12, size=h4.shape[2:])
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        logger.debug('l13: {0}'.format(l13.shape))
        h13 = F.interpolate(l13, size=h3.shape[2:])
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l14, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class CCNNAE3DMod1(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(CCNNAE3DMod1, self).__init__()
        self.nmode = nmode
        # Encoder
        self.l1 = nn.Conv3d(3, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        #self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear(48*24*3*8, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, 48*24*3*8)
        #_self.ld12 = nn.Conv3d(4, 4, 3, 1, 1)
        #_self.ld13 = nn.Conv3d(4, 8, 3, 1, 1)
        #_self.ld14 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv3d(16, 3, 3, 1, 1)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        #initialW(self.l4.weight)
        #initialW(self.l5.weight)
        #initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        #initialW(self.ld12.weight)
        #initialW(self.ld13.weight)
        #initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        #nn.init.zeros_(self.l4.bias)
        #nn.init.zeros_(self.l5.bias)
        #nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        #nn.init.zeros_(self.ld12.bias)
        #nn.init.zeros_(self.ld13.bias)
        #nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool3d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool3d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool3d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        #h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h4: {0}'.format(h4.shape))
        #h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h5: {0}'.format(h5.shape))
        #h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h6: {0}'.format(h6.shape))
        h7 = h3.view(-1,48*24*3*8)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 8, 48, 24, 3)
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        #logger.debug('h11: {0}'.format(h11.shape))
        #l12 = torch.tanh(self.ld12(h11))
        #logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        #logger.debug('h12: {0}'.format(h12.shape))
        #l13 = torch.tanh(self.ld13(h12))
        #logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        #logger.debug('h13: {0}'.format(h13.shape))
        #l14 = torch.tanh(self.ld14(h13))
        #logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l11, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class CCNNAE3DMod2(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(CCNNAE3DMod2, self).__init__()
        self.nmode = nmode
        # Encoder
        self.l1 = nn.Conv3d(3, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        #self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        #self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear(96*48*6*8, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, 96*48*6*8)
        #_self.ld12 = nn.Conv3d(4, 4, 3, 1, 1)
        #_self.ld13 = nn.Conv3d(4, 8, 3, 1, 1)
        #_self.ld14 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.ld15 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv3d(16, 3, 3, 1, 1)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        #initialW(self.l3.weight)
        #initialW(self.l4.weight)
        #initialW(self.l5.weight)
        #initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        #initialW(self.ld12.weight)
        #initialW(self.ld13.weight)
        #initialW(self.ld14.weight)
        #initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        #nn.init.zeros_(self.l3.bias)
        #nn.init.zeros_(self.l4.bias)
        #nn.init.zeros_(self.l5.bias)
        #nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        #nn.init.zeros_(self.ld12.bias)
        #nn.init.zeros_(self.ld13.bias)
        #nn.init.zeros_(self.ld14.bias)
        #nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool3d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool3d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        #h3 = F.max_pool3d(torch.tanh(self.l3(h2)), 2, 2)
        #logger.debug('h3: {0}'.format(h3.shape))
        #h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h4: {0}'.format(h4.shape))
        #h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h5: {0}'.format(h5.shape))
        #h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h6: {0}'.format(h6.shape))
        h7 = h2.view(-1,96*48*6*8)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 8, 96, 48, 6)
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        #logger.debug('h11: {0}'.format(h11.shape))
        #l12 = torch.tanh(self.ld12(h11))
        #logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        #logger.debug('h12: {0}'.format(h12.shape))
        #l13 = torch.tanh(self.ld13(h12))
        #logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        #logger.debug('h13: {0}'.format(h13.shape))
        #l14 = torch.tanh(self.ld14(h13))
        #logger.debug('l14: {0}'.format(l14.shape))
        #h14 = F.interpolate(l11, size=h2.shape[2:])
        #logger.debug('h14: {0}'.format(h14.shape))
        #l15 = torch.tanh(self.ld15(h14))
        #logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l11, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class CCNNAE3DMod3(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(CCNNAE3DMod3, self).__init__()
        self.nmode = nmode
        # Encoder
        self.l1 = nn.Conv3d(3, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        #self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear(48*24*3*8, nmode)
        self.bn1 = nn.BatchNorm3d(16, momentum=None)
        self.bn2 = nn.BatchNorm3d(8, momentum=None) 
        self.bn3 = nn.BatchNorm3d(8, momentum=None)
        self.bn7 = nn.BatchNorm1d(nmode, momentum=None)
        # Decoder
        self.ld11 = nn.Linear(nmode, 48*24*3*8)
        #_self.ld12 = nn.Conv3d(4, 4, 3, 1, 1)
        #_self.ld13 = nn.Conv3d(4, 8, 3, 1, 1)
        #_self.ld14 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv3d(16, 3, 3, 1, 1)
        self.bn11 = nn.BatchNorm1d(1, momentum=None)
        self.bn15 = nn.BatchNorm3d(8, momentum=None)
        self.bn16 = nn.BatchNorm3d(16, momentum=None)
        self.bn17 = nn.BatchNorm3d(3, momentum=None)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        #initialW(self.l4.weight)
        #initialW(self.l5.weight)
        #initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        #initialW(self.ld12.weight)
        #initialW(self.ld13.weight)
        #initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        #nn.init.zeros_(self.l4.bias)
        #nn.init.zeros_(self.l5.bias)
        #nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        #nn.init.zeros_(self.ld12.bias)
        #nn.init.zeros_(self.ld13.bias)
        #nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool3d(torch.tanh(self.bn1(self.l1(x))), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool3d(torch.tanh(self.bn2(self.l2(h1))), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool3d(torch.tanh(self.bn3(self.l3(h2))), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        #h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h4: {0}'.format(h4.shape))
        #h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h5: {0}'.format(h5.shape))
        #h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h6: {0}'.format(h6.shape))
        h7 = h3.view(-1,1,48*24*3*8)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.bn11(self.ld11(l10))).view(-1, 8, 48, 24, 3)
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        #logger.debug('h11: {0}'.format(h11.shape))
        #l12 = torch.tanh(self.ld12(h11))
        #logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        #logger.debug('h12: {0}'.format(h12.shape))
        #l13 = torch.tanh(self.ld13(h12))
        #logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        #logger.debug('h13: {0}'.format(h13.shape))
        #l14 = torch.tanh(self.ld14(h13))
        #logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l11, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.bn15(self.ld15(h14)))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.bn16(self.ld16(h15)))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.bn17(self.ld17(h16))
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class CCNNAE3DMod4(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(CCNNAE3DMod4, self).__init__()
        self.nmode = nmode
        # Encoder
        self.l1 = nn.Conv3d(3, 16, 3, 1, 1)
        self.l2 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l4 = nn.Conv3d(8, 8, 3, 1, 1)
        #self.l5 = nn.Conv3d(8, 4, 3, 1, 1)
        #self.l6 = nn.Conv3d(4, 4, 3, 1, 1)
        self.l7 = nn.Linear(48*24*3*8, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, 48*24*3*8)
        #_self.ld12 = nn.Conv3d(4, 4, 3, 1, 1)
        #_self.ld13 = nn.Conv3d(4, 8, 3, 1, 1)
        #_self.ld14 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17 = nn.Conv3d(16, 3, 3, 1, 1)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        #initialW(self.l4.weight)
        #initialW(self.l5.weight)
        #initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        #initialW(self.ld12.weight)
        #initialW(self.ld13.weight)
        #initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        #nn.init.zeros_(self.l4.bias)
        #nn.init.zeros_(self.l5.bias)
        #nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        #nn.init.zeros_(self.ld12.bias)
        #nn.init.zeros_(self.ld13.bias)
        #nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1_ = torch.tanh(self.l1(x))
        identity1 = h1_
        h1 = F.max_pool3d(h1_, 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2_ = torch.tanh(self.l2(h1))
        identity2 = h2_
        h2 = F.max_pool3d(h2_, 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3_ = torch.tanh(self.l3(h2))
        identity3 = h3_
        h3 = F.max_pool3d(h3_, 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        #h4 = F.max_pool3d(torch.tanh(self.l4(h3)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h4: {0}'.format(h4.shape))
        #h5 = F.max_pool3d(torch.tanh(self.l5(h4)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h5: {0}'.format(h5.shape))
        #h6 = F.max_pool3d(torch.tanh(self.l6(h5)), (2, 2, 1), (2, 2, 1))
        #logger.debug('h6: {0}'.format(h6.shape))
        h7 = h3.view(-1,48*24*3*8)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))
        identity4 = h8

        # Decoder
        l10_ = h8.view(-1,self.nmode)
        logger.debug('l10_: {0}'.format(l10_.shape))
        l10 = l10_ + identity4
        l11 = torch.tanh(self.ld11(l10)).view(-1, 8, 48, 24, 3)
        logger.debug('l11: {0}'.format(l11.shape))
        #h11 = F.interpolate(l11, size=h5.shape[2:])
        #logger.debug('h11: {0}'.format(h11.shape))
        #l12 = torch.tanh(self.ld12(h11))
        #logger.debug('l12: {0}'.format(l12.shape))
        #h12 = F.interpolate(l12, size=h4.shape[2:])
        #logger.debug('h12: {0}'.format(h12.shape))
        #l13 = torch.tanh(self.ld13(h12))
        #logger.debug('l13: {0}'.format(l13.shape))
        #h13 = F.interpolate(l13, size=h3.shape[2:])
        #logger.debug('h13: {0}'.format(h13.shape))
        #l14 = torch.tanh(self.ld14(h13))
        #logger.debug('l14: {0}'.format(l14.shape))
        h14_ = F.interpolate(l11, size=h2.shape[2:])
        h14 = h14_ + identity3
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15_ = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15_: {0}'.format(h15_.shape))
        h15 = h15_ + identity2
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16_ = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16_: {0}'.format(h16_.shape))
        h16 = h16_ + identity1
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class CCNNAE3DAS2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False):
        super(CCNNAE3DAS2D, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        # Encoder
        self.l1 = nn.Conv2d(cn*24, 384, 3, 1, 1)
        self.l2 = nn.Conv2d(384, 96, 3, 1, 1)
        self.l3 = nn.Conv2d(96, 48, 3, 1, 1)
        self.l4 = nn.Conv2d(48, 24, 3, 1, 1)
        self.l5 = nn.Conv2d(24, 12, 3, 1, 1)
        self.l6 = nn.Conv2d(12, 12, 3, 1, 1)
        self.l7 = nn.Linear(6*3*12, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, 6*3*12)
        self.ld12 = nn.Conv2d(12, 12, 3, 1, 1)
        self.ld13 = nn.Conv2d(12, 24, 3, 1, 1)
        self.ld14 = nn.Conv2d(24, 48, 3, 1, 1)
        self.ld15 = nn.Conv2d(48, 96, 3, 1, 1)
        self.ld16 = nn.Conv2d(96, 192, 3, 1, 1)
        self.ld17 = nn.Conv2d(192, cn*24, 3, 1, 1)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = F.max_pool2d(torch.tanh(self.l1(x)), 2, 2)
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2)
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2)
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2)
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2)
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2)
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,6*3*12)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 12, 6, 3)
        logger.debug('l11: {0}'.format(l11.shape))
        h11 = F.interpolate(l11, size=h5.shape[2:])
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = torch.tanh(self.ld12(h11))
        logger.debug('l12: {0}'.format(l12.shape))
        h12 = F.interpolate(l12, size=h4.shape[2:])
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = torch.tanh(self.ld13(h12))
        logger.debug('l13: {0}'.format(l13.shape))
        h13 = F.interpolate(l13, size=h3.shape[2:])
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = torch.tanh(self.ld14(h13))
        logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l14, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = torch.tanh(self.ld15(h14))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = torch.tanh(self.ld16(h15))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.ld17(h16)
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class CCNNAE3DAS2DBN(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False):
        super(CCNNAE3DAS2DBN, self).__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        # Encoder
        self.l1 = nn.Conv2d(cn*24, 384, 3, 1, 1)
        self.l2 = nn.Conv2d(384, 96, 3, 1, 1)
        self.l3 = nn.Conv2d(96, 48, 3, 1, 1)
        self.l4 = nn.Conv2d(48, 24, 3, 1, 1)
        self.l5 = nn.Conv2d(24, 12, 3, 1, 1)
        self.l6 = nn.Conv2d(12, 12, 3, 1, 1)
        self.l7 = nn.Linear(6*3*12, nmode)
        # Decoder
        self.ld11 = nn.Linear(nmode, 6*3*12)
        self.ld12 = nn.Conv2d(12, 12, 3, 1, 1)
        self.ld13 = nn.Conv2d(12, 24, 3, 1, 1)
        self.ld14 = nn.Conv2d(24, 48, 3, 1, 1)
        self.ld15 = nn.Conv2d(48, 96, 3, 1, 1)
        self.ld16 = nn.Conv2d(96, 192, 3, 1, 1)
        self.ld17 = nn.Conv2d(192, cn*24, 3, 1, 1)

        self.bn1 = nn.BatchNorm2d(384)
        self.bn2 = nn.BatchNorm2d(96)
        self.bn3 = nn.BatchNorm2d(48)
        self.bn4 = nn.BatchNorm2d(24)
        self.bn5 = nn.BatchNorm2d(12)
        self.bn6 = nn.BatchNorm2d(12)
        self.bn7 = nn.BatchNorm2d(12)
        self.bn8 = nn.BatchNorm2d(12)
        self.bn9 = nn.BatchNorm2d(24)
        self.bn10 = nn.BatchNorm2d(48)
        self.bn11 = nn.BatchNorm2d(96)
        self.bn12 = nn.BatchNorm2d(192)
        self.bn13 = nn.BatchNorm2d(cn*24)

        initialW(self.l1.weight)
        initialW(self.l2.weight)
        initialW(self.l3.weight)
        initialW(self.l4.weight)
        initialW(self.l5.weight)
        initialW(self.l6.weight)
        initialW(self.l7.weight)

        initialW(self.ld11.weight)
        initialW(self.ld12.weight)
        initialW(self.ld13.weight)
        initialW(self.ld14.weight)
        initialW(self.ld15.weight)
        initialW(self.ld16.weight)
        initialW(self.ld17.weight)

        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.bias)
        nn.init.zeros_(self.l3.bias)
        nn.init.zeros_(self.l4.bias)
        nn.init.zeros_(self.l5.bias)
        nn.init.zeros_(self.l6.bias)
        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)
        nn.init.zeros_(self.ld12.bias)
        nn.init.zeros_(self.ld13.bias)
        nn.init.zeros_(self.ld14.bias)
        nn.init.zeros_(self.ld15.bias)
        nn.init.zeros_(self.ld16.bias)
        nn.init.zeros_(self.ld17.bias)

        nn.init.ones_(self.bn1.weight)
        nn.init.zeros_(self.bn1.bias)
        nn.init.ones_(self.bn2.weight)
        nn.init.zeros_(self.bn2.bias)
        nn.init.ones_(self.bn3.weight)
        nn.init.zeros_(self.bn3.bias)
        nn.init.ones_(self.bn4.weight)
        nn.init.zeros_(self.bn4.bias)
        nn.init.ones_(self.bn5.weight)
        nn.init.zeros_(self.bn5.bias)
        nn.init.ones_(self.bn6.weight)
        nn.init.zeros_(self.bn6.bias)
        nn.init.ones_(self.bn7.weight)
        nn.init.zeros_(self.bn7.bias)
        nn.init.ones_(self.bn8.weight)
        nn.init.zeros_(self.bn8.bias)
        nn.init.ones_(self.bn9.weight)
        nn.init.zeros_(self.bn9.bias)
        nn.init.ones_(self.bn10.weight)
        nn.init.zeros_(self.bn10.bias)
        nn.init.ones_(self.bn11.weight)
        nn.init.zeros_(self.bn11.bias)
        nn.init.ones_(self.bn12.weight)
        nn.init.zeros_(self.bn12.bias)
        nn.init.ones_(self.bn13.weight)
        nn.init.zeros_(self.bn13.bias)

    def __call__(self, x):
        # Encoder
        logger.debug('x: {0}'.format(x.shape))
        h1 = self.bn1(F.max_pool2d(torch.tanh(self.l1(x)), 2, 2))
        logger.debug('h1: {0}'.format(h1.shape))
        h2 = self.bn2(F.max_pool2d(torch.tanh(self.l2(h1)), 2, 2))
        logger.debug('h2: {0}'.format(h2.shape))
        h3 = self.bn3(F.max_pool2d(torch.tanh(self.l3(h2)), 2, 2))
        logger.debug('h3: {0}'.format(h3.shape))
        h4 = self.bn4(F.max_pool2d(torch.tanh(self.l4(h3)), 2, 2))
        logger.debug('h4: {0}'.format(h4.shape))
        h5 = self.bn5(F.max_pool2d(torch.tanh(self.l5(h4)), 2, 2))
        logger.debug('h5: {0}'.format(h5.shape))
        h6 = self.bn6(F.max_pool2d(torch.tanh(self.l6(h5)), 2, 2))
        logger.debug('h6: {0}'.format(h6.shape))
        h7 = h6.reshape(-1,6*3*12)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        # Decoder
        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = self.bn7(torch.tanh(self.ld11(l10)).view(-1, 12, 6, 3))
        logger.debug('l11: {0}'.format(l11.shape))
        h11 = F.interpolate(l11, size=h5.shape[2:])
        logger.debug('h11: {0}'.format(h11.shape))
        l12 = self.bn8(torch.tanh(self.ld12(h11)))
        logger.debug('l12: {0}'.format(l12.shape))
        h12 = F.interpolate(l12, size=h4.shape[2:])
        logger.debug('h12: {0}'.format(h12.shape))
        l13 = self.bn9(torch.tanh(self.ld13(h12)))
        logger.debug('l13: {0}'.format(l13.shape))
        h13 = F.interpolate(l13, size=h3.shape[2:])
        logger.debug('h13: {0}'.format(h13.shape))
        l14 = self.bn10(torch.tanh(self.ld14(h13)))
        logger.debug('l14: {0}'.format(l14.shape))
        h14 = F.interpolate(l14, size=h2.shape[2:])
        logger.debug('h14: {0}'.format(h14.shape))
        l15 = self.bn11(torch.tanh(self.ld15(h14)))
        logger.debug('l15: {0}'.format(l15.shape))
        h15 = F.interpolate(l15, size=h1.shape[2:])
        logger.debug('h15: {0}'.format(h15.shape))
        l16 = self.bn12(torch.tanh(self.ld16(h15)))
        logger.debug('l16: {0}'.format(l16.shape))
        h16 = F.interpolate(l16, size=x.shape[2:])
        logger.debug('h16: {0}'.format(h16.shape))
        l17 = self.bn13(self.ld17(h16))
        logger.debug('l17: {0}'.format(l17.shape))

        return l17

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)


class MSCNNAE3D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(MSCNNAE3D, self).__init__()
        # Encoder
        self.l1_1 = nn.Conv3d(3, 16, 3, 1, 1)
        self.l2_1 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3_1 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l4_1 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l5_1 = nn.Conv3d(8, 4, 3, 1, 1)
        self.l6_1 = nn.Conv3d(4, 4, 3, 1, 1)
        # Encoder 2
        self.l1_2 = nn.Conv3d(3, 16, 5, 1, 2)
        self.l2_2 = nn.Conv3d(16, 8, 5, 1, 2)
        self.l3_2 = nn.Conv3d(8, 8, 3, 1, 2)
        self.l4_2 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l5_2 = nn.Conv3d(8, 4, 3, 1, 1)
        self.l6_2 = nn.Conv3d(4, 4, 3, 1, 1)
        # Encoder 3
        self.l1_3 = nn.Conv3d(3, 16, 9, 1, 4)
        self.l2_3 = nn.Conv3d(16, 8, 9, 1, 4)
        self.l3_3 = nn.Conv3d(8, 8, 9, 1, 4)
        self.l4_3 = nn.Conv3d(8, 8, 3, 1, 1)
        self.l5_3 = nn.Conv3d(8, 4, 3, 1, 1)
        self.l6_3 = nn.Conv3d(4, 4, 3, 1, 1)

        self.l7 = nn.Linear(6*3*3*4, nmode)

        self.ld11 = nn.Linear(nmode, 6*3*3*4)

        # Decoder 1
        self.ld12_1 = nn.Conv3d(4, 4, 3, 1, 1)
        self.ld13_1 = nn.Conv3d(4, 8, 3, 1, 1)
        self.ld14_1 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15_1 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16_1 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17_1 = nn.Conv3d(16, 3, 3, 1, 1)
        # Decoder 2
        self.ld12_2 = nn.Conv3d(4, 4, 3, 1, 1)
        self.ld13_2 = nn.Conv3d(4, 8, 3, 1, 1)
        self.ld14_2 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15_2 = nn.Conv3d(8, 8, 5, 1, 2)
        self.ld16_2 = nn.Conv3d(8, 16, 5, 1, 2)
        self.ld17_2 = nn.Conv3d(16, 3, 5, 1, 2)
        # Decoder 3
        self.ld12_3 = nn.Conv3d(4, 4, 3, 1, 1)
        self.ld13_3 = nn.Conv3d(4, 8, 3, 1, 1)
        self.ld14_3 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld15_3 = nn.Conv3d(8, 8, 9, 1, 4)
        self.ld16_3 = nn.Conv3d(8, 16, 9, 1, 4)
        self.ld17_3 = nn.Conv3d(16, 3, 9, 1, 4)

        initialW(self.l1_1.weight)
        initialW(self.l2_1.weight)
        initialW(self.l3_1.weight)
        initialW(self.l4_1.weight)
        initialW(self.l5_1.weight)
        initialW(self.l6_1.weight)
        initialW(self.l1_2.weight)
        initialW(self.l2_2.weight)
        initialW(self.l3_2.weight)
        initialW(self.l4_2.weight)
        initialW(self.l5_2.weight)
        initialW(self.l6_2.weight)
        initialW(self.l1_3.weight)
        initialW(self.l2_3.weight)
        initialW(self.l3_3.weight)
        initialW(self.l4_3.weight)
        initialW(self.l5_3.weight)
        initialW(self.l6_3.weight)

        initialW(self.l7.weight)

        initialW(self.ld11.weight)

        initialW(self.ld12_1.weight)
        initialW(self.ld13_1.weight)
        initialW(self.ld14_1.weight)
        initialW(self.ld15_1.weight)
        initialW(self.ld16_1.weight)
        initialW(self.ld17_1.weight)
        initialW(self.ld12_2.weight)
        initialW(self.ld13_2.weight)
        initialW(self.ld14_2.weight)
        initialW(self.ld15_2.weight)
        initialW(self.ld16_2.weight)
        initialW(self.ld17_2.weight)
        initialW(self.ld12_3.weight)
        initialW(self.ld13_3.weight)
        initialW(self.ld14_3.weight)
        initialW(self.ld15_3.weight)
        initialW(self.ld16_3.weight)
        initialW(self.ld17_3.weight)

        nn.init.zeros_(self.l1_1.bias)
        nn.init.zeros_(self.l2_1.bias)
        nn.init.zeros_(self.l3_1.bias)
        nn.init.zeros_(self.l4_1.bias)
        nn.init.zeros_(self.l5_1.bias)
        nn.init.zeros_(self.l6_1.bias)
        nn.init.zeros_(self.l1_2.bias)
        nn.init.zeros_(self.l2_2.bias)
        nn.init.zeros_(self.l3_2.bias)
        nn.init.zeros_(self.l4_2.bias)
        nn.init.zeros_(self.l5_2.bias)
        nn.init.zeros_(self.l6_2.bias)
        nn.init.zeros_(self.l1_3.bias)
        nn.init.zeros_(self.l2_3.bias)
        nn.init.zeros_(self.l3_3.bias)
        nn.init.zeros_(self.l4_3.bias)
        nn.init.zeros_(self.l5_3.bias)
        nn.init.zeros_(self.l6_3.bias)

        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)

        nn.init.zeros_(self.ld12_1.bias)
        nn.init.zeros_(self.ld13_1.bias)
        nn.init.zeros_(self.ld14_1.bias)
        nn.init.zeros_(self.ld15_1.bias)
        nn.init.zeros_(self.ld16_1.bias)
        nn.init.zeros_(self.ld17_1.bias)
        nn.init.zeros_(self.ld12_2.bias)
        nn.init.zeros_(self.ld13_2.bias)
        nn.init.zeros_(self.ld14_2.bias)
        nn.init.zeros_(self.ld15_2.bias)
        nn.init.zeros_(self.ld16_2.bias)
        nn.init.zeros_(self.ld17_2.bias)
        nn.init.zeros_(self.ld12_3.bias)
        nn.init.zeros_(self.ld13_3.bias)
        nn.init.zeros_(self.ld14_3.bias)
        nn.init.zeros_(self.ld15_3.bias)
        nn.init.zeros_(self.ld16_3.bias)
        nn.init.zeros_(self.ld17_3.bias)

    def __call__(self, x):
        logger.debug('x: {0}'.format(x.shape))
        # Encoder 1
        h1_1 = F.max_pool3d(torch.tanh(self.l1_1(x)), 2, 2)
        logger.debug('h1_1: {0}'.format(h1_1.shape))
        h2_1 = F.max_pool3d(torch.tanh(self.l2_1(h1_1)), 2, 2)
        logger.debug('h2_1: {0}'.format(h2_1.shape))
        h3_1 = F.max_pool3d(torch.tanh(self.l3_1(h2_1)), 2, 2)
        logger.debug('h3_1: {0}'.format(h3_1.shape))
        h4_1 = F.max_pool3d(torch.tanh(self.l4_1(h3_1)), (2, 2, 1), (2, 2, 1))
        logger.debug('h4_1: {0}'.format(h4_1.shape))
        h5_1 = F.max_pool3d(torch.tanh(self.l5_1(h4_1)), (2, 2, 1), (2, 2, 1))
        logger.debug('h5_1: {0}'.format(h5_1.shape))
        h6_1 = F.max_pool3d(torch.tanh(self.l6_1(h5_1)), (2, 2, 1), (2, 2, 1))
        logger.debug('h6_1: {0}'.format(h6_1.shape))
        # Encoder 2
        h1_2 = F.max_pool3d(torch.tanh(self.l1_2(x)), 2, 2)
        logger.debug('h1_2: {0}'.format(h1_2.shape))
        h2_2 = F.max_pool3d(torch.tanh(self.l2_2(h1_2)), 2, 2)
        logger.debug('h2_2: {0}'.format(h2_2.shape))
        h3_2 = F.max_pool3d(torch.tanh(self.l3_2(h2_2)), 2, 2)
        logger.debug('h3_2: {0}'.format(h3_2.shape))
        h4_2 = F.max_pool3d(torch.tanh(self.l4_2(h3_2)), (2, 2, 1), (2, 2, 1))
        logger.debug('h4_2: {0}'.format(h4_2.shape))
        h5_2 = F.max_pool3d(torch.tanh(self.l5_2(h4_2)), (2, 2, 1), (2, 2, 1))
        logger.debug('h5_2: {0}'.format(h5_2.shape))
        h6_2 = F.max_pool3d(torch.tanh(self.l6_2(h5_2)), (2, 2, 1), (2, 2, 1))
        logger.debug('h6_2: {0}'.format(h6_2.shape))
        # Encoder 3
        h1_3 = F.max_pool3d(torch.tanh(self.l1_3(x)), 2, 2)
        logger.debug('h1_3: {0}'.format(h1_3.shape))
        h2_3 = F.max_pool3d(torch.tanh(self.l2_3(h1_3)), 2, 2)
        logger.debug('h2_3: {0}'.format(h2_3.shape))
        h3_3 = F.max_pool3d(torch.tanh(self.l3_3(h2_3)), 2, 2)
        logger.debug('h3_3: {0}'.format(h3_3.shape))
        h4_3 = F.max_pool3d(torch.tanh(self.l4_3(h3_3)), (2, 2, 1), (2, 2, 1))
        logger.debug('h4_3: {0}'.format(h4_3.shape))
        h5_3 = F.max_pool3d(torch.tanh(self.l5_3(h4_3)), (2, 2, 1), (2, 2, 1))
        logger.debug('h5_3: {0}'.format(h5_3.shape))
        h6_3 = F.max_pool3d(torch.tanh(self.l6_3(h5_3)), (2, 2, 1), (2, 2, 1))
        logger.debug('h6_3: {0}'.format(h6_3.shape))

        h3 = torch.add(h6_1, h6_2, h6_3)

        h7 = h6.view(-1,6*3*3*4)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        l10 = h8.view(-1,nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 4, 6, 3, 3)
        logger.debug('l11: {0}'.format(l11.shape))

        # Decoder 1
        h11_1 = F.interpolate(l11_1, size=h5_1.shape[2:])
        logger.debug('h11_1: {0}'.format(h11_1.shape))
        l12_1 = torch.tanh(self.ld12_1(h11_1))
        logger.debug('l12_1: {0}'.format(l12_1.shape))
        h12_1 = F.interpolate(l12_1, size=h4_1.shape[2:])
        logger.debug('h12_1: {0}'.format(h12_1.shape))
        l13_1 = torch.tanh(self.ld13_1(h12_1))
        logger.debug('l13_1: {0}'.format(l13_1.shape))
        h13_1 = F.interpolate(l13_1, size=h3_1.shape[2:])
        logger.debug('h13_1: {0}'.format(h13_1.shape))
        l14_1 = torch.tanh(self.ld14_1(h13_1))
        logger.debug('l14_1: {0}'.format(l14_1.shape))
        h14_1 = F.interpolate(l14_1, size=h2_1.shape[2:])
        logger.debug('h14_1: {0}'.format(h14_1.shape))
        l15_1 = torch.tanh(self.ld15_1(h14_1))
        logger.debug('l15_1: {0}'.format(l15_1.shape))
        h15_1 = F.interpolate(l15_1, size=h1_1.shape[2:])
        logger.debug('h15_1: {0}'.format(h15_1.shape))
        l16_1 = torch.tanh(self.ld16_1(h15_1))
        logger.debug('l16_1: {0}'.format(l16_1.shape))
        h16_1 = F.interpolate(l16_1, size=x.shape[2:])
        logger.debug('h16_1: {0}'.format(h16_1.shape))
        l17_1 = self.ld17_1(h16_1)
        logger.debug('l17_1: {0}'.format(l17_1.shape))
        # Decoder 2
        h11_2 = F.interpolate(l11_2, size=h5_2.shape[2:])
        logger.debug('h11_2: {0}'.format(h11_2.shape))
        l12_2 = torch.tanh(self.ld12_2(h11_2))
        logger.debug('l12_2: {0}'.format(l12_2.shape))
        h12_2 = F.interpolate(l12_2, size=h4_2.shape[2:])
        logger.debug('h12_2: {0}'.format(h12_2.shape))
        l13_2 = torch.tanh(self.ld13_2(h12_2))
        logger.debug('l13_2: {0}'.format(l13_2.shape))
        h13_2 = F.interpolate(l13_2, size=h3_2.shape[2:])
        logger.debug('h13_2: {0}'.format(h13_2.shape))
        l14_2 = torch.tanh(self.ld14_2(h13_2))
        logger.debug('l14_2: {0}'.format(l14_2.shape))
        h14_2 = F.interpolate(l14_2, size=h2_2.shape[2:])
        logger.debug('h14_2: {0}'.format(h14_2.shape))
        l15_2 = torch.tanh(self.ld15_2(h14_2))
        logger.debug('l15_2: {0}'.format(l15_2.shape))
        h15_2 = F.interpolate(l15_2, size=h1_2.shape[2:])
        logger.debug('h15_2: {0}'.format(h15_2.shape))
        l16_2 = torch.tanh(self.ld16_2(h15_2))
        logger.debug('l16_2: {0}'.format(l16_2.shape))
        h16_2 = F.interpolate(l16_2, size=x.shape[2:])
        logger.debug('h16_2: {0}'.format(h16_2.shape))
        l17_2 = self.ld17_2(h16_2)
        logger.debug('l17_2: {0}'.format(l17_2.shape))
        # Decoder 3
        h11_3 = F.interpolate(l11_3, size=h5_3.shape[2:])
        logger.debug('h11_3: {0}'.format(h11_3.shape))
        l12_3 = torch.tanh(self.ld12_3(h11_3))
        logger.debug('l12_3: {0}'.format(l12_3.shape))
        h12_3 = F.interpolate(l12_3, size=h4_3.shape[2:])
        logger.debug('h12_3: {0}'.format(h12_3.shape))
        l13_3 = torch.tanh(self.ld13_3(h12_3))
        logger.debug('l13_3: {0}'.format(l13_3.shape))
        h13_3 = F.interpolate(l13_3, size=h3_3.shape[2:])
        logger.debug('h13_3: {0}'.format(h13_3.shape))
        l14_3 = torch.tanh(self.ld14_3(h13_3))
        logger.debug('l14_3: {0}'.format(l14_3.shape))
        h14_3 = F.interpolate(l14_3, size=h2_3.shape[2:])
        logger.debug('h14_3: {0}'.format(h14_3.shape))
        l15_3 = torch.tanh(self.ld15_3(h14_3))
        logger.debug('l15_3: {0}'.format(l15_3.shape))
        h15_3 = F.interpolate(l15_3, size=h1_3.shape[2:])
        logger.debug('h15_3: {0}'.format(h15_3.shape))
        l16_3 = torch.tanh(self.ld16_3(h15_3))
        logger.debug('l16_3: {0}'.format(l16_3.shape))
        h16_3 = F.interpolate(l16_3, size=x.shape[2:])
        logger.debug('h16_3: {0}'.format(h16_3.shape))
        l17_3 = self.ld17_3(h16_3)
        logger.debug('l17_3: {0}'.format(l17_3.shape))

        return torch.add(l17_1, l17_2, l17_3)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class MSCNNAE3DMod1(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(MSCNNAE3DMod1, self).__init__()
        self.nmode = nmode
        # Encoder 1
        self.l1_1 = nn.Conv3d(3, 16, 3, 1, 1)
        self.l2_1 = nn.Conv3d(16, 8, 3, 1, 1)
        self.l3_1 = nn.Conv3d(8, 8, 3, 1, 1)
        # Encoder 2
        self.l1_2 = nn.Conv3d(3, 16, 5, 1, 2)
        self.l2_2 = nn.Conv3d(16, 8, 5, 1, 2)
        self.l3_2 = nn.Conv3d(8, 8, 3, 1, 2)
        # Encoder 3
        self.l1_3 = nn.Conv3d(3, 16, 9, 1, 4)
        self.l2_3 = nn.Conv3d(16, 8, 9, 1, 4)
        self.l3_3 = nn.Conv3d(8, 8, 9, 1, 4)

        self.l7 = nn.Linear(48*24*3*8, nmode)

        self.ld11 = nn.Linear(nmode, 48*24*3*8)

        # Decoder 1
        self.ld15_1 = nn.Conv3d(8, 8, 3, 1, 1)
        self.ld16_1 = nn.Conv3d(8, 16, 3, 1, 1)
        self.ld17_1 = nn.Conv3d(16, 3, 3, 1, 1)
        # Decoder 2
        self.ld15_2 = nn.Conv3d(8, 8, 5, 1, 2)
        self.ld16_2 = nn.Conv3d(8, 16, 5, 1, 2)
        self.ld17_2 = nn.Conv3d(16, 3, 5, 1, 2)
        # Decoder 3
        self.ld15_3 = nn.Conv3d(8, 8, 9, 1, 4)
        self.ld16_3 = nn.Conv3d(8, 16, 9, 1, 4)
        self.ld17_3 = nn.Conv3d(16, 3, 9, 1, 4)

        initialW(self.l1_1.weight)
        initialW(self.l2_1.weight)
        initialW(self.l3_1.weight)
        initialW(self.l1_2.weight)
        initialW(self.l2_2.weight)
        initialW(self.l3_2.weight)
        initialW(self.l1_3.weight)
        initialW(self.l2_3.weight)
        initialW(self.l3_3.weight)

        initialW(self.l7.weight)

        initialW(self.ld11.weight)

        initialW(self.ld15_1.weight)
        initialW(self.ld16_1.weight)
        initialW(self.ld17_1.weight)
        initialW(self.ld15_2.weight)
        initialW(self.ld16_2.weight)
        initialW(self.ld17_2.weight)
        initialW(self.ld15_3.weight)
        initialW(self.ld16_3.weight)
        initialW(self.ld17_3.weight)

        nn.init.zeros_(self.l1_1.bias)
        nn.init.zeros_(self.l2_1.bias)
        nn.init.zeros_(self.l3_1.bias)
        nn.init.zeros_(self.l1_2.bias)
        nn.init.zeros_(self.l2_2.bias)
        nn.init.zeros_(self.l3_2.bias)
        nn.init.zeros_(self.l1_3.bias)
        nn.init.zeros_(self.l2_3.bias)
        nn.init.zeros_(self.l3_3.bias)

        nn.init.zeros_(self.l7.bias)

        nn.init.zeros_(self.ld11.bias)

        nn.init.zeros_(self.ld15_1.bias)
        nn.init.zeros_(self.ld16_1.bias)
        nn.init.zeros_(self.ld17_1.bias)
        nn.init.zeros_(self.ld15_2.bias)
        nn.init.zeros_(self.ld16_2.bias)
        nn.init.zeros_(self.ld17_2.bias)
        nn.init.zeros_(self.ld15_3.bias)
        nn.init.zeros_(self.ld16_3.bias)
        nn.init.zeros_(self.ld17_3.bias)

    def __call__(self, x):
        logger.debug('x: {0}'.format(x.shape))
        # Encoder 1
        h1_1 = F.max_pool3d(torch.tanh(self.l1_1(x)), 2, 2)
        logger.debug('h1_1: {0}'.format(h1_1.shape))
        h2_1 = F.max_pool3d(torch.tanh(self.l2_1(h1_1)), 2, 2)
        logger.debug('h2_1: {0}'.format(h2_1.shape))
        h3_1 = F.max_pool3d(torch.tanh(self.l3_1(h2_1)), 2, 2)
        logger.debug('h3_1: {0}'.format(h3_1.shape))
        # Encoder 2
        h1_2 = F.max_pool3d(torch.tanh(self.l1_2(x)), 2, 2)
        logger.debug('h1_2: {0}'.format(h1_2.shape))
        h2_2 = F.max_pool3d(torch.tanh(self.l2_2(h1_2)), 2, 2)
        logger.debug('h2_2: {0}'.format(h2_2.shape))
        h3_2 = F.max_pool3d(torch.tanh(self.l3_2(h2_2)), 2, 2)
        logger.debug('h3_2: {0}'.format(h3_2.shape))
        # Encoder 3
        h1_3 = F.max_pool3d(torch.tanh(self.l1_3(x)), 2, 2)
        logger.debug('h1_3: {0}'.format(h1_3.shape))
        h2_3 = F.max_pool3d(torch.tanh(self.l2_3(h1_3)), 2, 2)
        logger.debug('h2_3: {0}'.format(h2_3.shape))
        h3_3 = F.max_pool3d(torch.tanh(self.l3_3(h2_3)), 2, 2)
        logger.debug('h3_3: {0}'.format(h3_3.shape))

        h3 = torch.add(h3_1, h3_2, h3_3)

        h7 = h3.view(-1,48*24*3*8)
        logger.debug('h7: {0}'.format(h7.shape))
        h8 = torch.tanh(self.l7(h7))
        logger.debug('h8: {0}'.format(h8.shape))

        l10 = h8.view(-1,self.nmode)
        logger.debug('l10: {0}'.format(l10.shape))
        l11 = torch.tanh(self.ld11(l10)).view(-1, 8, 48, 24, 3)
        logger.debug('l11: {0}'.format(l11.shape))

        # Decoder 1
        h14_1 = F.interpolate(l11_1, size=h2_1.shape[2:])
        logger.debug('h14_1: {0}'.format(h14_1.shape))
        l15_1 = torch.tanh(self.ld15_1(h14_1))
        logger.debug('l15_1: {0}'.format(l15_1.shape))
        h15_1 = F.interpolate(l15_1, size=h1_1.shape[2:])
        logger.debug('h15_1: {0}'.format(h15_1.shape))
        l16_1 = torch.tanh(self.ld16_1(h15_1))
        logger.debug('l16_1: {0}'.format(l16_1.shape))
        h16_1 = F.interpolate(l16_1, size=x.shape[2:])
        logger.debug('h16_1: {0}'.format(h16_1.shape))
        l17_1 = self.ld17_1(h16_1)
        logger.debug('l17_1: {0}'.format(l17_1.shape))
        # Decoder 2
        h14_2 = F.interpolate(l11_2, size=h2_2.shape[2:])
        logger.debug('h14_2: {0}'.format(h14_2.shape))
        l15_2 = torch.tanh(self.ld15_2(h14_2))
        logger.debug('l15_2: {0}'.format(l15_2.shape))
        h15_2 = F.interpolate(l15_2, size=h1_2.shape[2:])
        logger.debug('h15_2: {0}'.format(h15_2.shape))
        l16_2 = torch.tanh(self.ld16_2(h15_2))
        logger.debug('l16_2: {0}'.format(l16_2.shape))
        h16_2 = F.interpolate(l16_2, size=x.shape[2:])
        logger.debug('h16_2: {0}'.format(h16_2.shape))
        l17_2 = self.ld17_2(h16_2)
        logger.debug('l17_2: {0}'.format(l17_2.shape))
        # Decoder 3
        h14_3 = F.interpolate(l11_3, size=h2_3.shape[2:])
        logger.debug('h14_3: {0}'.format(h14_3.shape))
        l15_3 = torch.tanh(self.ld15_3(h14_3))
        logger.debug('l15_3: {0}'.format(l15_3.shape))
        h15_3 = F.interpolate(l15_3, size=h1_3.shape[2:])
        logger.debug('h15_3: {0}'.format(h15_3.shape))
        l16_3 = torch.tanh(self.ld16_3(h15_3))
        logger.debug('l16_3: {0}'.format(l16_3.shape))
        h16_3 = F.interpolate(l16_3, size=x.shape[2:])
        logger.debug('h16_3: {0}'.format(h16_3.shape))
        l17_3 = self.ld17_3(h16_3)
        logger.debug('l17_3: {0}'.format(l17_3.shape))

        return torch.add(l17_1, l17_2, l17_3)

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class ROMLSTMSerial(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2):
        super(ROMLSTMSerial, self).__init__()
        self.nmode = nmode

        self.l11 = nn.LSTM(nmode, 72, 1, batch_first=True)
        self.l12 = nn.Dropout(0.15)
        self.l21 = nn.LSTM(72, 72, 1, batch_first=True)
        self.l22 = nn.Dropout(0.15)
        self.l31 = nn.LSTM(72, 72, 1, batch_first=True)
        self.l32 = nn.Dropout(0.15)
        self.l4 = nn.Linear(72, nmode)

        initialW(self.l4.weight)

        nn.init.zeros_(self.l4.bias)

    def __call__(self, x):
        h11, _ = self.l11(x)
        h12    = torch.tanh(h11)
        h13    = self.l12(h12)
        h21, _ = self.l21(h13)
        h22    = torch.tanh(h21)
        h23    = self.l22(h22)
        h31, _ = self.l31(h23)
        h32    = torch.tanh(h31)
        h33    = self.l32(h32)
        h4     = self.l4(h33)

        logger.debug('x: {0}'.format(x.shape))
        logger.debug('h11: {0}'.format(h11.shape))
        logger.debug('h12: {0}'.format(h12.shape))
        logger.debug('h21: {0}'.format(h21.shape))
        logger.debug('h22: {0}'.format(h22.shape))
        logger.debug('h31: {0}'.format(h31.shape))
        logger.debug('h32: {0}'.format(h32.shape))
        logger.debug('h4: {0}'.format(h4.shape))

        return h4

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class ROMLSTMParallel(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, num_layers=1):
        super(ROMLSTMParallel, self).__init__()
        self.nmode = nmode

        self.l11 = nn.LSTM(int(1.0*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l12 = nn.LSTM(int(1.0*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l21 = nn.LSTM(int(1.0*nmode), int(1.5*nmode), num_layers, batch_first=True)
        self.l22 = nn.LSTM(int(1.5*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l31 = nn.LSTM(int(1.0*nmode), int(2.0*nmode), num_layers, batch_first=True)
        self.l32 = nn.LSTM(int(2.0*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l41 = nn.LSTM(int(1.0*nmode), int(2.5*nmode), num_layers, batch_first=True)
        self.l42 = nn.LSTM(int(2.5*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l51 = nn.LSTM(int(1.0*nmode), int(3.0*nmode), num_layers, batch_first=True)
        self.l52 = nn.LSTM(int(3.0*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l61 = nn.LSTM(int(1.0*nmode), int(3.5*nmode), num_layers, batch_first=True)
        self.l62 = nn.LSTM(int(3.5*nmode), int(1.0*nmode), num_layers, batch_first=True)
        self.l71 = nn.LSTM(int(1.0*nmode), int(4.0*nmode), num_layers, batch_first=True)
        self.l72 = nn.LSTM(int(4.0*nmode), int(1.0*nmode), num_layers, batch_first=True)

    def __call__(self, x):
        h11, _ = self.l11(x)
        h11_   = torch.tanh(h11)
        h12, _ = self.l12(h11_)
        h21, _ = self.l21(x)
        h21_   = torch.tanh(h21)
        h22, _ = self.l22(h21_)
        h31, _ = self.l31(x)
        h31_   = torch.tanh(h31)
        h32, _ = self.l32(h31_)
        h41, _ = self.l41(x)
        h41_   = torch.tanh(h41)
        h42, _ = self.l42(h41_)
        h51, _ = self.l51(x)
        h51_   = torch.tanh(h51)
        h52, _ = self.l52(h51_)
        h61, _ = self.l61(x)
        h61_   = torch.tanh(h61)
        h62, _ = self.l62(h61_)
        h71, _ = self.l71(x)
        h71_   = torch.tanh(h71)
        h72, _ = self.l72(h71_)

        h8 = torch.tanh(torch.stack([h12, h22, h32, h42, h52, h62, h72]).sum(dim=0))

        logger.debug('x: {0}'.format(x.shape))
        logger.debug('h11: {0}'.format(h11.shape))
        logger.debug('h12: {0}'.format(h12.shape))
        logger.debug('h21: {0}'.format(h21.shape))
        logger.debug('h22: {0}'.format(h22.shape))
        logger.debug('h31: {0}'.format(h31.shape))
        logger.debug('h32: {0}'.format(h32.shape))
        logger.debug('h41: {0}'.format(h41.shape))
        logger.debug('h42: {0}'.format(h42.shape))
        logger.debug('h51: {0}'.format(h51.shape))
        logger.debug('h52: {0}'.format(h52.shape))
        logger.debug('h61: {0}'.format(h61.shape))
        logger.debug('h62: {0}'.format(h62.shape))
        logger.debug('h71: {0}'.format(h71.shape))
        logger.debug('h72: {0}'.format(h72.shape))
        logger.debug('h8: {0}'.format(h8.shape))

        return h8

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

class TransBlock(nn.Module):
    def __init__(self, shape, channel_out):
        super().__init__()
        self.channel_out = channel_out
        self.mha = nn.MultiheadAttention(shape[1]*shape[2], 1)
        self.shortcut_mha = self._shortcut(shape[0], shape[0])
        self.fc = nn.Linear(shape[0]*shape[1]*shape[2], channel_out*shape[1]*shape[2])
        self.shortcut_fc = self._shortcut(shape[0], channel_out)
        self.conv = nn.Conv2d(shape[0], channel_out, kernel_size=(3, 3), padding=1)

    def _shortcut(self, channel_in, channel_out):
        if channel_in != channel_out:
            return nn.Conv2d(channel_in, channel_out, kernel_size=(1, 1), padding=0)
        else:
            return lambda x: x

    def __call__(self, x):
        h1 = nn.functional.layer_norm(x, x.shape[1:]).view(-1, x.shape[1], x.shape[2]*x.shape[3])
        h2, _ = self.mha(h1,h1,h1)
        h3 = self.shortcut_mha(x) + h2.view(-1, x.shape[1], x.shape[2], x.shape[3])
        h4 = nn.functional.layer_norm(h3, h3.shape[1:])
        h5 = self.fc(h4.view(-1, x.shape[1]*x.shape[2]*x.shape[3]))
        h6 = self.shortcut_fc(h3) + h5.view(-1, self.channel_out, x.shape[2], x.shape[3])
        #h5 = self.conv(h4)
        #h6 = self.shortcut_fc(h3) + h5

        return h6

class TransAE3DAS2D(nn.Module):
    def __init__(self, initialW=torch.nn.init.xavier_uniform_, nmode=2, use_pressure=False):
        super().__init__()
        self.nmode = nmode
        if use_pressure:
            cn = 4
        else:
            cn = 3
        # Encoder
        self.conv_e1 = nn.Conv2d(cn*24, 1, 3, 1, 1)
        #self.tfblock_e1 = TransBlock((cn*24, 384, 192), 1)
        self.tfblock_e1 = TransBlock((1, 384, 192), 1)
        self.tfblock_e2 = TransBlock((1, 192, 96), 1)
        self.tfblock_e3 = TransBlock((1, 96, 48), 1)
        self.tfblock_e4 = TransBlock((1, 48, 24), 1)
        self.tfblock_e5 = TransBlock((1, 24, 12), 1)
        self.tfblock_e6 = TransBlock((1, 12, 6), 1)
        self.fc_e1 = nn.Linear(6*3*1, nmode)
        # Decoder
        self.fc_d1 = nn.Linear(nmode, 6*3*1)
        self.tfblock_d1 = TransBlock((1, 12, 6), 1)
        self.tfblock_d2 = TransBlock((1, 24, 12), 1)
        self.tfblock_d3 = TransBlock((1, 48, 24), 1)
        self.tfblock_d4 = TransBlock((1, 96, 48), 1)
        self.tfblock_d5 = TransBlock((1, 192, 96), 1)
        self.conv_d1 = nn.Conv2d(1, cn*24, 3, 1, 1)

        initialW(self.conv_e1.weight)
        initialW(self.fc_e1.weight)
        nn.init.zeros_(self.conv_e1.bias)
        nn.init.zeros_(self.fc_e1.bias)


        initialW(self.fc_d1.weight)
        nn.init.zeros_(self.fc_d1.bias)
        initialW(self.conv_d1.weight)
        nn.init.zeros_(self.conv_d1.bias)

    def __call__(self, x):
        # Encoder
        #he1 = F.max_pool2d(torch.tanh(self.conv_e1(x)), 2, 2)
        he0 = torch.relu(self.conv_e1(x))
        he1 = F.max_pool2d(torch.relu(self.tfblock_e1(he0)), 2, 2)
        he2 = F.max_pool2d(torch.relu(self.tfblock_e2(he1)), 2, 2)
        he3 = F.max_pool2d(torch.relu(self.tfblock_e3(he2)), 2, 2)
        he4 = F.max_pool2d(torch.relu(self.tfblock_e4(he3)), 2, 2)
        he5 = F.max_pool2d(torch.relu(self.tfblock_e5(he4)), 2, 2)
        he6 = F.max_pool2d(torch.relu(self.tfblock_e6(he5)), 2, 2)
        he7 = he6.view(-1,6*3*1)
        he8 = torch.relu(self.fc_e1(he7))

        # Decoder
        hd0 = he8.view(-1,self.nmode)
        hd1 = F.interpolate(torch.relu(self.fc_d1(hd0)).view(-1, 1, 6, 3), size=he5.shape[2:])
        hd2 = F.interpolate(torch.relu(self.tfblock_d1(hd1)), size=he4.shape[2:])
        hd3 = F.interpolate(torch.relu(self.tfblock_d2(hd2)), size=he3.shape[2:])
        hd4 = F.interpolate(torch.relu(self.tfblock_d3(hd3)), size=he2.shape[2:])
        hd5 = F.interpolate(torch.relu(self.tfblock_d4(hd4)), size=he1.shape[2:])
        hd6 = F.interpolate(torch.relu(self.tfblock_d5(hd5)), size=x.shape[2:])
        hd7 = self.conv_d1(hd6)

        return hd7

    def loss(self, x, y):
        tmp = self(x)
        logger.debug('Calculating loss ...')
        return F.mse_loss(tmp, y)

if __name__ == '__main__':
    logging.basicConfig(filename='../log/network', filemode='w', level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    model = MDCNNAE()
    output = model(torch.ones(1, 2, 384, 192))
    print(output.shape)
    # loss = model.loss(torch.ones(1, 2, 384, 192), output)
    # print(loss)
