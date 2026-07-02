#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""

"""

import toml

class Parameter:
    def __init__(self, fpath):

        with open(fpath) as f:
            dict_param = toml.load(f)
        
        if 'loglevel' in dict_param['param']:
            self.loglevel = dict_param['param']['loglevel']
        else:
            self.loglevel = 'INFO'

        try:
            self.logfilename = dict_param['param']['logfilename']
        except KeyError:
            self.logfilename = 'log'

        if 'halosize' in dict_param['param']:
            self.halosize = dict_param['param']['halosize']
        else:
            self.halosize = 2

        if 'gridfile' in dict_param['param']:
            self.gridfile = dict_param['param']['gridfile']
        else:
            self.gridfile = "../grid/grid3D_0.026.dat"
        
        if 'scale_min' in dict_param['param']:
            self.scale_min = dict_param['param']['scale_min']
        else:
            self.scale_min = -2.0

        if 'scale_max' in dict_param['param']:
            self.scale_max = dict_param['param']['scale_max']
        else:
            self.scale_max = 2.0
        
        if 'vname' in dict_param['param']:
            self.vname = dict_param['param']['vname']
        else:
            self.vname = ['u', 'v', 'w']
        
        if 'step_sta' in dict_param['param']:
            self.step_sta = dict_param['param']['step_sta'] # Start time step
        else:
            self.step_sta = 30050 # Start time step

        if 'step_end' in dict_param['param']:
            self.step_end = dict_param['param']['step_end'] # End time step
        else:
            self.step_end = 530050 # End time step

        if 'step_spc' in dict_param['param']:
            self.step_spc = dict_param['param']['step_spc'] # Output interval of time step
        else:
            self.step_spc = 5 # Output interval of time step
        
        if 'steps' in dict_param['param']:
            self.steps = dict_param['param']['steps']
        else:
            self.steps = []

        if 'ndim' in dict_param['param']:
            self.ndim = dict_param['param']['ndim']
        else:
            self.ndim = 3
        
        if 'nepoch' in dict_param['param']:
            self.nepoch = dict_param['param']['nepoch']
        else:
            self.nepoch = 2000

        if 'batchsize' in dict_param['param']:
            self.batchsize = dict_param['param']['batchsize']
        else:
            self.batchsize = 1000

        if 'opt_method' in dict_param['param']:
            self.opt_method = dict_param['param']['opt_method']
        else:
            self.opt_method = 'Adam'
        
        if 'restart' in dict_param['param']:
            self.restart = dict_param['param']['restart']
        else:
            self.restart = False

        if 'list_qname' in dict_param['param']:
            self.list_qname = dict_param['param']['list_qname']
        else:
            self.list_qname = ['u', 'v', 'w']

        if 'list_cb_lower' in dict_param['param']:
            self.list_cb_lower = dict_param['param']['list_cb_lower']
        else:
            self.list_cb_lower = [-0.2, -0.6, -0.6]

        if 'list_cb_upper' in dict_param['param']:
            self.list_cb_upper = dict_param['param']['list_cb_upper']
        else:
            self.list_cb_upper = [ 1.4,  0.6,  0.6]

        if 'pod_nmode_use' in dict_param['param']:
            self.pod_nmode_use = dict_param['param']['pod_nmode_use']
        else:
            self.pod_nmode_use = 2

        if 'use_pressure' in dict_param['param']:
            self.use_pressure = dict_param['param']['use_pressure']
        else:
            self.use_pressure = False

        if 'prof' in dict_param['param']:
            self.prof = dict_param['param']['prof']
        else:
            self.prof = False

        if 'device_name' in dict_param['param']:
            self.device_name = dict_param['param']['device_name']
        else:
            self.device_name = 'cpu'

        if 'precision' in dict_param['param']:
            self.precision = dict_param['param']['precision']
        else:
            self.precision = 'single'

        if 'lstm_seq_len' in dict_param['param']:
            self.lstm_seq_len = dict_param['param']['lstm_seq_len']
        else:
            self.lstm_seq_len = 5

        if 'lstm_num_layers' in dict_param['param']:
            self.lstm_num_layers = dict_param['param']['lstm_num_layers']
        else:
            self.lstm_num_layers = 1

        if 'dirpath_flowfield' in dict_param['param']:
            self.dirpath_flowfield = dict_param['param']['dirpath_flowfield']
        else:
            self.dirpath_flowfield = "../flowfield/CUBE.3D.uvw"

        if 'pod_rom_tmax' in dict_param['param']:
            self.pod_rom_tmax = dict_param['param']['pod_rom_tmax']
        else:
            self.pod_rom_tmax = 500

        if 'pod_rom_dx' in dict_param['param']:
            self.pod_rom_dx = dict_param['param']['pod_rom_dx']
        else:
            self.pod_rom_dx = 0.025

        if 'pod_rom_dy' in dict_param['param']:
            self.pod_rom_dy = dict_param['param']['pod_rom_dy']
        else:
            self.pod_rom_dy = 0.025

        if 'pod_rom_dz' in dict_param['param']:
            self.pod_rom_dz = dict_param['param']['pod_rom_dz']
        else:
            self.pod_rom_dz = 0.025

        if 'pod_rom_Re' in dict_param['param']:
            self.pod_rom_Re = dict_param['param']['pod_rom_Re']
        else:
            self.pod_rom_Re = 1000

        if 'pod_rom_dt' in dict_param['param']:
            self.pod_rom_dt = dict_param['param']['pod_rom_dt']
        else:
            self.pod_rom_dt = 0.25

        if 'dt_fom' in dict_param['param']:
            self.dt_fom = dict_param['param']['dt_fom']
        else:
            self.dt_fom = 0.005

        if 'pod_rom_time_integ' in dict_param['param']:
            self.pod_rom_time_integ = dict_param['param']['pod_rom_time_integ']
        else:
            self.pod_rom_time_integ = 'Radau'

        if 'hierarchical' in dict_param['param']:
            self.hierarchical = dict_param['param']['hierarchical']
        else:
            self.hierarchical = False

        if 'dirpath_latent' in dict_param['param']:
            self.dirpath_latent = dict_param['param']['dirpath_latent']
        else:
            self.dirpath_latent = "../results/infer_rom_lstm"

        if 'nmode_family' in dict_param['param']:
            self.nmode_family = dict_param['param']['nmode_family']
        else:
            self.nmode_family = self.pod_nmode_use

        if 'use_larc' in dict_param['param']:
            self.use_larc = dict_param['param']['use_larc']
        else:
            self.use_larc = False

        if 'na_header' in dict_param['param']:
            self.na_header = dict_param['param']['na_header']
        else:
            self.na_header = "na_nn"

        if 'add_xmean' in dict_param['param']:
            self.add_xmean = dict_param['param']['add_xmean']
        else:
            self.add_xmean = True

        if 'nmode_decomp_output' in dict_param['param']:
            self.nmode_decomp_output = dict_param['param']['nmode_decomp_output']
        else:
            self.nmode_decomp_output = 0

        if 'dirpath_cube_output' in dict_param['param']:
            self.dirpath_cube_output = dict_param['param']['dirpath_cube_output']
        else:
            self.dirpath_cube_output = "output"

        if 'block_decomp' in dict_param['param']:
            self.block_decomp = dict_param['param']['block_decomp']
        else:
            self.block_decomp = False

        if 'xmean_ndecomp' in dict_param['param']:
            self.xmean_ndecomp = dict_param['param']['xmean_ndecomp']
        else:
            self.xmean_ndecomp = 1

        if 'disable_log_out' in dict_param['param']:
            self.disable_log_out = dict_param['param']['disable_log_out']
        else:
            self.disable_log_out = False

        if 'disable_model_out' in dict_param['param']:
            self.disable_model_out = dict_param['param']['disable_model_out']
        else:
            self.disable_model_out = False

        if 'rank_mp_major' in dict_param['param']:
            self.rank_mp_major = dict_param['param']['rank_mp_major']
        else:
            self.rank_mp_major = True

        if 'disable_validation' in dict_param['param']:
            self.disable_validation = dict_param['param']['disable_validation']
        else:
            self.disable_validation = False

        if 'enable_3DAS2D' in dict_param['param']:
            self.enable_3DAS2D = dict_param['param']['enable_3DAS2D']
        else:
            self.enable_3DAS2D = True

        if 'ratio_diff' in dict_param['param']:
            self.ratio_diff = dict_param['param']['ratio_diff']
        else:
            self.ratio_diff = 0.5

        if 'max_norm' in dict_param['param']:
            self.max_norm = dict_param['param']['max_norm']
        else:
            self.max_norm = 1e+0

        if 'xsta' in dict_param['param']:
            self.xsta = dict_param['param']['xsta']
        else:
            self.xsta = 353

        if 'xend' in dict_param['param']:
            self.xend = dict_param['param']['xend']
        else:
            self.xend = 737

        if 'ysta' in dict_param['param']:
            self.ysta = dict_param['param']['ysta']
        else:
            self.ysta = 288

        if 'yend' in dict_param['param']:
            self.yend = dict_param['param']['yend']
        else:
            self.yend = 480

        if 'zsta' in dict_param['param']:
            self.zsta = dict_param['param']['zsta']
        else:
            self.zsta = 0

        if 'zend' in dict_param['param']:
            self.zend = dict_param['param']['zend']
        else:
            self.zend = 24

        if 'dirpath_model' in dict_param['param']:
            self.dirpath_model = dict_param['param']['dirpath_model']
        else:
            self.dirpath_model = "../results/train_mdcnnae"

        if 'dirpath_basis' in dict_param['param']:
            self.dirpath_basis = dict_param['param']['dirpath_basis']
        else:
            self.dirpath_basis = "../results/pod_solve"

        if 'use_vae' in dict_param['param']:
            self.use_vae = dict_param['param']['use_vae']
        else:
            self.use_vae = False

        if 'cp' in dict_param['param']:
            self.cp = dict_param['param']['cp']
        else:
            self.cp = 1

