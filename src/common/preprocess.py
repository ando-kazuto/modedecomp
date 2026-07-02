#! /usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""

"""

import logging

import numpy as np

import toml

from parameter import Parameter

logger = logging.getLogger(__name__)

def preprocess(param):
    set_params(param)

def set_params(param):
    flag_cube = False
    flag_cell = False
    lst_gridfile = []
    with open(param.gridfile) as f:
        for i, line in enumerate(f):
            if i == 2:
                param.ncubes = int(line.split()[0])
                continue
            if 'size_&_left-corner_location (x,y,z) of cube(i) >>' in line:
                flag_cube = True
                continue
            if 'Cube_neighboring_information >>' in line:
                flag_cube = False
            if '#_of_cells on a cube_edge >>' in line:
                flag_cell = True
                continue
            if '#_of_wall_cubes' in line:
                flag_cell = False
            if flag_cube:
                items = line.split()
                if len(items) == 4:
                    lst_gridfile.append([round(float(items[0]), 5), round(float(items[1]), 5), round(float(items[2]), 5), round(float(items[3]), 5)])
                elif len(items) == 6:
                    lst_gridfile.append([round(float(items[0]), 5), round(float(items[1]), 5), round(float(items[2]), 5), round(float(items[3]), 5), round(float(items[4]), 5), round(float(items[5]), 5)])
            if flag_cell:
                items = line.split()
                if len(items) == 1:
                    param.xsize = int(items[0])
                    param.ysize = int(items[0])
                    param.zsize = int(items[0])
                elif len(items) == 3:
                    param.xsize = int(items[0])
                    param.ysize = int(items[1])
                    param.zsize = int(items[2])
    param.na_gridfile = np.array(lst_gridfile)

    param.lst_min = param.na_gridfile.min(axis=0)
    param.lst_max = param.na_gridfile.max(axis=0)
    param.lst_argmin = param.na_gridfile.argmin(axis=0)
    param.lst_argmax = param.na_gridfile.argmax(axis=0)
    if param.na_gridfile.shape[1] == 4:
        param.xmin = param.lst_min[1]
        param.xmax = param.lst_max[1] + param.na_gridfile[param.lst_argmax[1], 0]
        param.ymin = param.lst_min[2]
        param.ymax = param.lst_max[2] + param.na_gridfile[param.lst_argmax[2], 0]
        param.zmin = param.lst_min[3]
        param.zmax = param.lst_max[3] + param.na_gridfile[param.lst_argmax[3], 0]
        param.cube_size_min_x = param.lst_min[0]
        param.cube_size_min_y = param.lst_min[0]
        param.cube_size_min_z = param.lst_min[0]
    elif param.na_gridfile.shape[1] == 6:
        param.xmin = param.lst_min[3]
        param.xmax = param.lst_max[3] + param.na_gridfile[param.lst_argmax[3], 0]
        param.ymin = param.lst_min[4]
        param.ymax = param.lst_max[4] + param.na_gridfile[param.lst_argmax[4], 1]
        param.zmin = param.lst_min[5]
        param.zmax = param.lst_max[5] + param.na_gridfile[param.lst_argmax[5], 2]
        param.cube_size_min_x = param.lst_min[0]
        param.cube_size_min_y = param.lst_min[1]
        param.cube_size_min_z = param.lst_min[2]
    param.dx_min = param.cube_size_min_x / param.xsize
    param.dy_min = param.cube_size_min_y / param.ysize
    param.dz_min = param.cube_size_min_z / param.zsize
    param.ncellsx = int((param.xmax - param.xmin) / param.dx_min)
    param.ncellsy = int((param.ymax - param.ymin) / param.dy_min)
    param.ncellsz = int((param.zmax - param.zmin) / param.dz_min)
    param.ncellsx_wh = int(param.ncellsx * (param.xsize + 2 * param.halosize) / param.xsize)
    param.ncellsy_wh = int(param.ncellsy * (param.ysize + 2 * param.halosize) / param.ysize)
    param.ncellsz_wh = int(param.ncellsz * (param.zsize + 2 * param.halosize) / param.zsize)
    param.nsteps = int((param.step_end - param.step_sta) / param.step_spc)
    param.xsize_wh = param.xsize + 2 * param.halosize
    param.ysize_wh = param.ysize + 2 * param.halosize
    param.zsize_wh = param.zsize + 2 * param.halosize
    
    logger.debug('xmin = {0} xmax = {1}'.format(param.xmin, param.xmax))
    logger.debug('ymin = {0} ymax = {1}'.format(param.ymin, param.ymax))
    logger.debug('zmin = {0} zmax = {1}'.format(param.zmin, param.zmax))
    logger.debug('dx_min = {0} ncellsx = {1}'.format(param.dx_min, param.ncellsx))
    logger.debug('dy_min = {0} ncellsy = {1}'.format(param.dy_min, param.ncellsy))
    logger.debug('dz_min = {0} ncellsz = {1}'.format(param.dz_min, param.ncellsz))
    logger.debug('ncellsx = {0} ncellsx_wh = {1}'.format(param.ncellsx, param.ncellsx_wh))
    logger.debug('ncellsy = {0} ncellsy_wh = {1}'.format(param.ncellsy, param.ncellsy_wh))
    logger.debug('ncellsz = {0} ncellsz_wh = {1}'.format(param.ncellsz, param.ncellsz_wh))
    logger.debug('nsteps = {0}'.format(param.nsteps))
    logger.debug('xsize_wh = {0}'.format(param.xsize_wh))
    logger.debug('ysize_wh = {0}'.format(param.ysize_wh))
    logger.debug('zsize_wh = {0}'.format(param.zsize_wh))
