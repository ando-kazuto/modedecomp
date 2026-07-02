# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""
Wrapper for logging module
"""

import os
import logging

class Logger:

    def __init__(self, dirpath_log, param, rank):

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
        
        # Create file_handler
        file_handler = logging.FileHandler(filename=os.path.join(dirpath_log, 'log.{0:06d}'.format(rank)), mode='w')
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)8s %(message)s"))
        
        # Create stream_handler
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.INFO)
        stream_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)8s %(message)s"))
        
        lst_handler = [file_handler]
        if rank == 0:
            lst_handler.append(stream_handler)
        logging.basicConfig(handlers=lst_handler, level=level_)
        self.logger = logging.getLogger(__name__)
