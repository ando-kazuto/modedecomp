# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

import os, sys; sys.path.append('../src/common')
from ctypes import CDLL, POINTER, c_int, c_float, byref, c_char_p
from numpy.ctypeslib import ndpointer

_libdir = os.path.dirname(__file__)

_libc = CDLL(os.path.join(_libdir, "../../lib/libfapp.so"))
_libc.fapp_sta.restype = None
_libc.fapp_sta.argtypes = [c_char_p, c_int, c_int]
_libc.fapp_end.restype = None
_libc.fapp_end.argtypes = [c_char_p, c_int, c_int]

def fapp_sta(name, number, level):
    _libc.fapp_sta(name, number, level)

def fapp_end(name, number, level):
    _libc.fapp_end(name, number, level)

