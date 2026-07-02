# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

export PREFIX=$HOME/pytorch/PyTorch-1.5.0
export LD_LIBRARY_PATH=${PREFIX}/lib:${LD_LIBRARY_PATH}
export PATH=${PREFIX}/bin:${PATH}
export OMP_NUM_THREADS=12
export XOS_MMM_L_HPAGE_TYPE=none
export OMPI_MCA_plm_ple_memory_allocation_policy=localalloc
export PLE_MPI_STD_EMPTYFILE=off
export LD_PRELOAD=/usr/lib/FJSVtcs/ple/lib64/libpmix.so:${PREFIX}/lib/libtcmalloc.so

ulimit -s 8092
