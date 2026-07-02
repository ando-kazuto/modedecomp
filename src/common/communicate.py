# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

import numpy as np
import torch
from mpi4py import MPI

def get_par_data_index_block(step_sta, step_end, step_spc, nproc, rank):
    nsteps_total = (step_end - step_sta) // step_spc
    #block_size = nsteps_total // nproc + 1 if rank < nsteps_total % nproc else nsteps_total // nproc
    block_size = nsteps_total // nproc
    step_sta_rank = step_sta + block_size * step_spc * rank + min(rank, nsteps_total % nproc) * step_spc
    step_end_rank = min(step_sta + block_size * step_spc * (rank + 1) + min(rank + 1, nsteps_total % nproc) * step_spc, step_end)
    step_spc_rank = step_spc

    return step_sta_rank, step_end_rank, step_spc_rank

def get_par_data_index_cyclic(step_sta, step_end, step_spc, nproc, rank):
    #nsteps_total = (step_end - step_sta) // step_spc
    #block_size = nsteps_total // nproc
    step_sta_rank = step_sta + step_spc * rank
    step_end_rank = min(step_end + step_spc * rank, step_end)
    step_spc_rank = step_spc * nproc

    return step_sta_rank, step_end_rank, step_spc_rank
  
def bcast_weight(comm, model):
    rank = comm.Get_rank()
    if rank == 0:
        data = model
    else:
        data = None
    data = comm.bcast(data, root=0)
    for param_encoder, param_data in zip(model.parameters(), data.parameters()):
        param_encoder.data = param_data.data

def bcast_state(comm, model):
    rank = comm.Get_rank()
    if rank == 0:
        data = model.state_dict()
    else:
        data = None
    data = comm.bcast(data, root=0)
    model.load_state_dict(data)

def allreduce_tensor_naive(comm, val):
    nproc = comm.Get_size()
    rank = comm.Get_rank()
    for jrank in range(0, nproc):
        if rank != jrank:
            data = val
            comm.send(data, dest=jrank, tag=11)
        elif rank == jrank:
            result = val.clone()
            for irank in range(0, nproc):
                if irank == rank:
                    continue
                data = comm.recv(source=irank, tag=11)
                result = torch.add(result, data)
    return result

def allreduce_tensor(comm, val):
    #sendbuf = val.data.detach().numpy()
    buf = val.data.detach().numpy()
    #recvbuf = np.empty(sendbuf.shape, dtype="float32")

    #comm.Allreduce([sendbuf, MPI.FLOAT], [recvbuf, MPI.FLOAT], MPI.SUM)
    comm.Allreduce(MPI.IN_PLACE, buf)

    #val.data = torch.from_numpy(recvbuf)
    val.data = torch.from_numpy(buf)

    return val

def allreduce_weight(comm, model):
    nproc = comm.Get_size()
    lst_weight = []
    for param in model.parameters():
        lst_weight.append(np.frombuffer(param.data.numpy(), np.float32))
    buf = np.concatenate(lst_weight)
    comm.Allreduce(MPI.IN_PLACE, buf)
    t = torch.from_numpy(buf) / nproc
    offset = 0
    for param in model.parameters():
        numel = param.data.numel()
        param.data = t[offset:offset+numel].reshape(*param.shape)
        offset += numel

def allreduce_grad(comm, model):
    nproc = comm.Get_size()
    lst_grad = []
    for param in model.parameters():
        lst_grad.append(np.frombuffer(param.grad.data.numpy(), np.float32))
    buf = np.concatenate(lst_grad)
    comm.Allreduce(MPI.IN_PLACE, buf)
    t = torch.from_numpy(buf) / nproc
    offset = 0
    for param in model.parameters():
        numel = param.data.numel()
        param.grad.data = t[offset:offset+numel].reshape(*param.shape)
        offset += numel

def scatter_tensor(comm, sdata, rdata):
    rank = comm.Get_rank()
    sbuf = sdata.data.detach().numpy()
    rbuf = rdata.data.detach().numpy()
    if rank == 0:
        sbuf = sbuf.T.copy()
    comm.Scatter(sbuf, rbuf, root=0)
    rdata.data = torch.from_numpy(rbuf)
