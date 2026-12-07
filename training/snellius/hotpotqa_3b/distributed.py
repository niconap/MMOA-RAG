"""Explicit synchronous data parallelism; one SUM gradient reduction per update.
Local losses are divided by GLOBAL example count before backward. Do NOT
also divide gradients by world size. Uneven local batches are supported.
"""
from datetime import timedelta
import hashlib
import os
import socket
import torch
import torch.distributed as dist


def setup(cpu=False):
    local = int(os.environ['LOCAL_RANK'])
    if not cpu:
        torch.cuda.set_device(local)
    dist.init_process_group('gloo' if cpu else 'nccl', timeout=timedelta(minutes=20))
    # CPU objects (query strings, metrics, RNG state) never travel as CUDA tensors.
    group = dist.new_group(backend='gloo', timeout=timedelta(minutes=20)) if not cpu else dist.group.WORLD
    return group


def gather(value, group):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value, group=group)
    return result


def root_call(fn, group):
    result = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = {'ok': True, 'value': fn()}
        except Exception as exc:
            result[0] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
    dist.broadcast_object_list(result, src=0, group=group)
    if not result[0]['ok']:
        raise RuntimeError(result[0]['error'])
    return result[0]['value']


def reduce_gradients(parameters):
    # LoRA/value gradients are small; one flat FP32 buffer avoids many collectives.
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().reshape(-1)
                      for p in parameters])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    if not torch.isfinite(flat).all():
        raise RuntimeError('Non-finite globally reduced gradients')
    cursor = 0
    for p in parameters:
        p.grad = flat[cursor:cursor+p.numel()].view_as(p).to(p.dtype).clone()
        cursor += p.numel()


def digest(parameters):
    h = hashlib.sha256()
    for p in parameters:
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def assert_synced(parameters, group):
    values = gather(digest(parameters), group)
    if len(set(values)) != 1:
        raise RuntimeError('Trainable parameters diverged across workers')
    return values[0]


def topology(group, expected_world=4, expected_nodes=1):
    rank, world = dist.get_rank(), dist.get_world_size()
    records = gather({'rank': rank, 'host': socket.gethostname(),
                      'local_rank': int(os.environ['LOCAL_RANK']),
                      'gpu': torch.cuda.get_device_name()}, group)
    hosts = {x['host'] for x in records}
    if world != expected_world or len(hosts) != expected_nodes:
        raise ValueError(f'Expected {expected_world} GPUs on {expected_nodes} nodes, got {records}')
    if len({(x['host'], x['local_rank']) for x in records}) != world:
        raise ValueError('Duplicate GPU assignments')
    if any(sum(x['host'] == h for x in records) != 4 for h in hosts):
        raise ValueError('Expected four GPU workers per node')
    value = torch.tensor(float(rank + 1), device='cuda')
    dist.all_reduce(value)
    if value.item() != world * (world + 1) / 2:
        raise RuntimeError('Cross-node NCCL reduction failed')
    return records
