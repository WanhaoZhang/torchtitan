import argparse
import fnmatch
import gc
import hashlib
import io
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


def contiguous_stride(shape):
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


def choose_buckets(original, variant, bucket_config):
    buckets = [(bucket['name'], tuple(bucket['patterns'])) for bucket in original]
    if variant in ('dense', 'both'):
        first, second = buckets[:2]
        buckets[:2] = [('layers.0-1-2', first[1] + second[1])]
        if len(buckets) > 1 and buckets[1][0] == 'layers.1-2.routed-experts':
            buckets[1] = ('layers.0-1-2.routed-experts', buckets[1][1])
    if variant in ('expert', 'both'):
        merged = []
        for name, patterns in buckets:
            if name.endswith('.routed-experts'):
                previous_name, previous_patterns = merged.pop()
                assert previous_name + '.routed-experts' == name
                merged.append((previous_name, previous_patterns + patterns))
            else:
                merged.append((name, patterns))
        buckets = merged
    return [bucket_config(name=name, patterns=patterns) for name, patterns in buckets]


def make_inputs(manifest, mesh, device, *, for_step=True):
    from torchtitan.distributed.flex_shard import BlockShard, ComputeLayout, Owned

    rank = dist.get_rank()
    torch.manual_seed(42 + rank)
    params = []
    names = []
    layouts = {}
    for spec in manifest['parameters']:
        name = spec['name']
        shape = tuple(spec['shape'])
        storage = (Shard(spec['storage_dim']),)
        local_shape, _ = compute_local_shape_and_global_offset(shape, mesh, storage)
        dtensor_args = dict(shape=torch.Size(shape), stride=contiguous_stride(shape))
        def wrap(local):
            return DTensor.from_local(local, mesh, storage, **dtensor_args)

        if for_step:
            weight = torch.randn(local_shape, device=device, dtype=torch.float32)
            weight.mul_(0.02)
            param = torch.nn.Parameter(wrap(weight))
            gradient = torch.randn(local_shape, device=device, dtype=torch.float32)
            gradient.mul_(0.02)
            param.grad = wrap(gradient)
        else:
            param = torch.nn.Parameter(wrap(torch.empty(local_shape, device=device)))
        params.append(param)
        names.append(name)
        placement = {
            'Owned': lambda: Owned(),
            'Shard': lambda: Shard(spec['compute_dim']),
            'BlockShard': lambda: BlockShard(spec['compute_dim'], tuple(spec['block_sizes'])),
        }[spec['kind']]()
        layouts[name] = ComputeLayout(
            shardings_by_mesh_axis={'dp_shard': placement}, compute_dtype=torch.bfloat16
        )
    return params, names, layouts


def describe_plan(optimizer, buckets):
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _LocalBucketPlan
    from torchtitan.distributed.flex_shard.dist_muon import _estimate_muon_compute_cost

    rank = dist.get_rank()
    data = {}
    for config, plan in zip(buckets, optimizer._bucket_plans, strict=True):
        if isinstance(plan, _LocalBucketPlan):
            local, remote = plan.items, ()
            sent_bytes, exchange_bytes, compute_receive_bytes = 0, 0, 0
        else:
            local, remote = plan.unredistributed_items, plan.redistributed_items
            forward = plan.storage_to_compute_schedule
            backward = plan.compute_to_storage_schedule
            position = forward.participants.index(rank)
            sent_bytes = 2 * sum(
                schedule.input_buffer_numel - schedule.input_split_sizes[position]
                for schedule in (forward, backward)
            )
            exchange_bytes = 2 * (
                max(forward.input_buffer_numel, backward.output_buffer_numel)
                + max(forward.output_buffer_numel, backward.input_buffer_numel)
            )
            compute_receive_bytes = 2 * forward.output_buffer_numel
        ordered = local + remote
        assert all(any(fnmatch.fnmatchcase(item.fqn, p) for p in config.patterns) for item in ordered)
        cost = {
            item.fqn: sum(
                _estimate_muon_compute_cost(view.shape, optimizer.param_groups[item.group_index]['ns_steps'])
                for view in optimizer._matrix_views_by_fqn[item.fqn]
            )
            for item in ordered
        }
        data[config.name] = dict(
            local=[item.fqn for item in local], redistributed=[item.fqn for item in remote],
            ns_cost=cost, remote_bytes_sent=sent_bytes, exchange_buffer_bytes=exchange_bytes,
            compute_receive_bytes=compute_receive_bytes,
        )
    return data


def numeric_digest(optimizer, params, names):
    values = {}
    for name, param in zip(names, params, strict=True):
        parts = {}
        for label, tensor in (
            ('weight', param), ('momentum', optimizer.state[param]['momentum_buffer']),
        ):
            local = tensor.to_local().detach().contiguous().cpu()
            assert torch.isfinite(local).all(), name
            parts[label] = hashlib.sha256(local.numpy().tobytes()).hexdigest()
        values[name] = parts
    return values


def instrument(optimizer, synchronize, event_type, step):
    import torchtitan.distributed.flex_shard.dist_muon as muon_module
    import torchtitan.distributed.flex_shard._optimizer_reshard_runtime as runtime_module

    current_parameter = None
    compute = optimizer._compute_update
    ns = muon_module._zeropower_via_newtonschulz
    collective = runtime_module._execute_packed_all_to_all
    events = []

    def record(kind, name, fn, args, kwargs):
        begin, end = event_type(enable_timing=True), event_type(enable_timing=True)
        begin.record()
        result = fn(*args, **kwargs)
        end.record()
        events.append((kind, name, begin, end))
        return result

    def track_compute(item, tensor):
        nonlocal current_parameter
        current_parameter = item.fqn
        return compute(item, tensor)

    def track_ns(*args, **kwargs):
        return record('ns', current_parameter, ns, args, kwargs)

    def track_collective(*args, **kwargs):
        return record('collective', None, collective, args, kwargs)

    optimizer._compute_update = track_compute
    muon_module._zeropower_via_newtonschulz = track_ns
    runtime_module._execute_packed_all_to_all = track_collective
    try:
        origin = event_type(enable_timing=True)
        origin.record()
        synchronize()
        step()
        synchronize()
    finally:
        del optimizer._compute_update
        muon_module._zeropower_via_newtonschulz = ns
        runtime_module._execute_packed_all_to_all = collective
    return [dict(kind=kind, name=name, start_ms=origin.elapsed_time(begin), duration_ms=begin.elapsed_time(end))
            for kind, name, begin, end in events]


def run_trial(args, variant, trial, manifest, mesh, device, device_api):
    from torchtitan.distributed.flex_shard import BucketConfig, DistMuon

    params, names, layouts = make_inputs(manifest, mesh, device)
    buckets = choose_buckets(manifest['buckets'], variant, BucketConfig)
    def build_optimizer():
        return DistMuon(
            [dict(params=params, param_names=names)],
            compute_sharding_by_fqn=layouts,
            bucket_configs=buckets,
            **manifest['config'],
        )

    optimizer = build_optimizer()
    plan = describe_plan(optimizer, buckets)
    rank = dist.get_rank()
    if rank == 0:
        print(f'trial {trial} variant {variant}: {len(plan)} buckets, {len(params)} parameters', flush=True)
    synchronize = device_api.synchronize
    for i in range(args.warmup):
        optimizer.step()
        synchronize()
        if i == 0 and rank == 0:
            print(f'trial {trial} variant {variant}: first step passed', flush=True)
    device_api.reset_peak_memory_stats()
    times = []
    for _ in range(args.steps):
        dist.barrier()
        synchronize()
        start = time.perf_counter()
        optimizer.step()
        synchronize()
        times.append((time.perf_counter() - start) * 1000)
    peak = device_api.max_memory_allocated()
    result = dict(trial=trial, variant=variant, rank=rank, time_ms=times, peak_bytes=peak, plan=plan)
    if args.numerics:
        result['digests'] = numeric_digest(optimizer, params, names)
    if args.checkpoint:
        checkpoint = io.BytesIO()
        torch.save(optimizer.state_dict(), checkpoint)
        checkpoint.seek(0)
        optimizer = build_optimizer()
        optimizer.load_state_dict(torch.load(checkpoint, weights_only=False))
        del checkpoint
        assert result['digests'] == numeric_digest(optimizer, params, names)
        optimizer.step()
        synchronize()
        result['digests_after_resume'] = numeric_digest(optimizer, params, names)
    if args.events:
        dist.barrier()
        synchronize()
        result['events'] = instrument(optimizer, synchronize, device_api.Event, optimizer.step)
    output = args.output / f'{args.label}-{trial}-{variant}-rank{rank}.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    if rank == 0:
        print(f'{output.name}: median rank-0 time {statistics.median(times):.3f}ms', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--patched-manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--variants', nargs='+', default=['base', 'expert', 'dense', 'both'])
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--numerics', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--events', action='store_true')
    args = parser.parse_args()
    assert args.steps > 0 and args.warmup > 0 and args.rounds > 0
    assert not args.checkpoint or args.numerics
    import torch_npu

    rank = int(os.environ['LOCAL_RANK'])
    device_api = torch.npu
    device_api.set_device(rank)
    device = torch.device('npu', rank)
    dist.init_process_group('hccl')
    try:
        size = dist.get_world_size()
        assert size == 8
        mesh = init_device_mesh('npu', (size,), mesh_dim_names=('dp_shard',))
        manifest = json.loads(args.manifest.read_text())
        patched_manifest = None
        if args.patched_manifest:
            patched_manifest = json.loads(args.patched_manifest.read_text())
            assert manifest['parameters'] == patched_manifest['parameters']
            assert manifest['config'] == patched_manifest['config']
        args.output.mkdir(exist_ok=True, parents=True)
        for trial in range(args.rounds):
            order = args.variants if trial % 2 == 0 else args.variants[::-1]
            for variant in order:
                inputs = patched_manifest if variant == 'patch' else manifest
                assert inputs is not None
                run_trial(args, variant, trial, inputs, mesh, device, device_api)
                device_api.synchronize()
                gc.collect()
                device_api.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
