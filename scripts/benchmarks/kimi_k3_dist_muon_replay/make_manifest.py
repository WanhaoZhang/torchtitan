import argparse
import json
import re
from functools import partial
from pathlib import Path

import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import linear_param_shard_placements
from torchtitan.models.common.moe import MoE
from torchtitan.models.kimi_k3.flavors import kimi_k3_config, mla_config
from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--experts', type=int, default=14)
    parser.add_argument('--debug-recipe', action='store_true')
    args = parser.parse_args()
    parallelism = ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=1)
    dim = 256 if args.small else 7168
    model_config = kimi_k3_config(
        max_context_length=128,
        dim=dim,
        vocab_size=256 if args.small else 163840,
        num_layers=9,
        full_attention_layers={3, 7, 8},
        full_attention_config_factory=partial(mla_config, attn_backend='varlen'),
        attn_res_block_size=12,
        num_heads=8 if args.small else 96,
        q_lora_rank=64 if args.small else 1536,
        kv_lora_rank=32 if args.small else 512,
        qk_nope_head_dim=32 if args.small else 128,
        qk_rope_head_dim=16 if args.small else 64,
        v_head_dim=32 if args.small else 128,
        kda_head_dim=128,
        conv_kernel_size=4,
        dense_hidden_dim=1024 if args.small else 33792,
        latent_dim=128 if args.small else 3584,
        expert_hidden_dim=128 if args.small else 3072,
        num_experts=args.experts,
        top_k=4,
        num_shared_experts=2,
        vision_encoder=None,
        parallelism=parallelism,
    )
    if args.debug_recipe:
        from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel

        config = kimi_k3_debugmodel()
        model_config = config.model
        muon = config.optim.optimizer.optimizers[0]
    else:
        muon = dist_muon_optimizer(
            model_config, muon_lr=8e-4, adamw_lr=8e-4, parallelism=parallelism
        ).optimizers[0]
    with torch.device('meta'):
        model = model_config.build()
    storage = linear_param_shard_placements(model)
    for module in model.modules():
        if isinstance(module, MoE):
            assert module.num_experts >= parallelism.data_parallel_shard_degree
            storage.update(dict.fromkeys(module.routed_experts.parameters(), torch.distributed.tensor.Shard(0)))
    params = []
    for name, param in model.named_parameters():
        if not re.search(muon.pattern, name):
            continue
        placement = muon.compute_sharding_by_fqn[name].shardings_by_mesh_axis['dp_shard']
        params.append({
            'name': name,
            'shape': list(param.shape),
            'kind': type(placement).__name__,
            'block_sizes': getattr(placement, 'block_sizes', ()),
            'compute_dim': getattr(placement, 'dim', None),
            'storage_dim': storage[param].dim if param in storage else 0,
        })
    args.out.write_text(json.dumps({
        'parameters': params,
        'buckets': [dict(name=b.name, patterns=b.patterns) for b in muon.bucket_configs],
        'config': dict(lr=muon.lr, weight_decay=muon.weight_decay, adjust_lr_fn=muon.adjust_lr_fn),
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
