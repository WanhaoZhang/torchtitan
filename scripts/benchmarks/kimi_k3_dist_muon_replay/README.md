# Kimi-K3 DistMuon replay

These are the manifests and replay used for [TorchTitan PR 6437](https://github.com/pytorch/torchtitan/pull/6437). `main-base-*` comes from `6866bfdddc87`, and `main-patch-*` from `029a2845fd18`. `make_manifest.py` constructs the real Kimi model on the meta device and exports DistMuon FQNs, dimensions, storage and compute placements and bucket patterns. Use `--experts 14` or `--experts 16` for the 9-layer, width-7168 workload. `--debug-recipe` uses the in-tree, 17-layer `kimi_k3_debugmodel()` defaults, including its eight routed experts.

Run the replay with torch-npu, HCCL, and this revision's `torchtitan.distributed.flex_shard` on the Python path. The recorded run used torch-npu 2.10, CANN 9.1.0-beta.3, eight ranks and one CPU thread per rank. Each rank initializes FP32 local weights and gradients with seed 42 plus the rank. Gradients stay fixed during the replay.

```sh
cd scripts/benchmarks/kimi_k3_dist_muon_replay
export OMP_NUM_THREADS=1
torchrun --standalone --nproc-per-node=8 replay.py \
  --manifest manifests/main-base-16.json --rounds 3 --warmup 4 --steps 12 \
  --label even --output results
python summarize.py results --label even
torchrun --standalone --nproc-per-node=8 replay.py \
  --manifest manifests/main-base-debug.json --patched-manifest manifests/main-patch-debug.json \
  --variants base patch --warmup 2 --steps 3 --numerics --checkpoint \
  --label debug-exact --output results
python summarize.py results --label debug-exact
```

`base` uses the original buckets, `expert` folds only the routed experts into each layer window, `dense` groups only the leading dense layer, and `both` applies both changes. `patch` consumes the bucket table exported by the actual patched recipe. Three-trial per-rank wall-time aggregates for the 14- and 16-expert cases are in [timings.txt](timings.txt). The summaries compare weights and optimizer momentum on every rank, including after checkpoint reload when requested. All reported speedups here cover the optimizer step.
