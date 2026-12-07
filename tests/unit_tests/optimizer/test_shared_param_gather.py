# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer


def build_chain(deduplicate):
    config = SimpleNamespace(
        bf16=True,
        deduplicate_param_gather=deduplicate,
        embedding_min_norm=None,
        overlap_param_gather_with_optimizer_step=False,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        timers=None,
        use_precision_aware_optimizer_no_fp8_or_ds_fp8=True,
    )
    ddp = SimpleNamespace(
        use_megatron_fsdp=False,
        overlap_param_gather=False,
        fp8_param_gather=False,
        fp4_param_gather=False,
        reuse_grad_buf_for_mxfp8_param_ag=False,
    )
    # Nonzero storage offset, padding inside the bucket and a redirected serving weight.
    buffer = torch.arange(18, dtype=torch.bfloat16)[2:14]
    dense = torch.nn.Parameter(buffer[:4].view(2, 2))
    expert = torch.nn.Parameter(buffer[8:12].clone())
    expert_shard = torch.nn.Parameter(buffer[8:12])
    bucket = SimpleNamespace(
        params=[dense, expert],
        params_list=[dense, expert],
        param_data=buffer,
        param_to_index={dense: (0, 4), expert: (8, 12)},
    )
    group = SimpleNamespace(buckets=[bucket], ddp_config=ddp)
    snapshots = []

    def gather(group, force_sync):
        _ParamAndGradBucketGroup._post_param_sync(group)
        snapshots.append((dense.clone(), expert.clone()))

    chunk = SimpleNamespace(
        bucket_groups=[group],
        expert_parallel_bucket_groups=[],
        _start_bucket_group_param_sync=gather,
    )
    children = []
    for shard in (torch.nn.Parameter(buffer[:4].view_as(dense)), expert_shard):
        child = DistributedOptimizer.__new__(DistributedOptimizer)
        child.config, child.ddp_config, child.model_chunks = config, ddp, [chunk]
        child.is_stub_optimizer = False
        child.optimizer = torch.optim.Adam([shard], lr=0.125)
        shard.grad = torch.ones_like(shard)
        children.append(child)
    return ChainedOptimizer(children), snapshots, dense, expert


def test_shared_param_gather_publishes_both_adam_updates():
    baseline, previous, _, _ = build_chain(False)
    candidate, current, dense, expert = build_chain(True)
    for step in (1, 2):
        assert baseline.step_with_ready_grads() and candidate.step_with_ready_grads()
        assert (len(previous), len(current)) == (2 * step, step)
        for expected, actual in zip(previous[-1], current[-1]):
            assert torch.equal(expected, actual)
        # Move a previously aliased parameter between steps, as inference packing can do.
        if step == 1:
            dense.data = torch.full_like(dense, -1)
            expert.data = torch.full_like(expert, -1)


def test_failed_shared_step_restores_sync(monkeypatch):
    chain, snapshots, _, _ = build_chain(True)

    def fail():
        raise RuntimeError("injected optimizer failure")

    monkeypatch.setattr(chain.chained_optimizers[1].optimizer, "step", fail)
    with pytest.raises(RuntimeError, match="injected"):
        chain.step_with_ready_grads()
    assert snapshots == []
    assert all(not child._defer_param_sync for child in chain.chained_optimizers)


@pytest.mark.parametrize(
    "mode", ["use_megatron_fsdp", "overlap_param_gather", "fp8_param_gather", "fp4_param_gather"]
)
def test_specialized_gather_keeps_its_own_schedule(mode):
    chain, _, _, _ = build_chain(True)
    setattr(chain.chained_optimizers[0].ddp_config, mode, True)
    assert not chain._should_defer_param_sync()
