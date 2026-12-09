# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import torch

from megatron.core.transformer.dspark import (
    DSparkConfig,
    DSparkDrafter,
    dspark_optimizer_step,
    dspark_replay_loss,
)


def _drafter():
    return DSparkDrafter(DSparkConfig(17, 16, 24, 32, 2, 4, 2, 4, 4, 3, 16))


def test_dspark_replay_isolates_blocks_and_target_gradients():
    torch.manual_seed(8)
    model = _drafter()
    tokens = torch.randint(0, 16, (2, 8))
    states = torch.randn(2, 8, 24, requires_grad=True)
    logits = torch.randn(2, 8, 17, requires_grad=True)
    anchors = torch.tensor([[0, 2], [1, 3]])
    ends = torch.tensor([4, 8])
    lengths = torch.tensor([8, 8])

    before = model(tokens, states, anchors)
    updated_context = states.detach().clone()
    updated_context[0, 2:] *= 200
    torch.testing.assert_close(before, model(tokens, updated_context, anchors))
    torch.testing.assert_close(before[:1], model(tokens, states, anchors[:1]))

    loss = dspark_replay_loss(
        model, tokens, states, logits, anchors, lengths, block_ends=ends
    )
    assert loss.token_count.item() == 4
    assert loss.full_width_anchors.item() == 1
    loss.loss.backward()
    assert states.grad is None
    assert logits.grad is None
    assert model.markov_head.markov_w2.weight.grad is not None
    assert model.confidence_head.weight.grad is not None


def test_dspark_can_fit_real_anchor_positions_with_fixed_teacher():
    torch.manual_seed(12)
    model = _drafter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    tokens = torch.randint(0, 16, (2, 8))
    states = torch.randn(2, 8, 24)
    anchors = torch.tensor([[0, 2], [1, 3]])
    lengths = torch.tensor([8, 8])
    ends = torch.tensor([6, 7])
    labels = torch.tensor([[1, 0, -1], [1, 1, 1]])
    logits = torch.randn(2, 8, 17) * 0.1
    logits[0, 2:5, 3] = 10
    logits[1, 3:6, 5] = 10
    initial = dspark_replay_loss(model, tokens, states, logits, anchors, lengths)

    for _ in range(20):
        _, norm = dspark_optimizer_step(
            model, optimizer, tokens, states, logits, anchors, lengths, labels, ends
        )
        assert norm.isfinite()

    final = dspark_replay_loss(model, tokens, states, logits, anchors, lengths, block_ends=ends)
    assert final.distill_loss < initial.distill_loss * 0.15
    assert final.top1_correct == final.token_count
    assert final.greedy_prefix_tokens.item() == 6
    assert final.full_width_anchors.item() == 2
