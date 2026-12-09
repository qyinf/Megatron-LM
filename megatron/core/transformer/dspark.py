# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DSpARK block drafting and rollout-anchor objectives."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class DSparkConfig:
    vocab_size: int
    hidden_size: int
    target_hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    markov_rank: int
    width: int
    mask_token_id: int
    rope_theta: float = 1_000_000
    rms_eps: float = 1e-6

    def __post_init__(self):
        if not (
            1 <= self.width
            and 1 <= self.num_layers
            and 0 <= self.mask_token_id < self.vocab_size
            and self.num_kv_heads >= 1
            and self.num_heads >= 1
            and self.num_heads % self.num_kv_heads == 0
            and self.head_dim >= 2
            and self.head_dim % 2 == 0
            and self.markov_rank > 0
        ):
            raise ValueError("Invalid DSpARK block geometry.")


def _rope(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    width = x.size(-1)
    inv_freq = theta ** (-torch.arange(0, width, 2, device=x.device).float() / width)
    angles = (positions.float()[..., None] * inv_freq)[..., None, :]
    first, second = x.float().chunk(2, dim=-1)
    return torch.cat(
        (
            first * angles.cos() - second * angles.sin(),
            second * angles.cos() + first * angles.sin(),
        ),
        dim=-1,
    ).to(x.dtype)


class _DSparkAttention(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.config = config
        q_width = config.num_heads * config.head_dim
        kv_width = config.num_kv_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, config.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim, eps=config.rms_eps)
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.rms_eps)

    def forward(self, x, context, owners, block_positions, context_positions, attention_mask):
        cfg = self.config
        query = self.q_norm(self.q_proj(x).unflatten(-1, (cfg.num_heads, cfg.head_dim)))
        query = _rope(query, block_positions, cfg.rope_theta).transpose(1, 2)
        block_key = self.k_norm(self.k_proj(x).unflatten(-1, (cfg.num_kv_heads, cfg.head_dim)))
        ctx_key = self.k_norm(self.k_proj(context).unflatten(-1, (cfg.num_kv_heads, cfg.head_dim)))
        block_key = _rope(block_key, block_positions, cfg.rope_theta)
        ctx_key = _rope(ctx_key, context_positions, cfg.rope_theta).index_select(0, owners)
        key = torch.cat((ctx_key, block_key), dim=1).transpose(1, 2)
        value = torch.cat((self.v_proj(context).index_select(0, owners), self.v_proj(x)), dim=1)
        value = value.unflatten(-1, (cfg.num_kv_heads, cfg.head_dim)).transpose(1, 2)
        repeat = cfg.num_heads // cfg.num_kv_heads
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)
        result = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
        return self.o_proj(result.transpose(1, 2).flatten(-2))


class _DSparkMLP(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DSparkLayer(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_eps)
        self.self_attn = _DSparkAttention(config)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_eps)
        self.mlp = _DSparkMLP(config)

    def forward(self, x, *attention_inputs):
        x = x + self.self_attn(self.input_layernorm(x), *attention_inputs)
        return x + self.mlp(self.post_attention_layernorm(x))


class DSparkDrafter(nn.Module):
    """Full-vocabulary drafter with Qwen3-style weights and a separate confidence head."""

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(_DSparkLayer(config) for _ in range(config.num_layers))
        self.model.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_eps)
        self.model.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_eps)
        self.fc = nn.Linear(config.target_hidden_size, config.hidden_size, bias=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.markov_head = nn.Module()
        self.markov_head.markov_w1 = nn.Embedding(config.vocab_size, config.markov_rank)
        self.markov_head.markov_w2 = nn.Linear(config.markov_rank, config.vocab_size, bias=False)
        self.confidence_head = nn.Linear(config.hidden_size + config.markov_rank, 1)

    def forward(self, token_ids: Tensor, target_states: Tensor, anchors: Tensor) -> Tensor:
        """Return per-block hidden states from [sample row, absolute token index] anchors."""
        owners, positions = anchors.unbind(-1)
        columns = torch.arange(token_ids.size(1), device=token_ids.device)
        offsets = torch.arange(self.config.width, device=token_ids.device)
        block_positions = positions[:, None] + offsets
        context_positions = columns.expand_as(token_ids)
        query_ids = torch.full_like(block_positions, self.config.mask_token_id)
        query_ids[:, 0] = token_ids[owners, positions]
        # Each block gets its own batch row, with its context strictly before the anchor.
        prefix = columns[None, :] < positions[:, None]
        block = torch.ones_like(block_positions, dtype=torch.bool)
        attention_mask = torch.cat((prefix, block), dim=-1)[:, None, None, :]
        states = self.model.embed_tokens(query_ids)
        context = self.model.hidden_norm(self.fc(target_states.detach()))
        for layer in self.model.layers:
            states = layer(
                states, context, owners, block_positions, context_positions, attention_mask
            )
        return self.model.norm(states)

    def token_scores(self, hidden: Tensor, previous_tokens: Tensor) -> tuple[Tensor, Tensor]:
        """The same Markov distribution can be used for training and proposal sampling."""
        previous = self.markov_head.markov_w1(previous_tokens)
        logits = self.lm_head(hidden) + self.markov_head.markov_w2(previous)
        confidence = self.confidence_head(torch.cat((hidden, previous), dim=-1)).squeeze(-1)
        return logits, confidence


@dataclass(frozen=True)
class DSparkLoss:
    loss: Tensor
    distill_loss: Tensor
    confidence_loss: Tensor
    top1_correct: Tensor
    token_count: Tensor
    teacher_forced_extra_tokens: Tensor
    greedy_prefix_tokens: Tensor
    full_width_anchors: Tensor


def dspark_replay_loss(
    drafter: DSparkDrafter,
    token_ids: Tensor,
    target_states: Tensor,
    target_logits: Tensor,
    anchors: Tensor,
    lengths: Tensor,
    accept_labels: Tensor | None = None,
    *,
    block_ends: Tensor | None = None,
    packed_target_offsets: Tensor | None = None,
    ce_weight: float = 0.0,
    confidence_weight: float = 1.0,
    position_decay: float = 1.0,
) -> DSparkLoss:
    """Distill the target on the committed path at rollout anchors.

    Labels are optional. Use -1 for an unobserved acceptance decision. When
    provided, the observed labels supervise only the confidence head, and the
    remaining positions use the detached target/draft overlap as a soft label.
    """
    hidden = drafter(token_ids, target_states, anchors)
    owners, positions = anchors.unbind(-1)
    offsets = torch.arange(drafter.config.width, device=token_ids.device)
    prediction = positions[:, None] + offsets
    cutoffs = lengths.index_select(0, owners)
    if block_ends is not None:
        cutoffs = torch.minimum(cutoffs, block_ends)
    in_sequence = prediction + 1 < cutoffs[:, None]
    capped = prediction.clamp_max(token_ids.size(1) - 1)
    next_token = (capped + 1).clamp_max(token_ids.size(1) - 1)
    previous = token_ids[owners[:, None], capped]
    labels = token_ids[owners[:, None], next_token]
    draft_logits, confidence = drafter.token_scores(hidden, previous)
    target_logits = target_logits.detach()
    if packed_target_offsets is None:
        teacher_rows = target_logits[owners[:, None], capped]
    else:
        # Invalid block-tail slots are masked in the loss. Still keep every
        # gathered row within its own sequence, including the packed batch's tail.
        last_token = lengths.index_select(0, owners)[:, None] - 1
        packed_rows = packed_target_offsets.index_select(0, owners)[:, None] + capped.minimum(
            last_token
        )
        teacher_rows = target_logits[packed_rows]
    teacher_logprob = teacher_rows.float().log_softmax(dim=-1)
    teacher = teacher_logprob.exp()
    draft_logprob = draft_logits.float().log_softmax(dim=-1)
    overlap = torch.minimum(teacher, draft_logprob.exp()).sum(dim=-1).clamp(0, 1)
    confidence_labels = overlap.detach()
    if accept_labels is not None:
        confidence_labels = torch.where(accept_labels >= 0, accept_labels, confidence_labels)

    weights = in_sequence * (position_decay**offsets)
    denominator = weights.sum().clamp_min(1)
    kl = (teacher * (teacher_logprob - draft_logprob)).sum(dim=-1)
    ce = -draft_logprob.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    distill = (kl * weights).sum() / denominator
    hard_token_loss = (ce * weights).sum() / denominator
    confidence_loss = (
        F.binary_cross_entropy_with_logits(confidence.float(), confidence_labels, reduction="none")
        * weights
    ).sum() / denominator
    correct = (draft_logits.argmax(-1) == teacher_logprob.argmax(-1)) & in_sequence
    # Conditional overlaps are measured along the committed path.
    extra = (overlap.detach() * in_sequence).cumprod(-1).sum()
    full_width = in_sequence.all(-1)
    greedy_prefix = (correct.cumprod(-1).sum(-1) * full_width).sum()
    return DSparkLoss(
        distill + ce_weight * hard_token_loss + confidence_weight * confidence_loss,
        distill.detach(),
        confidence_loss.detach(),
        correct.sum(),
        in_sequence.sum(),
        extra / max(1, anchors.size(0)),
        greedy_prefix,
        full_width.sum(),
    )


def dspark_optimizer_step(
    drafter: DSparkDrafter,
    optimizer: torch.optim.Optimizer,
    token_ids: Tensor,
    target_states: Tensor,
    target_logits: Tensor,
    anchors: Tensor,
    lengths: Tensor,
    accept_labels: Tensor,
    block_ends: Tensor,
    *,
    grad_clip: float = 1.0,
) -> tuple[DSparkLoss, Tensor]:
    """Update a standalone drafter when the rollout teacher is frozen."""
    optimizer.zero_grad(set_to_none=True)
    loss = dspark_replay_loss(
        drafter,
        token_ids,
        target_states,
        target_logits,
        anchors,
        lengths,
        accept_labels,
        block_ends=block_ends,
    )
    if not loss.token_count.item():
        return loss, loss.loss.new_zeros(())
    loss.loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(drafter.parameters(), grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return loss, norm


def load_dspark_checkpoint(directory: Path, target_layer: int) -> DSparkDrafter:
    """Load an independent Qwen3 DSpARK checkpoint for the selected teacher layer."""
    from safetensors.torch import load_file

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if (
        config.get("model_type") != "qwen_3_dspark"
        or config.get("aux_hidden_state_layer_ids") != [target_layer]
        or config.get("sample_from_anchor") is not True
    ):
        raise ValueError("DSpARK checkpoint configuration does not match the teacher layer.")
    backbone = config["transformer_layer_config"]
    drafter = DSparkDrafter(
        DSparkConfig(
            vocab_size=config["draft_vocab_size"],
            hidden_size=backbone["hidden_size"],
            target_hidden_size=config["target_hidden_size"],
            intermediate_size=backbone["intermediate_size"],
            num_layers=backbone["num_hidden_layers"],
            num_heads=backbone["num_attention_heads"],
            num_kv_heads=backbone["num_key_value_heads"],
            head_dim=backbone["head_dim"],
            markov_rank=config["markov_rank"],
            width=config["draft_block_width"],
            mask_token_id=config["mask_token_id"],
            rope_theta=backbone["rope_theta"],
            rms_eps=backbone["rms_norm_eps"],
        )
    )
    drafter.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    return drafter


def export_dspark_checkpoint(drafter: DSparkDrafter, destination: Path, target_layer: int):
    """Export an independent draft checkpoint using the Qwen3 DSpARK layout."""
    from safetensors.torch import save_file

    cfg = drafter.config
    config = {
        "architectures": ["Qwen3DSparkForCausalLM"],
        "model_type": "qwen_3_dspark",
        "draft_vocab_size": cfg.vocab_size,
        "draft_block_width": cfg.width,
        "mask_token_id": cfg.mask_token_id,
        "markov_rank": cfg.markov_rank,
        "sample_from_anchor": True,
        "aux_hidden_state_layer_ids": [target_layer],
        "target_hidden_size": cfg.target_hidden_size,
        "transformer_layer_config": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_layers,
            "num_attention_heads": cfg.num_heads,
            "num_key_value_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_eps,
            "tie_word_embeddings": False,
        },
    }
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    weights = {
        key: tensor.detach().cpu().contiguous() for key, tensor in drafter.state_dict().items()
    }
    save_file(weights, destination / "model.safetensors")
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
