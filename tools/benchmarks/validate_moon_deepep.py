"""Compare regular and MoonEP DeepEP dispatch with uneven token counts."""

from argparse import ArgumentParser
from datetime import timedelta
from os import environ

import torch
import torch.distributed as dist
from torch.nn import functional as F

from megatron.core import parallel_state as mpu
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.virtual_expert_load_balancer import VirtualExpertLoadBalancer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig


def train(virtual, inputs, tracking, num_experts):
    size = dist.get_world_size()
    spec = get_submodules(
        get_gpt_layer_with_transformer_engine_spec(
            num_experts=num_experts, moe_grouped_gemm=True
        ).submodules.mlp
    )
    conf = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        moe_ffn_hidden_size=256,
        num_moe_experts=num_experts,
        expert_model_parallel_size=size,
        moe_router_topk=2,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="deepep",
        moe_virtual_expert_load_balance=virtual,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="none",
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        gradient_accumulation_fusion=True,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    layer = MoELayer(
        conf, spec, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
    ).cuda()
    for p in layer.parameters():
        p.main_grad = torch.zeros_like(p, dtype=torch.float32)
        p.grad_added_to_main_grad = False
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0].copy_(torch.linspace(1, -1, num_experts, device="cuda"))
    if virtual:
        manager = layer.token_dispatcher._comm_manager
        original = manager.dispatch
        alignment = manager._alignment

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            counts = manager.tokens_per_expert
            blocks = ((counts + alignment - 1) // alignment).sum().item()
            tracking.append((counts.sum().item(), blocks))
            return result

        manager.dispatch = record

    outputs = []
    for tokens in inputs:
        tokens = tokens.detach().clone().requires_grad_()
        output, _ = layer(tokens)
        output.float().sum().backward()
        outputs.append((output.detach(), tokens.grad.detach()))
    return outputs, {
        key: p.main_grad.detach().clone() for key, p in layer.experts.named_parameters()
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, help="Total physical experts across ranks.")
    args = parser.parse_args()
    torch.cuda.set_device(int(environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=4))
    try:
        mpu.initialize_model_parallel(expert_model_parallel_size=dist.get_world_size())
        rank = dist.get_rank()
        num_experts = args.experts if args.experts is not None else dist.get_world_size() * 2
        if num_experts < 2 or num_experts % dist.get_world_size() != 0:
            raise ValueError("The expert count must be at least two and divisible by the EP size.")
        rng = torch.Generator(device="cuda").manual_seed(90 + rank)
        inputs = [
            torch.randn((rows, 1, 128), device="cuda", dtype=torch.bfloat16, generator=rng)
            for rows in (263 + 7 * rank, 528 + 5 * rank)
        ]
        for tokens in inputs:
            tokens[..., 0].abs_().add_(1)
        output_ref = None
        route_counts = []
        for virtual in (False, True):
            torch.manual_seed(17)
            model_parallel_cuda_manual_seed(17)
            outputs, grads = train(virtual, inputs, route_counts, num_experts)
            if not virtual:
                output_ref, grad_ref = outputs, grads
            else:
                for (output, dgrad), (expected, expected_grad) in zip(
                    outputs, output_ref, strict=True
                ):
                    torch.testing.assert_close(output, expected, atol=0.005, rtol=0.03)
                    torch.testing.assert_close(dgrad, expected_grad, atol=0.005, rtol=0.03)
                for name, grad in grads.items():
                    error = (grad - grad_ref[name]).norm() / grad_ref[name].norm().clamp_min(1e-8)
                    if error.item() > 0.06:
                        raise AssertionError(
                            f"Relative expert gradient difference {name}: {error.item()}"
                        )
        all_counts = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_counts, route_counts)
        for window, tokens in enumerate(inputs):
            expected_routes = torch.tensor(2 * len(tokens), device="cuda", dtype=torch.int64)
            dist.all_reduce(expected_routes)
            loads = [counts[window][0] for counts in all_counts]
            blocks = [counts[window][1] for counts in all_counts]
            if sum(loads) != expected_routes.item() or max(blocks) - min(blocks) > 1:
                raise AssertionError(f"MoonEP did not conserve routes or balance padded blocks: {loads=} {blocks=}")
        if rank == 0:
            print("MOON_DEEPEP_PASS", all_counts, flush=True)
    finally:
        VirtualExpertLoadBalancer.finalize()
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
