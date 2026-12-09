"""Run matched Qwen3.8 actor benchmarks with the corresponding veRL checkout on PYTHONPATH.

First save an ordinary All-to-All reference with fixed R3 routes using
--deterministic --record-routes --reference DIR. Run a separate diagnostic using
--rank-partial-combine --layer-compare capture against those recorded routes.
Then run DeepEP with --layer-compare compare --require-exact-layer-match.
Without --layer-compare, the run measures the configured training steps and
reports differences against the original reference, even if the diagnostic passes.
"""

import argparse
import hashlib
import itertools
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from verl.models.mcore.model_forward import gptmodel_forward_model_engine
from verl.models.mcore.qwen4_exp_mcore_bridge import Qwen4ExpMCoreBridge
from verl.utils.tokenizer import hf_tokenizer

from megatron.core import parallel_state, tensor_parallel
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction


def build_actor(args):
    bridge = Qwen4ExpMCoreBridge.from_hf_pretrained(args.model)
    provider = bridge.to_megatron_provider(load_weights=False)
    config = dict(
        tensor_model_parallel_size=args.tp,
        expert_tensor_parallel_size=args.tp,
        expert_model_parallel_size=args.ep,
        pipeline_model_parallel_size=args.pp,
        sequence_parallel=args.tp > 1,
        variable_seq_lengths=True,
        engram_packed_sequences=True,
        attention_backend=AttnBackend.flash,
        qsa_attn_backend="cudnn",
        qsa_cudnn_bwd_impl="qsa_api" if args.tp == 2 else "sparse_gqa",
        gdn_kernel_backend="torch" if args.deterministic else args.gdn,
        deterministic_mode=args.deterministic,
        perform_initialization=False,
        gradient_accumulation_fusion=args.grouped_expert_weights,
        moe_use_grouped_tensor=args.grouped_expert_weights,
        moe_enable_routing_replay=args.pp == 1,
        moe_router_fusion=False,
        moe_token_dispatcher_type="alltoall" if args.dispatcher == "alltoall" else "flex",
        moe_permute_fusion=args.fuse,
        moe_shared_expert_overlap=args.shared_overlap,
        recompute_granularity=args.recompute,
    )
    if args.dispatcher != "alltoall":
        config["moe_flex_dispatcher_backend"] = args.dispatcher
    if args.moon_ep:
        config.update(moe_virtual_expert_load_balance=True, moe_router_dtype="fp32")
    if args.dispatcher == "hybridep":
        config.update(moe_hybridep_num_sms=24, moe_permute_fusion_into_hybridep=args.fuse)
    if args.recompute == "full":
        config.update(recompute_method="uniform", recompute_num_layers=1)
    else:
        config.update(
            recompute_modules=["core_attn", "moe_act", *(["mhc"] if args.recompute_mhc else [])]
        )
    provider.apply_overrides_and_finalize(dtype=torch.bfloat16, overrides=config)
    model = provider.provide(
        pre_process=parallel_state.is_pipeline_first_stage(),
        post_process=parallel_state.is_pipeline_last_stage(),
    ).to(device="cuda", dtype=torch.bfloat16)
    bridge.load_hf_weights(model, args.model)
    return model.train()


def batch(args, device, token_count=None):
    tokenizer = hf_tokenizer(str(args.model), trust_remote_code=False, local_files_only=True)
    prompt = "You have As Ks on a 7c 4d Jh board. Pot 60. Opponent bets 20. Decide the next action."
    row = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
    )
    if hasattr(row, "input_ids"):
        row = row.input_ids
    values = torch.as_tensor(row, device=device, dtype=torch.long).flatten()
    token_count = args.tokens if token_count is None else token_count
    rows = [
        values.repeat((length + values.numel() - 1) // values.numel())[:length]
        for length in (token_count, token_count - 31)
    ]
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def token_ce(logits, label):
    return {"ce": tensor_parallel.vocab_parallel_cross_entropy(logits.float(), label)}


def capture_forward_layers(wrapper, model, inputs, routes):
    layers = {}
    hooks = []

    def capture(name):
        def save_layer(_module, _args, result):
            hidden = result[0] if isinstance(result, tuple) else result
            if isinstance(hidden, torch.Tensor):
                layers[name] = hidden.detach()[:32].float().cpu()

        return save_layer

    for name, module in model.named_modules():
        if name.startswith("decoder.layers.") and (
            name.count(".") == 2
            or name.count(".") == 3
            and name.rsplit(".", 1)[1] in {"self_attention", "mlp"}
        ):
            hooks.append(module.register_forward_hook(capture(name)))
    try:
        RouterReplay.clear_global_indices()
        RouterReplay.set_replay_data(routes)
        RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        with torch.no_grad():
            gptmodel_forward_model_engine(
                wrapper,
                inputs,
                {},
                logits_processor=token_ce,
                logits_processor_args={"label": inputs},
            )
    finally:
        RouterReplay.clear_global_router_replay_action()
        RouterReplay.clear_global_indices()
        for hook in hooks:
            hook.remove()
    if not layers:
        raise RuntimeError("No decoder outputs were captured.")
    return layers


def use_rank_partial_combine_for_diagnosis():
    """Mirror the rank-local BF16 rounding within the ordinary All-to-All dispatcher."""
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    def combine_postprocess(dispatcher, rows):
        if (
            dispatcher.tp_size != 1
            or dispatcher.drop_and_pad
            or dispatcher.config.moe_permute_fusion
        ):
            raise ValueError("Rank-partial diagnostic requires TP1 and unfused dropless routing.")
        counts = (
            dispatcher.routing_map.sum(dim=0).reshape(dispatcher.ep_size, -1).sum(dim=1).tolist()
        )
        output = torch.zeros(
            dispatcher.hidden_shape_before_permute, dtype=torch.float32, device=rows.device
        )
        token_indices = dispatcher.reversed_local_input_permutation_mapping
        for expert_rows, indices in zip(
            rows.split(counts), token_indices.split(counts), strict=True
        ):
            rank_partial = rows.new_zeros(dispatcher.hidden_shape_before_permute)
            rank_partial.index_add_(0, indices, expert_rows)
            output = output + rank_partial.float()
        output = output.to(rows.dtype).view(dispatcher.hidden_shape)
        if dispatcher.shared_experts is not None:
            output = output + dispatcher.shared_experts.get_output()
        dispatcher.probs = None
        return output

    MoEAlltoAllTokenDispatcher.combine_postprocess = combine_postprocess


def forward_backward_pp(wrapper, inputs, args):
    scores = []

    def forward_step(data, model):
        tokens = next(data)
        output = gptmodel_forward_model_engine(
            model, tokens, {}, logits_processor=token_ce, logits_processor_args={"label": tokens}
        )
        if not parallel_state.is_pipeline_last_stage():
            return output, None
        ce = output["ce"]
        indices = torch.cat(
            [
                torch.arange(start, end - 1, device=ce.device)
                for start, end in zip(ce.offsets().tolist()[:-1], ce.offsets().tolist()[1:])
            ]
        )

        def loss(values):
            return values.index_select(0, indices).mean(), {}

        scores.append(ce.values().detach().float())
        return ce.values(), loss

    get_forward_backward_func()(
        forward_step_func=forward_step,
        data_iterator=itertools.repeat(inputs),
        model=wrapper,
        num_microbatches=args.microbatches,
        seq_length=inputs.values().numel(),
        micro_batch_size=1,
    )
    return scores[-1] if scores else inputs.values().new_empty((0,), dtype=torch.float32)


def run(args, device):
    rank = dist.get_rank()
    model = build_actor(args)
    torch.cuda.synchronize()
    max_load = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device=device)
    dist.all_reduce(max_load, op=dist.ReduceOp.MAX)
    if rank == 0:
        print("LOAD_PEAK_GIB", max_load.item(), flush=True)
    if args.load_only:
        return
    wrapper = DistributedDataParallel(
        model.config,
        DistributedDataParallelConfig(
            grad_reduce_in_fp32=False,
            use_distributed_optimizer=True,
            overlap_grad_reduce=args.overlap,
            overlap_param_gather=args.overlap,
        ),
        model,
    )
    optim = OptimizerConfig(
        lr=1e-6,
        bf16=True,
        params_dtype=torch.bfloat16,
        clip_grad=1.0,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        main_grads_dtype=torch.bfloat16,
        exp_avg_dtype=torch.float32 if args.cpu_adam else torch.bfloat16,
        exp_avg_sq_dtype=torch.float32 if args.cpu_adam else torch.bfloat16,
        optimizer_cpu_offload=args.cpu_adam,
        optimizer_offload_fraction=1.0 if args.cpu_adam else 0.0,
        overlap_cpu_optimizer_d2h_h2d=args.cpu_adam,
        decoupled_weight_decay=True,
    )
    optimizer = get_megatron_optimizer(config=optim, model_chunks=[wrapper])
    inputs = batch(args, device)
    trained_tokens = torch.ones_like(inputs.values(), dtype=torch.bool)
    trained_tokens[inputs.offsets()[1:] - 1] = False
    input_digest = hashlib.sha256(inputs.values().cpu().numpy().tobytes()).hexdigest()
    local_ref = args.reference / f"rank-{rank:02}.pt" if args.reference else None
    if local_ref is not None and local_ref.is_file():
        records = torch.load(local_ref, map_location=device, weights_only=True)
        if (
            records.get("input_digest") != input_digest
            or records.get("deterministic") != args.deterministic
        ):
            raise ValueError("Reference input or deterministic mode differs from this run.")
        routes = records["routes"]
    else:
        if args.require_reference:
            raise FileNotFoundError(f"Missing required per-rank reference: {local_ref}")
        records = None
        routes = None
    if args.record_routes and routes is None:
        # Capture once before timing or updating. All measured microbatches,
        # including the baseline's first, replay these exact route IDs.
        with torch.no_grad():
            RouterReplay.clear_global_indices()
            RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)
            try:
                gptmodel_forward_model_engine(
                    wrapper,
                    inputs,
                    {},
                    logits_processor=token_ce,
                    logits_processor_args={"label": inputs},
                )
                routes = [route.detach().clone() for route in RouterReplay.get_recorded_data()]
            finally:
                RouterReplay.clear_global_router_replay_action()
                RouterReplay.clear_global_indices()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if args.layer_compare:
        if routes is None:
            raise ValueError("Layer comparison requires fixed routing records.")
        layers = capture_forward_layers(wrapper, model, inputs, routes)
        if args.layer_compare == "capture":
            args.reference.mkdir(parents=True, exist_ok=True)
            torch.save(layers, args.reference / f"rank-{rank:02}-layers.pt")
        else:
            expected = torch.load(args.reference / f"rank-{rank:02}-layers.pt", weights_only=True)
            if list(expected) != list(layers):
                raise ValueError("Decoder layers differ between capture and compare.")
            diffs = torch.tensor(
                [
                    [(layers[k] - expected[k]).abs().max().item(), expected[k].abs().max().item()]
                    for k in layers
                ],
                device=device,
            )
            dist.all_reduce(diffs, op=dist.ReduceOp.MAX)
            layer_counts = torch.tensor(
                [
                    [
                        layers[name].numel(),
                        torch.count_nonzero(layers[name] != expected[name]).item(),
                    ]
                    for name in layers
                ],
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(layer_counts, op=dist.ReduceOp.SUM)
            layer_dump = args.output.with_suffix(f".rank-{rank:02}-layers.pt")
            torch.save(layers, layer_dump)
            if rank == 0:
                report = {
                    name: {
                        "max_abs_diff": diff[0],
                        "reference_max_abs": diff[1],
                        "values": counts[0],
                        "differing_values": counts[1],
                    }
                    for name, diff, counts in zip(
                        layers, diffs.tolist(), layer_counts.tolist(), strict=True
                    )
                }
                args.output.with_suffix(".layers.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            if args.require_exact_layer_match and layer_counts[:, 1].sum().item():
                raise RuntimeError(
                    "DeepEP differs from the same-order All-to-All diagnostic reference."
                )
        if args.rank_partial_combine:
            return
    results = []
    benchmark_logprobs = []
    for step in range(args.steps):
        if args.vary_token_count:
            token_count = args.tokens + 16 * (rank % args.ep) + 32 * (step % 2)
            inputs = batch(args, device, token_count)
            trained_tokens = torch.ones_like(inputs.values(), dtype=torch.bool)
            trained_tokens[inputs.offsets()[1:] - 1] = False
            routes = None
        profile_this = rank == 0 and args.trace and step + 1 == args.steps
        profiler = (
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            if profile_this
            else nullcontext()
        )
        wrapper.zero_grad_buffer()
        optimizer.zero_grad()
        if args.overlap:
            wrapper.start_param_sync()
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        started = time.perf_counter()
        with profiler:
            microbatches = range(args.microbatches) if args.pp == 1 else ()
            for microbatch in microbatches:
                RouterReplay.clear_global_indices()
                if routes is None:
                    RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)
                else:
                    RouterReplay.set_replay_data(routes)
                    RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
                sync_context = (
                    wrapper.no_sync()
                    if args.overlap and microbatch < args.microbatches - 1
                    else nullcontext()
                )
                with sync_context:
                    ce = gptmodel_forward_model_engine(
                        wrapper,
                        inputs,
                        {},
                        logits_processor=token_ce,
                        logits_processor_args={"label": inputs},
                    )["ce"]
                    if routes is None:
                        routes = [x.detach().clone() for x in RouterReplay.get_recorded_data()]
                    loss = (
                        sum(row[:-1].mean() for row in ce.unbind())
                        / len(inputs)
                        / args.microbatches
                    )
                    loss.backward()
                RouterReplay.clear_global_router_replay_action()
                RouterReplay.clear_global_indices()
            scores = (
                ce.values().detach().float()
                if args.pp == 1
                else forward_backward_pp(wrapper, inputs, args)
            )
            finalize_model_grads([wrapper])
            torch.cuda.synchronize()
            before_update = time.perf_counter()
            success, grad_norm, _ = optimizer.step()
            torch.cuda.synchronize()
            finished = time.perf_counter()
        if profile_this:
            profiler.export_chrome_trace(str(args.trace))
        if not success:
            raise RuntimeError("Optimizer rejected the update.")
        benchmark_logprobs.append(scores)
        score_diff = (
            (records["scores"][step] - scores).abs() if records else scores.new_zeros(scores.shape)
        )
        max_score_diff = score_diff.max() if score_diff.numel() else scores.new_zeros(())
        mean_trained_diff = (
            score_diff[trained_tokens].mean() if score_diff.numel() else scores.new_zeros(())
        )
        max_trained_diff = (
            score_diff[trained_tokens].max() if score_diff.numel() else scores.new_zeros(())
        )
        stats = torch.tensor(
            [
                before_update - started,
                finished - before_update,
                finished - started,
                torch.cuda.max_memory_allocated() / 2**30,
                torch.cuda.max_memory_reserved() / 2**30,
                float(grad_norm),
                max_score_diff.item(),
                mean_trained_diff.item(),
                max_trained_diff.item(),
            ],
            device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if rank == 0:
            keys = (
                "fwd_bwd_s",
                "adam_s",
                "actor_s",
                "allocated_gib",
                "reserved_gib",
                "grad_norm",
                "max_token_ce_diff",
                "mean_trained_token_ce_diff",
                "max_trained_token_ce_diff",
            )
            row = dict(
                zip(keys, stats.tolist(), strict=True), step=step + 1, profile=bool(profile_this)
            )
            results.append(row)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            print("ACTOR_RESULT", json.dumps(row), flush=True)
        if stats[3] > args.memory_cap:
            raise RuntimeError(f"Allocated memory exceeds {args.memory_cap} GiB.")
    reference_destination = args.save_reference or (args.reference if records is None else None)
    if reference_destination is not None:
        reference_destination.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "scores": benchmark_logprobs,
                "routes": routes,
                "input_digest": input_digest,
                "deterministic": args.deterministic,
            },
            reference_destination / f"rank-{rank:02}.pt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--save-reference", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--gdn", choices=("cudnn", "fla", "transformer_engine"), default="cudnn")
    parser.add_argument(
        "--dispatcher", choices=("alltoall", "deepep", "hybridep"), default="alltoall"
    )
    parser.add_argument("--recompute", choices=("full", "selective"), default="selective")
    parser.add_argument("--recompute-mhc", action="store_true")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=4)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--microbatches", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--memory-cap", type=float, default=165.0)
    parser.add_argument("--record-routes", action="store_true")
    parser.add_argument("--require-reference", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--layer-compare", choices=("capture", "compare"))
    parser.add_argument("--rank-partial-combine", action="store_true")
    parser.add_argument("--require-exact-layer-match", action="store_true")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--shared-overlap", action="store_true")
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--cpu-adam", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--moon-ep", action="store_true")
    parser.add_argument("--grouped-expert-weights", action="store_true")
    parser.add_argument("--vary-token-count", action="store_true")
    args = parser.parse_args()
    if args.moon_ep and (
        args.dispatcher != "deepep" or not args.grouped_expert_weights or args.tp != 1
    ):
        parser.error(
            "MoonEP+DeepEP requires the DeepEP dispatcher, grouped expert weights, and TP1."
        )
    if args.vary_token_count and (
        args.pp != 1 or args.reference or args.save_reference or args.record_routes
    ):
        parser.error("Variable token counts require PP1 without fixed-route reference capture.")
    if args.require_reference and args.reference is None:
        parser.error("Missing --reference for the comparison run.")
    if args.layer_compare and (args.reference is None or args.pp != 1):
        parser.error("Layer comparison requires --reference and PP1.")
    if args.require_exact_layer_match and (
        args.dispatcher != "deepep" or args.layer_compare != "compare" or not args.require_reference
    ):
        parser.error(
            "The exact layer gate requires DeepEP, --layer-compare compare, and --require-reference."
        )
    if args.rank_partial_combine:
        if args.dispatcher != "alltoall" or not args.layer_compare or not args.deterministic:
            parser.error("Rank-partial combine is a deterministic All-to-All layer diagnostic.")
        use_rank_partial_combine_for_diagnosis()
    if args.pp != 1 and (args.reference or args.overlap or args.record_routes):
        parser.error(
            "The pipeline capacity check uses the baseline gradient-accumulation schedule."
        )
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        from megatron.core.tuning import set_deterministic_mode

        set_deterministic_mode(True)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=12))
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=args.tp,
            expert_model_parallel_size=args.ep,
            expert_tensor_parallel_size=args.tp,
            pipeline_model_parallel_size=args.pp,
        )
        torch.manual_seed(19)
        tensor_parallel.model_parallel_cuda_manual_seed(19)
        run(args, device)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
