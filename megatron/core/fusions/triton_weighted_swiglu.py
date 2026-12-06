# SPDX-License-Identifier: Apache-2.0

"""Fused BF16 SwiGLU and FP32 router weighting for grouped MoE training."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_swiglu_forward(
    inputs,
    weights,
    output,
    rows,
    width: tl.constexpr,
    rows_per_program: tl.constexpr,
    columns_per_program: tl.constexpr,
):
    row = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)
    col = tl.arange(0, columns_per_program)
    masked = (row[:, None] < rows) & (col[None, :] < width)
    offset = row[:, None] * (2 * width) + col[None, :]
    gate = tl.load(inputs + offset, masked, other=0).to(tl.float32)
    up = tl.load(inputs + offset + width, masked, other=0).to(tl.float32)
    prob = tl.load(weights + row, row < rows, other=0)

    # Match the eager BF16 roundings before applying the FP32 router weight.
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    product = (activated * up).to(tl.bfloat16).to(tl.float32)
    tl.store(output + row[:, None] * width + col[None, :], product * prob[:, None], masked)


@triton.jit
def _weighted_swiglu_backward(
    inputs,
    weights,
    output_grad,
    input_grad,
    weight_grad,
    rows,
    grad_row_stride,
    grad_col_stride,
    width: tl.constexpr,
    rows_per_program: tl.constexpr,
    columns_per_program: tl.constexpr,
):
    row = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)
    col = tl.arange(0, columns_per_program)
    masked = (row[:, None] < rows) & (col[None, :] < width)
    offset = row[:, None] * (2 * width) + col[None, :]
    gate = tl.load(inputs + offset, masked, other=0).to(tl.float32)
    up = tl.load(inputs + offset + width, masked, other=0).to(tl.float32)
    prob = tl.load(weights + row, row < rows, other=0)
    grad_offset = row[:, None] * grad_row_stride + col[None, :] * grad_col_stride
    grad = tl.load(output_grad + grad_offset, masked, other=0).to(tl.float32)

    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
    product = (activated * up).to(tl.bfloat16).to(tl.float32)
    product_grad = (grad * prob[:, None]).to(tl.bfloat16).to(tl.float32)
    activated_grad = (product_grad * up).to(tl.bfloat16).to(tl.float32)
    gate_grad = activated_grad * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(input_grad + offset, gate_grad, masked)
    tl.store(input_grad + offset + width, product_grad * activated, masked)
    tl.store(weight_grad + row, tl.sum(grad * product, axis=1), row < rows)


class _WeightedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights):
        rows, doubled_width = inputs.shape
        width = doubled_width // 2
        columns = triton.next_power_of_2(width)
        block_rows = 4 if columns <= 1024 else 2
        num_warps = 4
        # Measured on Blackwell with Qwen3.8's local expert widths. A smaller
        # tile gives short batches more programs; medium batches benefit from
        # a wider intra-program reduction. Large batches use the baseline tile.
        if width in (320, 640) and torch.cuda.get_device_capability(inputs.device)[0] == 10:
            if rows <= 256:
                block_rows = 1 if width == 320 else 2
            elif rows <= 4096:
                num_warps = 8
        output = inputs.new_empty((rows, width))
        _weighted_swiglu_forward[(triton.cdiv(rows, block_rows),)](
            inputs, weights, output, rows, width, block_rows, columns, num_warps=num_warps
        )
        ctx.save_for_backward(inputs, weights)
        ctx.tile = (width, block_rows, columns, num_warps)
        return output

    @staticmethod
    def backward(ctx, grad):
        inputs, weights = ctx.saved_tensors
        width, block_rows, columns, num_warps = ctx.tile
        rows = inputs.shape[0]
        input_grad = torch.empty_like(inputs)
        weight_grad = torch.empty_like(weights)
        _weighted_swiglu_backward[(triton.cdiv(rows, block_rows),)](
            inputs,
            weights,
            grad,
            input_grad,
            weight_grad,
            rows,
            grad.stride(0),
            grad.stride(1),
            width,
            block_rows,
            columns,
            num_warps=num_warps,
        )
        return input_grad, weight_grad


def try_triton_weighted_swiglu(
    inputs: torch.Tensor, weights: torch.Tensor | None
) -> torch.Tensor | None:
    """Return the fused activation for supported dense expert inputs.

    Args:
        inputs: Contiguous [tokens, 2 * width] BF16 FC1 output.
        weights: Contiguous FP32 router probabilities of shape [tokens, 1].

    Returns:
        The weighted BF16 SwiGLU activation, or None for the caller's fallback.
    """
    if (
        weights is None
        or not inputs.is_cuda
        or weights.device != inputs.device
        or torch.version.hip is not None
        or inputs.dtype != torch.bfloat16
        or weights.dtype != torch.float32
        or inputs.ndim != 2
        or weights.shape != (inputs.shape[0], 1)
        or not inputs.is_contiguous()
        or not weights.is_contiguous()
        or inputs.shape[0] == 0
        or not 256 <= inputs.shape[1] <= 4096
        or inputs.shape[1] % 2
    ):
        return None
    return _WeightedSwiGLU.apply(inputs, weights)
