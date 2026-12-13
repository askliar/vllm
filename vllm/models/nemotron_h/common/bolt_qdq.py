# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation-only NVFP4 emulation for folded Bolt evaluation."""

import json
import math
from functools import cache
from pathlib import Path

import torch


def nvfp4_qdq(
    x: torch.Tensor, input_scale: float, *, routed: bool, decode_rows: int = 0
) -> torch.Tensor:
    # Limit FP32 temporaries for the expanded [tokens * top_k, intermediate] input.
    if decode_rows >= len(x):
        return x
    out = torch.empty_like(x)
    if decode_rows:
        out[:decode_rows].copy_(x[:decode_rows])
    gs = 1.0 / input_scale
    for src, dst in zip(x[decode_rows:].split(4096), out[decode_rows:].split(4096)):
        blocks = src.float().unflatten(-1, (-1, 16)) * gs
        scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp_max_(448)
        scale = scale.to(torch.float8_e4m3fn).float()
        # B12X dense uses a rounded reciprocal. This can change E2M1 ties.
        safe = torch.where(scale == 0, 1.0, scale)
        z = blocks / safe if routed else blocks * safe.reciprocal()
        z = z.clamp_(-6, 6)
        # E2M1 spacing is 0.5 up to 2, 1 up to 4, then 2. Round ties to even.
        step = torch.where(z.abs() < 2, 0.5, torch.where(z.abs() < 4, 1.0, 2.0))
        dst.copy_(((z / step).round_() * step * scale / gs).flatten(-2))
    return out


@cache
def _scales(path: str):
    return json.loads(Path(path).read_text())


def enable_qdq(moe, prefix: str, path: str) -> None:
    from vllm.config import CUDAGraphMode, get_current_vllm_config
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    config = get_current_vllm_config()
    method = moe.experts.routed_experts.quant_method
    parallel = config.parallel_config
    if (
        getattr(method, "experts_cls", None) is not TritonExperts
        or config.model_config.dtype != torch.bfloat16
        or config.quant_config is not None
        or config.speculative_config is not None
        or parallel.world_size_across_dp != parallel.tensor_parallel_size
        or parallel.enable_expert_parallel
        or parallel.enable_dbo
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        raise ValueError("Bolt QDQ requires BF16 Triton MoE, TP only")

    mode = config.compilation_config.cudagraph_mode
    if mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        raise ValueError("QDQ requires FULL_DECODE_ONLY or NONE for CUDA graphs")

    scales = _scales(path)[prefix.rsplit(".", 2)[-2]]

    def decode_rows(rows):
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL:
            return rows
        # Profiling and warmup batches omit the split.
        return ctx.additional_kwargs.get("decode_rows", 0)

    def attach(linear, scale):
        # The packed recipe can select just one shared projection.
        if scale is None:
            return

        def before_linear(module, args):
            (x,) = args
            return (nvfp4_qdq(x, scale, routed=False, decode_rows=decode_rows(len(x))),)

        linear.register_forward_pre_hook(before_linear)

    fc1, fc2 = scales["experts"]
    up, down = scales.get("shared_experts", (None, None))
    for value in (fc1, fc2, up, down):
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f"Invalid Bolt input scale for {prefix}")
    if fc1 is None or fc2 is None:
        raise ValueError(f"Missing routed input scale for {prefix}")
    if moe.shared_experts is not None:
        attach(moe.shared_experts.up_proj, up)
        attach(moe.shared_experts.down_proj, down)

    class BoltExperts(TritonExperts):
        def apply(self, output, hidden_states, *args, **kwargs):
            hidden_states = nvfp4_qdq(
                hidden_states,
                fc1,
                routed=True,
                decode_rows=decode_rows(len(hidden_states)),
            )
            return super().apply(output, hidden_states, *args, **kwargs)

        def activation(self, activation, output, input, **kwargs):
            super().activation(activation, output, input, **kwargs)
            # Triton stores one row per token and top-k slot after ReLU².
            k = self.moe_config.experts_per_token
            start = decode_rows(len(output) // k) * k
            if start < len(output):
                output[start:].copy_(nvfp4_qdq(output[start:], fc2, routed=True))

    method.experts_cls = BoltExperts
