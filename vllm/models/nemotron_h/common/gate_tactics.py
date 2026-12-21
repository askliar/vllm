# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 Gate dot for Bolt decode using the loaded Gate weights."""

from functools import cache


@cache
def _compile_fp32_gate(device, rows, experts):
    import torch
    from cutlass import cute

    from vllm.model_executor.kernels.linear.cute_dsl._ll_fp32w_dotprod import (
        LLFp32WDotprod,
    )
    from vllm.model_executor.kernels.linear.cute_dsl._ll_router_common import (
        current_cuda_stream,
        make_fake_gemm_tensors,
    )

    with torch.accelerator.device_index(device.index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare the FP32 Gate dot before CUDA graph capture")
        activation, weight, scores = make_fake_gemm_tensors(
            M=rows,
            K=4096,
            N=experts,
            a_dtype=torch.bfloat16,
            b_dtype=torch.float32,
            divisibility=8,
        )
        threads = 256 if rows <= 12 else 128
        groups = next(
            (
                g
                for g in range(1, 1024 // threads + 1)
                if rows % g == 0 and rows // g <= 8
            ),
            1,
        )
        return cute.compile(
            LLFp32WDotprod(
                m=rows, k=4096, bs=threads, token_groups=groups, epb=1, use_pdl=False
            ),
            activation,
            weight,
            scores,
            experts,
            current_cuda_stream(),
            options="--enable-tvm-ffi",
        )


class Fp32GateDot:
    """Retain the loaded FP32 parameter and use the ordinary launch dependency."""

    def __init__(self, torch, gate, input_tensor):
        weight = gate.weight
        if (
            input_tensor.ndim != 2
            or input_tensor.shape[1] != 4096
            or not 1 <= input_tensor.shape[0] <= 32
            or input_tensor.dtype != torch.bfloat16
            or input_tensor.device.type != "cuda"
            or not input_tensor.is_contiguous()
            or input_tensor.data_ptr() % 16
            or weight.ndim != 2
            or weight.shape[1] != 4096
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or weight.data_ptr() % 16
            or weight.device != input_tensor.device
            or gate.bias is not None
            or gate.out_dtype != torch.float32
            or not gate.is_unquantized
        ):
            raise ValueError(
                "Expected bias-free FP32 Gate weights and 1–32 aligned BF16 decode rows"
            )
        self.torch = torch
        self.weight = weight
        self.rows = input_tensor.shape[0]
        self.experts = weight.shape[0]
        self.program = _compile_fp32_gate(input_tensor.device, self.rows, self.experts)

    def __call__(self, norm):
        from cuda.bindings.driver import CUstream

        if (
            norm.shape != (self.rows, 4096)
            or norm.dtype != self.torch.bfloat16
            or norm.device != self.weight.device
            or not norm.is_contiguous()
            or norm.data_ptr() % 16
        ):
            raise ValueError("Expected the exact aligned BF16 decode input")
        stream = self.torch.cuda.current_stream(norm.device)
        scores = self.torch.empty(
            (norm.shape[0], self.experts), dtype=self.torch.float32, device=norm.device
        )
        self.program(
            norm, self.weight, scores, self.experts, CUstream(stream.cuda_stream)
        )
        return scores
