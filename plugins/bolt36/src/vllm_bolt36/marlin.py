# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.nvfp4.b12x import (
    B12xNvFp4W4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel
from vllm.model_executor.layers.fusion.quant_activation import expose_input_quant_key
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    USE_FP32_REDUCE_DEFAULT,
    get_marlin_workspace,
    marlin_pad_dim,
    marlin_repacked_nk,
    marlin_unpad_output,
    should_use_atomic_add_reduce,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


def _gemm(
    a: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    bias: torch.Tensor | None,
    n: int,
    k: int,
    atomic: bool,
) -> torch.Tensor:
    # Stream-specific locks must be acquired inside the op during capture.
    return torch.ops.bolt36.marlin_gemm(
        a,
        None,
        weight,
        bias,
        scales,
        global_scale,
        None,
        get_marlin_workspace(a.device),
        scalar_types.float4_e2m1f.id,
        a.shape[0],
        n,
        k,
        atomic,
        USE_FP32_REDUCE_DEFAULT,
        False,
    )


def _fake_gemm(a, weight, scales, global_scale, bias, n, k, atomic):
    return a.new_empty((a.shape[0], n))


direct_register_custom_op("bolt36_marlin", _gemm, fake_impl=_fake_gemm)


class BoltMarlinKernel(MarlinNvFp4LinearKernel):
    """Use released weight packing and P1 SM121 schedules for Bolt Mamba."""

    def apply_weights(self, layer, x, bias=None):
        n = layer.output_size_per_partition
        padded_n, padded_k = marlin_repacked_nk(layer.weight, num_bits=4)
        a = marlin_pad_dim(
            x.reshape(-1, x.shape[-1]), layer.input_size_per_partition, padded_k
        )
        atomic = should_use_atomic_add_reduce(
            m=a.shape[0], n=padded_n, k=padded_k, device=a.device, dtype=a.dtype
        )
        out = torch.ops.vllm.bolt36_marlin(
            a,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale,
            bias,
            padded_n,
            padded_k,
            atomic,
        )
        return marlin_unpad_output(out, n, padded_n).reshape(*x.shape[:-1], n)


def select_mamba_marlin_kernels(layer, config) -> None:
    """Replace B12x before packing eligible TP=1 Mamba2 projection weights."""
    if (
        not current_platform.is_cuda()
        or envs.VLLM_BATCH_INVARIANT
        or layer.tp_size != 1
    ):
        return
    capability = current_platform.get_device_capability()
    if capability is None or capability.to_int() != 121:
        return
    if MarlinNvFp4LinearKernel.__name__ in envs.VLLM_DISABLED_KERNELS:
        return
    supported, _ = MarlinNvFp4LinearKernel.is_supported(capability.to_int())
    if not supported:
        return
    # Every projection linear of the mixer: in_proj/out_proj, or their per-slice
    # groups and low-rank factors. conv1d is a linear layer too, but not a GEMM.
    for name, projection in layer.named_children():
        if name == "conv1d" or not isinstance(projection, LinearBase):
            continue
        method = projection.quant_method
        previous_kernel = getattr(method, "kernel", None)
        if type(previous_kernel) is not B12xNvFp4W4A16LinearKernel:
            continue
        if not (
            type(method) is ModelOptLinearMethod
            and method.spec.weight == kNvfp4Static
            and method.spec.activation is None
            and method.akey is None
            and projection.params_dtype == torch.bfloat16
        ):
            continue
        previous_config = getattr(previous_kernel, "config", None)
        if not (
            isinstance(previous_config, NvFp4LinearLayerConfig)
            and MarlinNvFp4LinearKernel.can_implement(previous_config)[0]
        ):
            continue
        if not hasattr(torch.ops.bolt36, "marlin_gemm"):
            torch.ops.load_library("/opt/bolt36/marlin.so")
        method.kernel = BoltMarlinKernel(previous_config)
        if hasattr(projection, "_input_quant_key"):
            del projection._input_quant_key
        expose_input_quant_key(projection, method.kernel)
        logger.info_once(
            "Using Marlin instead of B12x for TP=1 Mamba2 projections on SM%d.",
            capability.to_int(),
        )
