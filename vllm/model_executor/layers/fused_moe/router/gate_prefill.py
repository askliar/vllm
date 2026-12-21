# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qualified GB10 Gate prefill over the original FP32 Parameter.

Only compiled programs are cached. Every call returns independent FP32 storage.
"""

import torch

import vllm.envs as envs
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
    eager_bypass_custom_op,
)

_ROWS = (1024, 2048, 4096, 8192)


def _rows_for_width(n):
    return _ROWS if n in (256, 320, 384, 448, 512) else (1024, 8192)


def _weight_identity(weight):
    return (
        id(weight),
        weight.data_ptr(),
        tuple(weight.shape),
        tuple(weight.stride()),
        weight.dtype,
        weight.device,
    )


def _supported_shape(layer):
    return tuple(layer.weight.shape) in tuple(
        (n, 4096) for n in (256, 320, 384, 448, 512)
    )


def _weight_eligible(layer):
    return (
        not envs.VLLM_BATCH_INVARIANT
        and getattr(layer, "_b12x_fp32_storage_bf16tc_prefill", False) is True
        and layer.is_unquantized
        and layer.bias is None
        and layer.out_dtype == torch.float32
        and _supported_shape(layer)
        and layer.weight.dtype == torch.float32
        and layer.weight.device.type == "cuda"
        and layer.weight.is_contiguous()
        and layer.weight.data_ptr() % 16 == 0
    )


def _ordinary48(device):
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        prefill_device_resource,
    )

    return prefill_device_resource(device) == (48, 48, 0)


def close_gate_prefill(layer):
    """Drop only this Gate's callable references after graph reset and sync."""
    vars(layer).pop("_b12x_gate_prefill_programs", None)
    vars(layer).pop("_b12x_gate_prefill_weight", None)


def _program(layer, rows):
    from flashinfer.experimental.bolt.gemm.gate import compile_prefill

    identity = _weight_identity(layer.weight)
    previous = getattr(layer, "_b12x_gate_prefill_weight", None)
    capturing = torch.cuda.is_current_stream_capturing()
    if previous is not None and previous != identity:
        if capturing:
            raise RuntimeError("Gate weight changed; invalidate dependent graphs")
        close_gate_prefill(layer)
    programs = getattr(layer, "_b12x_gate_prefill_programs", {})
    program = programs.get(rows)
    if program is not None:
        return program
    if capturing:
        raise RuntimeError("Gate prefill capture requires exact eager warmup")
    program = compile_prefill(layer.weight.device, rows, n=layer.weight.shape[0])
    # Publish only a completely compiled callable. No actual tensor is retained.
    programs[rows] = program
    layer._b12x_gate_prefill_programs = programs
    layer._b12x_gate_prefill_weight = identity
    return program


def _eager_gate_prefill(layer, source):
    """Return functional FP32 logits, or None to retain existing dispatch."""
    if torch.compiler.is_compiling():
        return None
    if (
        source.ndim != 2
        or source.shape[1] != 4096
        or source.dtype != torch.bfloat16
        or not _weight_eligible(layer)
        or source.shape[0] not in _rows_for_width(layer.weight.shape[0])
        or source.device != layer.weight.device
        or not source.is_contiguous()
        or source.data_ptr() % 16
    ):
        return None
    if torch.is_grad_enabled() and (source.requires_grad or layer.weight.requires_grad):
        return None
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        pure_prefill_proven,
    )

    if not pure_prefill_proven(source.shape[0]) or not _ordinary48(source.device):
        return None
    try:
        program = _program(layer, source.shape[0])
    except ImportError:
        return None
    # Functional lifetime: each invocation owns C, including captured calls.
    output = torch.empty(
        (source.shape[0], layer.weight.shape[0]),
        dtype=torch.float32,
        device=source.device,
    )
    program(source, layer.weight, output)
    return output


class _GateWarmupProvider:
    def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
        from vllm.utils.b12x import B12xWarmupUnit

        def compile():
            if (
                output_dtype != torch.bfloat16
                or not _weight_eligible(layer)
                or not _ordinary48(layer.weight.device)
            ):
                return
            try:
                import flashinfer.experimental.bolt.gemm.gate  # noqa: F401
            except ImportError:
                return
            capacity = max(token_counts, default=0)
            for rows in _rows_for_width(layer.weight.shape[0]):
                if rows <= capacity:
                    _program(layer, rows)

        return B12xWarmupUnit(
            name="FP32-storage/BF16-arithmetic Gate",
            key=(type(self), id(layer)),
            compile=compile,
        )


_WARMUP = _GateWarmupProvider()


def register_gate_prefill(layer):
    """Use the existing startup collector, including deferred out_dtype setup."""
    if (
        layer.is_unquantized
        and layer.bias is None
        and _supported_shape(layer)
        and layer.weight.dtype == torch.float32
    ):
        layer.b12x_warmup_provider = _WARMUP
        layer._b12x_gate_op_name = _encode_layer_name(layer.prefix)
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        if config is not None and layer.prefix:
            context = config.compilation_config.static_forward_context
            if context.get(layer.prefix, layer) is not layer:
                raise ValueError("Duplicate Gate layer name: " + layer.prefix)
            context[layer.prefix] = layer


def _same_weight_view(actual, canonical):
    return (
        actual.device == canonical.device
        and actual.dtype == canonical.dtype
        and tuple(actual.shape) == tuple(canonical.shape)
        and tuple(actual.stride()) == tuple(canonical.stride())
        and actual.data_ptr() == canonical.data_ptr()
        and not actual.is_conj()
        and not actual.is_neg()
    )


def _gate_dispatch(
    source: torch.Tensor, weight: torch.Tensor, layer_name: LayerNameType
) -> torch.Tensor:
    """Runtime-only row/phase/resource decisions; safe F32 fallback inside op."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    layer = None
    if is_forward_context_available():
        layer = get_forward_context().no_compile_layers.get(
            _resolve_layer_name(layer_name)
        )
    if layer is not None:
        if not _same_weight_view(weight, layer.weight):
            raise RuntimeError(
                "Compiled Gate weight changed; invalidate dependent graphs"
            )
        output = _eager_gate_prefill(layer, source)
        if output is not None:
            return output
    # This op is admitted only for the SM121 FP32-weight Gate path. Original
    # unsupported-row/phase behavior casts A to FP32 before its unquantized GEMM.
    return torch.nn.functional.linear(source.float(), weight)


def _gate_dispatch_fake(source, weight, layer_name):
    return source.new_empty((source.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="b12x_gate_fp32_storage_prefill",
    op_func=_gate_dispatch,
    fake_impl=_gate_dispatch_fake,
    tags=(torch.Tag.needs_exact_strides,),
)
_gate_dispatch_op = eager_bypass_custom_op(
    "b12x_gate_fp32_storage_prefill", _gate_dispatch
)


def gate_prefill(layer, source):
    """Eager path unchanged; compiled runtime keeps row/phase choice opaque."""
    if not torch.compiler.is_compiling():
        return _eager_gate_prefill(layer, source)
    # Only static projection/precision/platform facts are traced. In particular
    # no token-count, phase proof, device-resource or pointer query is traced.
    if (
        not getattr(layer, "_b12x_gate_compile_sm121", False)
        or getattr(layer, "_b12x_fp32_storage_bf16tc_prefill", False) is not True
        or not layer.is_unquantized
        or layer.bias is not None
        or layer.out_dtype != torch.float32
        or envs.VLLM_BATCH_INVARIANT
        or not layer.prefix
        or source.ndim != 2
        or source.shape[1] != 4096
        or source.dtype != torch.bfloat16
        or layer.weight.dtype != torch.float32
        or not _supported_shape(layer)
    ):
        return None
    if torch.is_grad_enabled() and (source.requires_grad or layer.weight.requires_grad):
        return None
    return _gate_dispatch_op(source, layer.weight, layer._b12x_gate_op_name)
