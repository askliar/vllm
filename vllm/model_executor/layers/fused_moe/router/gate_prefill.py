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
_GATE_SPLITTING_OP = "vllm::b12x_gate_fp32_storage_prefill_out"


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


def _eager_gate_prefill(layer, source, *, out=None):
    """Return functional FP32 logits, or None to retain existing dispatch."""
    if torch.compiler.is_compiling():
        return None
    if (
        source.ndim != 2
        or source.shape[1] != 4096
        or source.dtype != torch.bfloat16
        or not _weight_eligible(layer)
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
    rows = source.shape[0]
    supported = _rows_for_width(layer.weight.shape[0])
    capacity = next((n for n in supported if rows <= n), None)
    if type(rows) is not int or rows < 1 or capacity is None:
        return None
    try:
        if rows != capacity:
            from flashinfer.experimental.bolt.gemm import gate

            if getattr(gate, "LIVE_M_PREFILL", None) != (1, 8192):
                return None
        program = _program(layer, capacity)
    except ImportError:
        return None
    if out is None:
        out = torch.empty(
            (source.shape[0], layer.weight.shape[0]),
            dtype=torch.float32,
            device=source.device,
        )
    program(source, layer.weight, out)
    return out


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
            compilation = config.compilation_config
            if (
                compilation.splitting_ops is not None
                and _GATE_SPLITTING_OP not in compilation.splitting_ops
            ):
                compilation.splitting_ops.append(_GATE_SPLITTING_OP)
            context = compilation.static_forward_context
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
    source: torch.Tensor,
    weight: torch.Tensor,
    layer_name: LayerNameType,
    out: torch.Tensor,
) -> None:
    """Write the caller-owned logits seen by subsequent PIECEWISE graphs."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    layer = None
    if is_forward_context_available():
        context = get_forward_context()
        layer = context.no_compile_layers.get(_resolve_layer_name(layer_name))
    if layer is not None:
        if not _same_weight_view(weight, layer.weight):
            raise RuntimeError(
                "Compiled Gate weight changed; invalidate dependent graphs"
            )
        # Fall back to phase-invariant arithmetic if this op was captured
        # before the graph splitter kept it outside shared PIECEWISE graphs.
        if not (
            context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
            and torch.cuda.is_current_stream_capturing()
        ):
            if _eager_gate_prefill(layer, source, out=out) is not None:
                return
    # This op is admitted only for the SM121 FP32-weight Gate path. Original
    # unsupported-row/phase behavior casts A to FP32 before its unquantized GEMM.
    torch.mm(source.float(), weight.t(), out=out)


def _gate_dispatch_fake(source, weight, layer_name, out):
    return None


direct_register_custom_op(
    op_name="b12x_gate_fp32_storage_prefill_out",
    op_func=_gate_dispatch,
    mutates_args=["out"],
    fake_impl=_gate_dispatch_fake,
    tags=(torch.Tag.needs_exact_strides,),
)
_gate_dispatch_op = eager_bypass_custom_op(
    "b12x_gate_fp32_storage_prefill_out", _gate_dispatch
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
    # Allocate in traced code. Replay consumers use this same graph-owned
    # address while the split op writes the latest invocation's logits.
    out = torch.empty(
        (source.shape[0], layer.weight.shape[0]),
        dtype=torch.float32,
        device=source.device,
    )
    _gate_dispatch_op(source, layer.weight, layer._b12x_gate_op_name, out)
    return out
