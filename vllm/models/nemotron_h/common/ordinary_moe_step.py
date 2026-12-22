# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared ordinary MoE slices and a caller-owned PIECEWISE boundary."""

from dataclasses import dataclass
from typing import Any

import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.quantization.utils.phase_split import (
    ORDINARY_MOE_SHORT_A16_MAX_ROWS,
    mixed_moe_slice,
    mixed_moe_slices,
    padded_moe_slices,
)

from .mixed_decode_dispatch import decode_stream_resource

_FULL_STREAM = (48, 48, 0)


def _run_prefix(dispatcher, layer, hidden, residual, *streams, capturing):
    """The dispatcher's MoE block after the layer's add-RMSNorm."""
    norm, residual = layer.norm(hidden, residual)
    return dispatcher._run(layer, norm, *streams, capturing=capturing), residual


def _prefix_entry(runtime, execution, rows):
    full = execution.full
    if full is None:
        tactic = execution.tactic
        if (
            rows != 1
            or tactic.prq1_whole_fc1
            or tactic.prq1_whole_fc2
            or execution.early_packer is not None
            or tactic.routed_grid_size is not None
        ):
            return None
        return runtime._pinned_executions.get((1, 22, True))
    key = rows, 22, int(full.cue), True, False
    return full.routed.executions.get(key)


def _ready(runtime, entry):
    return (
        entry is not None
        and entry[0].state != "CLOSED"
        and entry[1].prepared is not None
        and not entry[1].prepared.closed
        and runtime._scratch_current(entry[2], capture=True)
    )


def _short_a16_ready(runtime, rows):
    from vllm.model_executor.layers.quantization.modelopt_prq import (
        _PREPARED_SHORT_A16_ROWS,
    )

    if (
        runtime.ordinary_short_a16_experts is None
        or not 1 <= rows <= ORDINARY_MOE_SHORT_A16_MAX_ROWS
    ):
        return False
    if rows in runtime.graph_sizes and rows <= runtime.decode_capacity:
        return _ready(runtime, runtime._pinned_executions.get((rows, 22, True)))
    capacity = 8 if rows <= 8 else _PREPARED_SHORT_A16_ROWS
    return _ready(
        runtime, runtime._ordinary_short_a16_executions.get((capacity, 22, True))
    )


def _suffix_ready(runtime, rows):
    if rows <= ORDINARY_MOE_SHORT_A16_MAX_ROWS:
        return _short_a16_ready(runtime, rows)
    route = runtime.routed_prefill
    if route is None or rows > runtime.prefill_rows:
        return False
    if route._retained_selected(rows, 22):
        return route._retained_interval_ready(rows)
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        _PUBLIC_ROWS,
        _RETAINED_INTERVAL_BANDS,
    )

    family = route.retained_g32_family
    if family is None and getattr(runtime, "calibrated_retained_g16", False):
        family = (256, 2304, 16)
    modes = next(
        (
            rules
            for low, high, rules in _RETAINED_INTERVAL_BANDS.get(family, ())
            if low <= rows <= high
        ),
        (),
    )
    if "retained_pad" in modes and any(
        mode == "retained_pad"
        and capacity != 1024
        and route._retained_interval_ready(capacity)
        for mode, capacity, _ in route._retained_range_strategies(rows, 22)
    ):
        return True
    selected = route._select(rows, 22) if rows in _PUBLIC_ROWS else None
    if selected is None:
        boundary = route._fused_boundary(rows, 22)
        if boundary is None:
            selected = route._select_live_range(rows, 22)
        else:
            mode, capacity = boundary
            if mode == "prefix_a16_tail":
                tail = rows - capacity
                if tail not in runtime.graph_sizes or not _ready(
                    runtime, runtime._pinned_executions.get((tail, 22, True))
                ):
                    return False
            selected = route._select(capacity, 22)
    if selected is None:
        return False
    return _ready(runtime, route._executions.get(selected[0]))


@dataclass(frozen=True)
class _Split:
    layer: Any
    spans: Any
    hidden: torch.Tensor
    residual: torch.Tensor
    dispatcher: Any = None
    execution: Any = None
    main: Any = None
    side: Any = None
    latent: Any = None
    prefix_graph: Any = None

    def run(self):
        spans = self.spans
        hi = spans.parent.logical_rows
        if spans.prefix is None:
            with mixed_moe_slice(spans, prefill=True):
                return (), self.layer._b12x_ordinary_moe_forward(
                    self.hidden[:hi], self.residual[:hi]
                )
        d = spans.prefix.logical_rows
        with mixed_moe_slice(spans, prefill=False):
            operands = self.hidden[:d], self.residual[:d]
            if self.dispatcher is None:
                left = self.layer._b12x_ordinary_moe_forward(*operands)
            elif self.prefix_graph is None:
                left = _run_prefix(
                    self.dispatcher,
                    self.layer,
                    *operands,
                    self.execution,
                    self.main,
                    self.side,
                    self.latent,
                    capturing=False,
                )
            else:
                left = self.prefix_graph.replay(*operands)
        with mixed_moe_slice(spans, prefill=True):
            right = self.layer._b12x_ordinary_moe_forward(
                self.hidden[d:hi], self.residual[d:hi]
            )
            return left, right


def _select(layer, hidden, residual):
    if (
        residual is None
        or not is_forward_context_available()
        or not hidden.is_cuda
        or hidden.ndim != 2
        or hidden.shape[1] != 4096
        or hidden.dtype != torch.bfloat16
        or residual.shape != hidden.shape
        or residual.dtype != hidden.dtype
        or residual.device != hidden.device
        or not hidden.is_contiguous()
        or not residual.is_contiguous()
        or hidden.data_ptr() % 16
        or residual.data_ptr() % 16
        or hidden.untyped_storage().data_ptr() == residual.untyped_storage().data_ptr()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    dispatcher = layer._b12x_mixed_prefix_dispatch
    runtime = getattr(layer.mixer.experts.routed_experts.quant_method, "runtime", None)
    if runtime is None or runtime.device != hidden.device:
        return None
    main = torch.cuda.current_stream(hidden.device)
    if decode_stream_resource(main, hidden.device) != _FULL_STREAM:
        return None
    spans = mixed_moe_slices(hidden.shape[0])
    if spans is None:
        spans = padded_moe_slices(hidden.shape[0])
        if spans is not None and _suffix_ready(runtime, spans.suffix.logical_rows):
            return _Split(layer, spans, hidden, residual)
        return None
    if (
        spans.suffix.logical_rows <= ORDINARY_MOE_SHORT_A16_MAX_ROWS
        or not _suffix_ready(runtime, spans.suffix.logical_rows)
    ):
        return None
    assert spans.prefix is not None
    rows = spans.prefix.logical_rows
    exact = _exact_mixed_prefix(
        layer, spans, hidden, residual, runtime, main, dispatcher, rows
    )
    if exact is not None:
        return exact
    if _short_a16_ready(runtime, rows):
        return _Split(layer, spans, hidden, residual)
    return None


def _exact_mixed_prefix(
    layer, spans, hidden, residual, runtime, main, dispatcher, rows
):
    if (
        dispatcher is None
        or dispatcher.runtime is not runtime
        or rows not in runtime.graph_sizes
        or rows > runtime.decode_capacity
    ):
        return None
    execution = dispatcher.executions.get((_FULL_STREAM, rows))
    streams = dispatcher.streams.get(_FULL_STREAM)
    if execution is None or streams is None:
        return None
    entry = _prefix_entry(runtime, execution, rows)
    if not _ready(runtime, entry):
        return None
    side, latent = streams
    if main == side or (
        execution.tactic.separate_latent_stream and (latent is None or main == latent)
    ):
        return None
    latent = latent if execution.tactic.separate_latent_stream else None
    graph = layer._b12x_mixed_prefix_graphs.get(rows)
    if graph is not None and not graph.matches(execution, entry, main, side, latent):
        graph = None
    return _Split(
        layer, spans, hidden, residual, dispatcher, execution, main, side, latent, graph
    )


def _copy(dst, tensor):
    assert (
        dst.shape == tensor.shape
        and dst.dtype == tensor.dtype
        and dst.device == tensor.device
    )
    if dst.data_ptr() != tensor.data_ptr() or dst.stride() != tensor.stride():
        dst.copy_(tensor)


def raw_step(layer, hidden, residual):
    if not layer._b12x_ordinary_moe_raw or not is_forward_context_available():
        return None
    context = get_forward_context()
    mode = context.cudagraph_runtime_mode
    if (
        mode != CUDAGraphMode.NONE
        or not getattr(context.host_token_partition, "ordinary_moe_spans", False)
        or (layer._b12x_mixed_prefix_dispatch is None and not context.skip_compiled)
    ):
        return None
    selected = _select(layer, hidden, residual)
    if selected is None:
        return None
    left, right = selected.run()
    valid = selected.spans.parent.logical_rows
    decode = (
        selected.spans.prefix.logical_rows if selected.spans.prefix is not None else 0
    )
    if valid == hidden.shape[0]:
        assert decode
        output = torch.cat((left[0], right[0]), dim=0)
    else:
        output = torch.empty_like(hidden)
        if decode:
            _copy(output[:decode], left[0])
        _copy(output[decode:valid], right[0])
        output[valid:].zero_()
    if decode:
        _copy(residual[:decode], left[1])
    _copy(residual[decode:valid], right[1])
    if valid != hidden.shape[0]:
        residual[valid:].zero_()
    return output, residual
