# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-invocation caller destination for serial retained PRQ prefill.

This scope owns no weights or cross-call buffers. Python capture records the
same supplied addresses consumed on replay. Mixed/decode/parallel callers keep
functional results; model/weight/scratch validation stays with the real owner.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

_CURRENT = ContextVar("prq_caller_outputs", default=None)


def _descriptor(value):
    return (
        value.data_ptr(),
        tuple(value.shape),
        tuple(value.stride()),
        value.dtype,
        value.device,
    )


def _overlap(left, right):
    # Conservatively reject aliases anywhere in either backing storage.
    a, b = left.untyped_storage(), right.untyped_storage()
    return (
        left.device == right.device
        and a.data_ptr() < b.data_ptr() + b.nbytes()
        and b.data_ptr() < a.data_ptr() + a.nbytes()
    )


@dataclass(frozen=True)
class _Destination:
    runtime: object
    source_descriptor: tuple
    output: torch.Tensor
    output_descriptor: tuple
    shared_weight: object | None = None
    shared_output: torch.Tensor | None = None
    shared_descriptor: tuple | None = None


_L70_NATIVE_PACKET_MIDDLE_ROWS = (2048, 4096)
_L70_NATIVE_PACKET_CALLER_ROWS = (1024, *_L70_NATIVE_PACKET_MIDDLE_ROWS, 8192)
_L70_NATIVE_PACKET_DOWN_PREFIX = ".layers.70.mixer.shared_experts.down_proj"


def _l70_native_packet_shared_bank(shared, source, destination):
    """Use the pre-existing exact native packet's prepared Down output."""
    from vllm.model_executor.kernels.linear.nvfp4 import b12x_prefill
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    layer = getattr(shared, "_layer", None)
    up_proj = getattr(layer, "up_proj", None)
    down_proj = getattr(layer, "down_proj", None)
    method = getattr(down_proj, "quant_method", None)
    rows = source.shape[0]
    item = (getattr(method, "_native_shared_up_packets", None) or {}).get(rows)
    if destination is None or item is None or not method._native_shared_up_ready:
        return None
    if (
        destination.shape != (rows, 4096)
        or destination.dtype != source.dtype
        or destination.device != source.device
        or not destination.is_contiguous()
        or destination.data_ptr() % 16
        or not is_workspace_manager_initialized()
    ):
        return None
    packet, up, plan, up_prepared, down_prepared, bank, activation = item
    down = method.runtime
    if (
        method._native_shared_up_proj() is not up_proj
        or getattr(down_proj, "_prq_relu2_down_prefill", False) is not True
        or up.plan.prepared is not up_prepared
        or plan.prepared is not down_prepared
        or up_prepared.closed
        or down_prepared.closed
        or down.packed is not bank
        or down.activation_scale is not activation
        or (bank.codec, bank.in_features, bank.out_features, bank.prq_sf_domain)
        != ("prq3", 5376, 4096, "raw_signed")
        or bank.w2s_alpha is not None
        or packet.rows != rows
        or packet.down.query.output_mode != "provided"
        or packet.down.query.workspace_form != "provided"
    ):
        return None
    transform = "relu2_cuda_then_bf16_v1"
    if rows in _L70_NATIVE_PACKET_MIDDLE_ROWS:
        prefix = getattr(method, "prefix", "")
        if (
            not prefix.endswith(_L70_NATIVE_PACKET_DOWN_PREFIX)
            or getattr(up_proj, "prefix", "") != prefix.removesuffix("down_proj") + "up_proj"
            or getattr(down_proj, "prefix", "") != prefix
            or rows not in method._native_shared_up_packet_middles
            or down.plans.get(False) is not plan
            or down_prepared.state.resolve_rows(rows) is not packet.down
            or packet.down.input_transform != "identity"
            or packet.down.query.activation_mode != "quantized"
            or (packet.down.query.num_tokens, packet.down.query.expected_m) != (8192, None)
        ):
            return None
    elif (
        down.prefill_relu2_roles.get((rows, transform)) is not plan
        or packet.down.input_transform != transform
    ):
        return None
    manager = current_workspace_manager()
    arena = manager._current_workspaces[manager._get_workspace_id()]
    native = b12x_prefill._A4_ARENAS.get(down.device)
    if arena is None or native is None:
        return None
    protected = (
        arena,
        native[0],
        up.weight.values,
        up.weight.scale_mma,
        up.weight.global_scale,
        up.activation_scale,
        bank.values,
        bank.metadata,
        bank.weight_scale_2,
        activation,
    )
    if any(_overlap(destination, tensor) for tensor in protected):
        return None
    return bank


def _paired_native_shared_bank(shared, source, destination):
    """Find the existing quantized NVFP4/G16 Down with a provided output."""
    if destination is None:
        return None
    from vllm.model_executor.kernels.linear.nvfp4 import b12x_prefill

    layer = getattr(shared, "_layer", None)
    up = getattr(getattr(layer, "up_proj", None), "b12x_nvfp4_packed_weight", None)
    down = getattr(layer, "down_proj", None)
    weight = getattr(down, "b12x_nvfp4_packed_weight", None)
    activation = getattr(down, "_b12x_shared_prefill_activation_scale", None)
    arena = b12x_prefill._A4_ARENAS.get(source.device)
    if up is None or weight is None or activation is None or arena is None:
        return None
    owners = getattr(down, "_b12x_shared_prefill_owners", None) or {}
    rows = source.shape[0]
    for owner in owners.values():
        query = owner.plan.query
        if (
            owner.closed or owner.weight is not weight or owner.activation_scale is not activation
            or query.expected_m != rows or query.num_tokens != rows
            or query.activation_mode != "quantized"
            or query.output_mode != "provided" or query.workspace_form != "provided"
            or owner.plan.prepared is None or owner.plan.prepared.closed
            or arena[0].numel() < owner.required
        ):
            continue
        protected = (
            arena[0], activation, up.values, up.scale_mma, up.global_scale,
            weight.values, weight.scale_mma, weight.global_scale,
        )
        if not any(_overlap(destination, value) for value in protected):
            return weight
    return None

def _calibrated_prq_packet_shared_bank(shared, source, destination):
    """Join the actual warmed PRQ pair and its caller-provided Down output."""
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

    if (
        destination is None or source is None or tuple(source.shape) != (8192, 4096)
        or source.dtype != torch.bfloat16 or not source.is_contiguous() or source.data_ptr() % 16
        or not is_workspace_manager_initialized()
    ):
        return None
    layer = getattr(shared, "_layer", None)
    up_proj, down_proj = (getattr(layer, name, None) for name in ("up_proj", "down_proj"))
    method = getattr(down_proj, "quant_method", None)
    packet = (getattr(method, "_calibrated_shared_packets", None) or {}).get(8192)
    if packet is None or getattr(method, "_native_shared_up_packets", None):
        return None
    up_bound = getattr(method, "_shared_packet_up_proj", None)
    activation = getattr(method, "_shared_relu2_startup_binding", None)
    if up_bound is None or up_bound() is not up_proj or activation is None or activation[0]() is not down_proj:
        return None
    if activation[1]() is None or getattr(down_proj, "_prq_relu2_down_prefill", False) is not True:
        return None
    pair, up_plan, down_plan, up_bank, down_bank, up_scale, down_scale = packet
    up = getattr(getattr(up_proj, "quant_method", None), "runtime", None)
    down = getattr(method, "runtime", None)
    if up is None or down is None:
        return None
    transform = "relu2_cuda_then_bf16_v1"
    if (
        source.device != up.device or up.device != down.device or pair.rows != 8192
        or up.plans.get(False) is not up_plan
        or down.prefill_relu2_roles.get((8192, transform)) is not down_plan
        or up.packed is not up_bank or down.packed is not down_bank
        or up.activation_scale is not up_scale or down.activation_scale is not down_scale
        or up_bank.codec != "prq3" or down_bank.codec not in ("prq3", "prq3_g16")
        or getattr(up_proj, "bias", None) is not None or getattr(down_proj, "bias", None) is not None
        or not up._prefill_capture_selected(8192) or not down._prefill_capture_selected(8192)
    ):
        return None
    for plan, prepared, recipe, k, n, expected_transform in (
        (up_plan, pair.up, up_bank.codec, 4096, 5376, "identity"),
        (down_plan, pair.down, down_bank.codec, 5376, 4096, transform),
    ):
        if plan.prepared is None or plan.prepared.closed or plan.prepared.state.resolve_rows(8192) is not prepared:
            return None
        query = prepared.query
        if (
            (query.in_features, query.padded_in_features, query.out_features) != (k, k, n)
            or query.recipe != recipe or query.num_tokens != 8192 or query.expected_m not in (None, 8192)
            or query.activation_mode != "quantized" or query.output_mode != "provided" or query.workspace_form != "provided"
            or query.global_scale_kind != "multiplier" or not query.activation_scale_available
            or prepared.input_transform != expected_transform or prepared.prq_sf_domain != "raw_signed"
            or prepared.dense.lowering.sm_count != 48
        ):
            return None
    manager = current_workspace_manager()
    arena = manager._current_workspaces[manager._get_workspace_id()]
    if arena is None:
        return None
    protected = (arena, source, up_bank.values, up_bank.metadata, up_bank.weight_scale_2, up_scale,
                 down_bank.values, down_bank.metadata, down_bank.weight_scale_2, down_scale)
    if any(_overlap(destination, tensor) for tensor in protected if tensor is not None):
        return None
    return down_bank


def _destination(
    layer, source, router_logits, shared_input, input_ids, out, shared_out
):
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        pure_prefill_proven,
    )

    runtime = getattr(
        getattr(getattr(layer, "routed_experts", None), "quant_method", None),
        "runtime",
        None,
    )
    parallel = getattr(getattr(layer, "moe_config", None), "moe_parallel_config", None)
    shared = getattr(layer, "shared_experts", None)
    existing = getattr(runtime, "calibrated_retained_g16", False) or getattr(
        runtime, "staged_n_major_g32", False
    )
    supported_rows = (1024, 8192) if existing else (1024, 2048, 4096, 8192)
    shared_middle = bool(
        getattr(runtime, "staged_n_major_g32", False)
        and source.ndim == 2
        and (
            source.shape[0],
            getattr(
                getattr(runtime, "routed_prefill", None), "retained_g32_family", None
            ),
        )
        in ((2048, (320, 2048, 32)), (4096, (320, 2048, 32)), (4096, (512, 2304, 32)))
    )
    if (
        runtime is None
        or getattr(runtime, "routed_prefill", None) is None
        or getattr(runtime, "hidden", None) != 1024
        or source.ndim != 2
        or (source.shape[0] not in supported_rows and not shared_middle)
        or source.shape[1] != 1024
        or source.dtype != torch.bfloat16
        or not source.is_contiguous()
        or source.data_ptr() % 16
        or not pure_prefill_proven(source.shape[0])
        or parallel is None
        or any(
            getattr(parallel, name, None) != 1
            for name in ("tp_size", "pcp_size", "dp_size", "ep_size", "sp_size")
        )
        or getattr(layer, "do_naive_dispatch_combine", True)
        or (
            shared is not None
            and (
                not getattr(shared, "on_main_stream", False)
                or getattr(shared, "enable_dbo", True)
            )
        )
    ):
        return None
    if (
        out.shape != source.shape
        or out.dtype != source.dtype
        or out.device != source.device
        or not out.is_contiguous()
        or out.data_ptr() % 16
    ):
        return None
    operands = (source, router_logits, shared_input, input_ids, shared_out)
    if any(value is not None and _overlap(out, value) for value in operands):
        return None
    if shared_middle:
        prefill = runtime.routed_prefill
        rows = source.shape[0]
        top_k = getattr(layer.moe_config, "experts_per_token", None)
        if (
            top_k != 22
            or not prefill._retained_selected(rows, top_k)
            or prefill._retained_numerical_recipe(rows) is not None
        ):
            return None

        def routed_lease():
            family = prefill.retained_g32_family
            entry = prefill._retained_executions.get(prefill._retained_key(rows, None))
            if entry is None:
                return None
            owner, scratch = entry
            if (
                owner.closed
                or owner.family != family
                or owner.spec.rows != rows
                or owner.numerical_recipe is not None
                or owner.sum_launcher is None
                or not runtime._scratch_current(scratch, capture=True)
                or any(
                    _overlap(out, tensor)
                    for tensor in (*scratch, *owner.weights.tensors())
                )
            ):
                return None
            return runtime

        routed = routed_lease()
        routed_only = (
            None
            if routed is None
            else _Destination(routed, _descriptor(source), out, _descriptor(out))
        )
        if (rows, prefill.retained_g32_family) == (4096, (512, 2304, 32)):
            if routed_only is None or shared_out is None or shared_input is None:
                return routed_only
            if (
                tuple(shared_input.shape) != (4096, 4096)
                or shared_input.dtype != source.dtype
                or shared_input.device != source.device
                or not shared_input.is_contiguous()
                or shared_input.data_ptr() % 16
                or tuple(shared_out.shape) != (4096, 4096)
                or shared_out.dtype != source.dtype
                or shared_out.device != source.device
                or not shared_out.is_contiguous()
                or shared_out.data_ptr() % 16
                or any(
                    _overlap(shared_out, value)
                    for value in (source, router_logits, shared_input, input_ids, out)
                    if value is not None
                )
            ):
                return routed_only

            owner = getattr(shared, "_layer", None)
            up = getattr(owner, "up_proj", None)
            down = getattr(owner, "down_proj", None)
            native_up = getattr(up, "b12x_nvfp4_packed_weight", None)
            method = getattr(down, "quant_method", None)
            down_runtime = getattr(method, "runtime", None)
            bank = getattr(down_runtime, "packed", None)
            if (
                native_up is None
                or (native_up.in_features, native_up.out_features) != (4096, 5376)
                or (getattr(method, "_calibrated_shared_packets", None) or {}).get(rows)
                is not None
                or bank is None
                or (bank.codec, bank.in_features, bank.out_features)
                != ("prq3", 5376, 4096)
                or bank.w2s_alpha is not None
                or bank.weight_scale_2 is None
                or bank.prq_sf_domain != "raw_signed"
                or not down_runtime._prefill_capture_selected(rows)
            ):
                return routed_only

            plan = down_runtime.plans.get(False)
            prepared = None if plan is None else plan.prepared
            if prepared is None or prepared.closed:
                return routed_only
            resolved = prepared.state.resolve_rows(rows)
            query = resolved.query
            if (
                resolved.input_transform != "identity"
                or query.activation_mode != "quantized"
                or query.output_mode != "provided"
                or query.workspace_form != "provided"
                or not query.activation_scale_available
                or query.global_scale_kind != "multiplier"
            ):
                return routed_only

            from vllm.v1.worker.workspace import (
                current_workspace_manager,
                is_workspace_manager_initialized,
            )

            if not is_workspace_manager_initialized():
                return routed_only
            manager = current_workspace_manager()
            arena = manager._current_workspaces[manager._get_workspace_id()]
            retained_owner, routed_scratch = prefill._retained_executions[
                prefill._retained_key(rows, None)
            ]
            protected = (
                arena,
                *routed_scratch,
                *retained_owner.weights.tensors(),
                bank.values,
                bank.metadata,
                bank.weight_scale_2,
                down_runtime.activation_scale,
                native_up.values,
                native_up.scale_mma,
                native_up.global_scale,
            )
            if arena is None or any(
                _overlap(shared_out, tensor)
                for tensor in protected
                if tensor is not None
            ):
                return routed_only
            return _Destination(
                routed,
                _descriptor(source),
                out,
                _descriptor(out),
                bank,
                shared_out,
                _descriptor(shared_out),
            )
        if (rows, prefill.retained_g32_family) != (4096, (320, 2048, 32)):
            return routed_only
        owner = getattr(shared, "_layer", None)
        up = getattr(owner, "up_proj", None)
        down = getattr(owner, "down_proj", None)
        method = getattr(down, "quant_method", None)
        selected = (getattr(method, "_calibrated_shared_packets", None) or {}).get(4096)
        if selected is None or shared_out is None:
            return routed_only
        pair, up_plan, down_plan, up_bank, down_bank, up_ag, down_ag = selected
        up_runtime = getattr(getattr(up, "quant_method", None), "runtime", None)
        down_runtime = getattr(method, "runtime", None)
        if (
            up_runtime is None
            or down_runtime is None
            or pair.rows != 4096
            or up_runtime.capacity != 8192
            or up_runtime.plans.get(False) is not up_plan
            or down_runtime.plans.get(False) is not down_plan
            or up_runtime.packed is not up_bank
            or down_runtime.packed is not down_bank
            or up_runtime.activation_scale is not up_ag
            or down_runtime.activation_scale is not down_ag
            or (up_bank.codec, down_bank.codec) != ("prq3_g16", "prq3")
            or (pair.up.query.recipe, pair.down.query.recipe) != ("prq3_g16", "prq3")
            or pair.up.query.num_tokens != 8192
            or pair.up.query.expected_m is not None
            or pair.down.input_transform != "identity"
            or shared_out.shape != (4096, 4096)
            or shared_out.dtype != torch.bfloat16
            or shared_out.device != source.device
            or not shared_out.is_contiguous()
            or shared_out.data_ptr() % 16
            or any(
                value is not None and _overlap(shared_out, value)
                for value in (source, router_logits, shared_input, input_ids, out)
            )
        ):
            return routed_only
        return _Destination(
            routed,
            _descriptor(source),
            out,
            _descriptor(out),
            down_bank,
            shared_out,
            _descriptor(shared_out),
        )
    g128_reads = ()
    native_pair = False
    paired_raw = False
    expected_shared_codec = None
    paired_premapped_8k = False
    l70_packet = False
    if not existing:
        prefill = runtime.routed_prefill
        rows = source.shape[0]
        top_k = getattr(layer.moe_config, "experts_per_token", None)
        if (
            top_k != 22
            or not getattr(prefill, "_view_checked", False)
            or getattr(prefill, "calibration", None) is None
        ):
            return None
        geometry = prefill._geometry()
        selected_role = prefill._calibrated_role(rows, top_k)
        native_pair = (geometry, selected_role) == ((384, 1024, 2048), "calibrated_row_a4_p1_dual32_raw_e384_i2048_v50")
        paired_raw = native_pair or (
            rows in (2048, 4096)
            and (geometry, selected_role) == ((256, 1024, 1536), "calibrated_row_a4_p1_dual32_raw_e256_i1536_v50")
        )
        if geometry == (384, 1024, 2048) and rows not in (1024, 8192) and not native_pair:
            return None
        if geometry == (448, 1024, 2560) and rows not in (1024, 8192):
            return None
        if geometry == (448, 1024, 2304) and rows not in (1024, 8192):
            return None
        expected = {
            (448, 1024, 2304): ("calibrated_nmajor_i2304_unit_g_drain_v1", None),
            (448, 1024, 2560): ("calibrated_nmajor_e448_i2560_drain_v1", "prq3"),
            (384, 1024, 2048): ("calibrated_nmajor_i2048_unit_g_drain_v1", "prq3"),
            (256, 1024, 2048): ("calibrated_nmajor_i2048_unit_g_drain_v1", "prq3"),
            (256, 1024, 2304): ("calibrated_nmajor_i2304_unit_g_drain_v1", "prq2_g16"),
            (320, 1024, 2560): ("calibrated_nmajor_e320_i2560_unit_g_drain_v1", "prq3"),
        }.get(geometry)
        if geometry == (256, 1024, 1536) and rows in _L70_NATIVE_PACKET_CALLER_ROWS:
            expected = ("calibrated_row_a4_p1_dual32_raw_e256_i1536_v50", "prq3")
            l70_packet = True
        if paired_raw and not l70_packet:
            expected = (selected_role, None)
        if expected is None:
            return None
        paired_premapped_8k = (
            rows == 8192
            and geometry == (256, 1024, 2048)
            and selected_role == "calibrated_row_a4_p1_dual32_premapped_fullk_v214"
        )
        role, expected_shared_codec = (
            ("calibrated_row_a4_p1_dual32_premapped_fullk_v214", "prq3_g16")
            if paired_premapped_8k
            else expected
        )
        if selected_role != role:
            return None
        key = (rows, top_k, role, id(prefill._view))
        owner = prefill._executions.get(key)
        if owner is None:
            return None
        session, execution, scratch = owner
        if (
            session.state == "CLOSED"
            or execution.prepared is None
            or execution.prepared.closed
            or not runtime._scratch_current(scratch, capture=True)
        ):
            return None
        if paired_premapped_8k and (
            not execution.override.prq_row_a4_premapped
            or execution.override.prq1_paired_atomic_w1
            or not execution.query.prq_w2s
            or not execution.query.prq_static_input
            or execution.query.w4a16_scale_format != "prq1_r128"
            or execution.query.prq_a4_scale_domain != "raw_signed"
        ):
            return None
        if (l70_packet or paired_raw) and (
            execution.override.prq_row_a4_premapped
            or execution.override.prq1_paired_atomic_w1
            or not execution.query.prq_w2s
            or not execution.query.prq_static_input
            or execution.query.w4a16_scale_format != "prq1_r128"
            or execution.query.prq_a4_scale_domain != "raw_signed"
        ):
            return None
        bank = prefill._view.selected_experts._impl
        g128_reads = (
            *scratch,
            bank.w1_fp4,
            bank.w1_blockscale,
            bank.w1_alphas,
            bank.a1_gscale,
            bank.w2_fp4,
            bank.w2_blockscale,
            bank.w2_alphas,
            bank.a2_gscale,
        )
        if any(_overlap(out, tensor) for tensor in g128_reads if tensor is not None):
            return None
    shared_weight = getattr(
        getattr(getattr(shared, "_layer", None), "down_proj", None),
        "b12x_nvfp4_packed_weight",
        None,
    )
    if shared_weight is None:
        down = getattr(getattr(shared, "_layer", None), "down_proj", None)
        dense_runtime = getattr(getattr(down, "quant_method", None), "runtime", None)
        packed = getattr(dense_runtime, "packed", None)
        if (
            packed is not None
            and getattr(packed, "codec", None) in ("prq2_g16", "prq3_g16", "prq3")
            and (
                getattr(dense_runtime, "outputs", None),
                getattr(dense_runtime, "k", None),
            )
            == (4096, 5376)
        ):
            shared_weight = packed
    if native_pair:
        shared_weight = _paired_native_shared_bank(shared, source, shared_out)
    elif l70_packet:
        if rows in _L70_NATIVE_PACKET_MIDDLE_ROWS and (
            shared_input is None
            or tuple(shared_input.shape) != (rows, 4096)
            or shared_input.dtype != source.dtype
            or shared_input.device != source.device
            or not shared_input.is_contiguous()
            or shared_input.data_ptr() % 16
        ):
            shared_weight = None
        else:
            shared_weight = _l70_native_packet_shared_bank(shared, source, shared_out)
    elif paired_raw:
        shared_weight = None
    elif paired_premapped_8k:
        down = getattr(getattr(shared, "_layer", None), "down_proj", None)
        method = getattr(down, "quant_method", None)
        layer_owner = getattr(shared, "_layer", None)
        up = getattr(layer_owner, "up_proj", None)
        prefix = getattr(down, "prefix", "")
        if (
            prefix.endswith(".layers.59.mixer.shared_experts.down_proj")
            and getattr(up, "prefix", "") == prefix.removesuffix("down_proj") + "up_proj"
            and shared_input is not None
            and tuple(shared_input.shape) == (8192, 4096)
            and shared_input.dtype == source.dtype
            and shared_input.device == source.device
            and shared_input.is_contiguous()
            and shared_input.data_ptr() % 16 == 0
        ):
            # Keep the exact original native Down query and prepared arena.
            from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

            shared_weight = None
            if shared_out is not None and is_workspace_manager_initialized():
                manager = current_workspace_manager()
                arena = manager._current_workspaces[manager._get_workspace_id()]
                if arena is not None and not _overlap(shared_out, arena):
                    shared_weight = _paired_native_shared_bank(shared, source, shared_out)
            expected_shared_codec = None
        elif getattr(method, "prefix", "").endswith(".layers.65.mixer.shared_experts.down_proj"):
            packet_bank = _l70_native_packet_shared_bank(shared, source, shared_out)
            if packet_bank is not None:
                packet = method._native_shared_up_packets[rows][0]
                if packet.down.query.activation_mode == "quantized":
                    shared_weight = packet_bank
                    expected_shared_codec = "prq3"
    elif (
        not existing
        and rows == 8192
        and geometry in ((256, 1024, 2048), (256, 1024, 2304))
        and getattr(shared_weight, "codec", None) != expected_shared_codec
    ):
        packet_bank = _calibrated_prq_packet_shared_bank(shared, shared_input, shared_out)
        if packet_bank is not None:
            shared_weight, expected_shared_codec = packet_bank, packet_bank.codec
    shared_destination = shared_out
    if (
        shared_weight is None
        or shared_destination is None
        or (shared_weight.out_features, shared_weight.in_features) != (4096, 5376)
        or tuple(shared_destination.shape) != (source.shape[0], 4096)
        or shared_destination.dtype != torch.bfloat16
        or shared_destination.device != source.device
        or not shared_destination.is_contiguous()
        or shared_destination.data_ptr() % 16
        or (
            not existing
            and getattr(shared_weight, "codec", None) != expected_shared_codec
        )
        or any(
            _overlap(shared_destination, tensor)
            for tensor in g128_reads
            if tensor is not None
        )
        or any(
            value is not None and _overlap(shared_destination, value)
            for value in (source, router_logits, shared_input, input_ids, out)
        )
    ):
        shared_weight, shared_destination = None, None
    return _Destination(
        runtime,
        _descriptor(source),
        out,
        _descriptor(out),
        shared_weight,
        shared_destination,
        None if shared_destination is None else _descriptor(shared_destination),
    )


@contextmanager
def caller_outputs(
    layer, source, router_logits, shared_input, input_ids, out, shared_out
):
    """Mask outer scopes even for unsupported nested calls; reset on failure."""
    destination = _destination(
        layer, source, router_logits, shared_input, input_ids, out, shared_out
    )
    token = _CURRENT.set(destination)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def routed_output(runtime, source):
    """Return only this runtime's exact current call destination, or None."""
    destination = _CURRENT.get()
    if (
        destination is None
        or destination.runtime is not runtime
        or destination.source_descriptor != _descriptor(source)
    ):
        return None
    if destination.output_descriptor != _descriptor(destination.output):
        raise RuntimeError("PRQ caller output storage/descriptor changed during call")
    return destination.output


def shared_output(weight, source):
    """Only the exact supported Down of this serial layer call may consume it."""
    destination = _CURRENT.get()
    if (
        destination is None
        or destination.shared_weight is not weight
        or destination.shared_output is None
        or source.ndim != 2
        or tuple(source.shape) != (destination.output.shape[0], 5376)
        or source.dtype != torch.bfloat16
        or source.device != destination.shared_output.device
    ):
        return None
    if destination.shared_descriptor != _descriptor(destination.shared_output):
        raise RuntimeError(
            "PRQ shared caller output storage/descriptor changed during call"
        )
    return destination.shared_output


def same_output(value, output):
    """Recognize an exact returned view, never a partial/strided alias."""
    return value is output or (
        isinstance(value, torch.Tensor) and _descriptor(value) == _descriptor(output)
    )
