# SPDX-License-Identifier: Apache-2.0
"""A stock-BF16 norm and calibrated Shared Up packet at one compiler boundary."""

from weakref import ref

import torch

from vllm.forward_context import get_forward_context
from vllm_bolt36.quant.b12x_prefill import prepare_native_norm_up
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op


_OP = "prq_calibrated_norm_packet"
_SPLIT = f"vllm::{_OP}"


def _packet_bytes(capacity):
    # PRQ2/G16, K4096. SFA and alpha start at the prepared capacity's offsets.
    return capacity * (2048 + 256) + 256


def _worker_packet_view(source, capacity):
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    size = _packet_bytes(capacity)
    if is_workspace_manager_initialized():
        manager = current_workspace_manager()
        workspace = manager._current_workspaces[manager._get_workspace_id()]
        if (
            workspace is not None
            and workspace.device == source.device
            and workspace.dtype == torch.uint8
            and workspace.ndim == 1
            and workspace.is_contiguous()
            and workspace.numel() >= size
        ):
            return workspace[:size]
    # This view is never read when the stock path publishes a false ticket.
    return source.new_empty((size,), dtype=torch.uint8)


def _prepared(decoder, hidden, residual, weight):
    from vllm.ir import ops

    norm = decoder.norm
    if (
        hidden.ndim != 2
        or hidden.shape[1] != 4096
        or hidden.shape[0] not in (1024, 2048, 4096, 8192)
        or (
            decoder._b12x_calibrated_norm_layer_idx == 23
            and hidden.shape[0] not in (1024, 8192)
        )
        or tuple(residual.shape) != tuple(hidden.shape)
        or tuple(weight.shape) != (4096,)
        or norm.variance_epsilon != 1e-5
        or not norm.pass_weight_add
        or norm.variance_size_override is not None
        or any(
            t.dtype != torch.bfloat16
            or t.device != hidden.device
            or not t.is_contiguous()
            or t.data_ptr() % 16
            for t in (hidden, residual, weight)
        )
    ):
        return None
    provider = ops.fused_add_rms_norm.dispatch(hidden, residual, weight, 1e-5, None)
    if provider.provider != "vllm_c":
        return None
    shared = decoder.mixer.shared_experts
    lease = prepare_native_norm_up(
        shared.down_proj, shared.up_proj, hidden, shared.act_fn
    )
    if lease is None:
        return None
    capacity = decoder._b12x_calibrated_norm_capacity
    query = lease.pair.packet.up.query
    if (
        query.num_tokens != capacity
        or query.expected_m not in (None, hidden.shape[0])
        or lease.up_work.numel() != _packet_bytes(capacity)
    ):
        return None
    packet = lease.input
    operands = (
        hidden,
        residual,
        weight,
        packet.q,
        packet.scales,
        packet.activation_scale,
        packet.weight_scale,
        packet.alpha,
    )
    spans = tuple(
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in operands
    )
    if decoder._b12x_calibrated_norm_spans != spans:
        ordering = sorted(spans)
        if any(left[1] > right[0] for left, right in zip(ordering, ordering[1:])):
            return None
        decoder._b12x_calibrated_norm_spans = spans
    return lease, tuple(low for low, _ in spans)


def _run(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    prefix: str,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    runner = get_forward_context().no_compile_layers.get(prefix)
    reference = getattr(runner, "_b12x_calibrated_norm_decoder", None)
    decoder = reference() if reference is not None else None
    if decoder is None or decoder.mixer.experts is not runner:
        raise RuntimeError(
            "calibrated norm decoder no longer belongs to the compiled model"
        )
    norm = decoder.norm
    if (
        weight.data_ptr() != norm.weight.data_ptr()
        or capacity != decoder._b12x_calibrated_norm_capacity
    ):
        raise RuntimeError(
            "calibrated norm bank or prepared capacity changed after compilation"
        )
    module = decoder._b12x_calibrated_norm_module
    selected = (
        _prepared(decoder, hidden, residual, weight) if module is not None else None
    )
    if selected is None:
        normalized, carried = norm(hidden, residual)
        return (
            normalized,
            carried,
            _worker_packet_view(hidden, capacity),
            torch.tensor(False, device="cpu"),
        )
    lease, arguments = selected
    module.launch_rows(
        *arguments, norm.variance_epsilon, lease.input.stream, lease.pair.packet.rows
    )
    return hidden, residual, lease.up_work, torch.tensor(True, device="cpu")


def _fake(hidden, residual, weight, prefix, capacity):
    return (
        torch.empty_like(hidden),
        torch.empty_like(residual),
        hidden.new_empty((_packet_bytes(capacity),), dtype=torch.uint8),
        torch.empty((), dtype=torch.bool, device="cpu"),
    )


direct_register_custom_op(
    _OP,
    _run,
    mutates_args=["hidden", "residual"],
    fake_impl=_fake,
    tags=(torch.Tag.needs_exact_strides,),
)
calibrated_norm_packet = eager_bypass_custom_op(_OP, _run)


def register_calibrated_norm_moe(decoder):
    """Register the stock CUDA norm before the first model compilation."""
    from vllm.config import get_current_vllm_config
    from vllm_bolt36.quant.modelopt_prq_prefill import (
        ordinary_prefill_device,
    )

    layer = decoder._b12x_calibrated_norm_layer_idx
    if layer not in (5, 23):
        return
    recipe = "prq2_g16" if layer == 5 else "prq3_g16"
    capacities = (1024, 8192) if layer == 5 else (8192,)
    mixer = decoder.mixer
    shared = mixer.shared_experts
    if (
        shared is None
        or mixer.is_sequence_parallel
        or mixer.tp_size != 1
        or mixer.ep_size != 1
    ):
        return
    up = getattr(shared.up_proj.quant_method, "runtime", None)
    q8 = mixer.fc2_latent_proj
    peer = getattr(shared.down_proj, "_b12x_shared_packet_up_proj", None)
    if (
        up is None
        or not up.shared_prefill_capture
        or up.capacity not in capacities
        or up.packed.codec != recipe
        or up.packed.prq_sf_domain != "raw_signed"
        or up.packed.w2s_alpha is not None
        or (up.k, up.outputs) != (4096, 5376)
        or not ordinary_prefill_device(up.device)
        or not getattr(q8, "_b12x_q8_output_join_compiled_capable", False)
        or peer is None
        or peer() is not shared.up_proj
        or decoder.norm.variance_epsilon != 1e-5
        or not decoder.norm.pass_weight_add
        or decoder.norm.variance_size_override is not None
    ):
        return
    config = get_current_vllm_config()
    parallel = config.parallel_config
    if (
        parallel.use_sequence_parallel_moe
        or parallel.enable_eplb
        or parallel.data_parallel_size != 1
    ):
        return
    compilation = config.compilation_config
    if (
        compilation.splitting_ops is None
        and getattr(compilation.cudagraph_mode, "name", "NONE") != "NONE"
    ):
        return
    from vllm_bolt36.quant.modelopt_prq import (
        _prq_moe_shared_entry,
    )

    runner = mixer.experts
    if (
        runner._forward_entry is not _prq_moe_shared_entry
        or compilation.use_inductor_graph_partition
        or runner.shared_experts is None
        or not runner.shared_experts.on_main_stream
    ):
        return
    if compilation.static_forward_context.get(runner.layer_name) is not runner:
        raise RuntimeError(
            "calibrated norm runner was not registered before norm preparation"
        )
    if decoder._b12x_calibrated_norm_module is None:
        from flashinfer.experimental.bolt.moe.nemotron_h_prefill._norm import _calibrated_packet_module

        module = _calibrated_packet_module()
        if tuple(module.attributes()) != (36, 0, 168, 1024, 6) or not module.function():
            raise RuntimeError(
                "calibrated norm CUDA function does not match the admitted resources"
            )
        decoder._b12x_calibrated_norm_module = module
    if (
        compilation.splitting_ops is not None
        and _SPLIT not in compilation.splitting_ops
    ):
        compilation.splitting_ops.append(_SPLIT)
    decoder._b12x_calibrated_norm_capacity = up.capacity
    runner._b12x_calibrated_norm_decoder = ref(decoder)


def forward_with_norm_packet(runner, hidden_states, router_logits, packet):
    """Pass the packet to the plugin entry inside the released runner's transforms."""
    routed, shared = runner.apply_routed_input_transform(hidden_states)
    routed, before, after = runner._maybe_pad_hidden_states(shared, routed)
    shared_out, out = runner._forward_entry(
        routed,
        router_logits,
        shared,
        None,
        runner._encode_layer_name(),
        runner.moe_config.hidden_dim_unpadded
        if runner._quant_method.has_unpadded_output
        else 0,
        norm_up_packet=packet,
    )
    if before is not None:
        out = out[..., :before]
    out, reduced = runner._maybe_reduce_routed_output_before_transform(
        out, runner._fused_output_is_reduced
    )
    shared_out = runner._maybe_reduce_shared_expert_output(shared_out, reduced)
    shared_out, out = runner._maybe_apply_routed_scale_to_output(shared_out, out)
    if getattr(runner.routed_output_transform, "accumulates_residual", False):
        result = runner.apply_routed_output_transform(out, residual=shared_out)
    else:
        result = shared_out + runner.apply_routed_output_transform(out)
    result = runner._maybe_reduce_final_output(result, after, reduced)
    return runner._maybe_add_zero_expert_output(result)
