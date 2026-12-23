"""Split Mamba2 projections on the released vLLM 0.35 execution path."""

import os
import torch
from torch import nn
from vllm import envs
from vllm.platforms import current_platform

from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MambaMixer2 as ReleasedMambaMixer2,
)
from vllm.config import get_current_vllm_config
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    aux_stream,
    direct_register_custom_op,
)

from vllm.config.mamba import MambaBackendEnum
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    _view_mtp_decode_tensor,
    causal_conv1d_fn,
    causal_conv1d_update,
    is_conv_state_dim_first,
    mamba_chunk_scan_combined_varlen,
    mamba_chunk_scan_flashinfer,
    selective_state_update_replayssm_output_only,
    selective_state_update_replayssm_spec,
)
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from .state_quantization import dequantize_ssm_state, quantize_ssm_state
from .ssu_dispatch import (
    plan_replayssm_decode,
    selective_state_update,
    selective_state_update_replayssm_flashinfer,
)

SLICES = ("z", "x", "B", "C", "dt")


def group_name(group: tuple[str, ...]) -> str:
    return "in_proj" if group == SLICES else "_".join(group) + "_proj"


def projection_groups(quant_config, prefix: str) -> list[tuple[str, ...]]:
    if quant_config is None:
        return [SLICES]
    groups = {}
    for name in SLICES:
        key = quant_config.get_linear_format(f"{prefix}.{name}_proj")
        groups.setdefault(key, []).append(name)
    return [tuple(group) for group in groups.values()]


def mamba2_in_proj_stacked_mapping(model: nn.Module, quant_config=None):
    return {
        f".{name}.{slice_name}_proj.": (
            f".{name}.{group_name(group)}.",
            index,
        )
        for name, mixer in model.named_modules()
        if isinstance(mixer, BoltMambaMixer2)
        for group in mixer.in_proj_groups
        if len(group) > 1
        for index, slice_name in enumerate(group)
    }


def packed_state_shape(shape):
    # vLLM copies ReplaySSM as exactly five tensors. Store one FP32 scale per
    # INT8 row at the end of the same block so a block copy includes both.
    return (*shape[:-1], shape[-1] + 4)


def split_state(blocks):
    batch, heads, dim, width = blocks.shape
    states, scales = blocks.view(batch, -1).split(
        (heads * dim * (width - 4), heads * dim * 4), dim=1
    )
    return (states.view(batch, heads, dim, width - 4),
            scales.view(torch.float32).view(batch, heads, dim))


def bolt36_mamba_project_in(
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
    gate: torch.Tensor,
    ssm_in_size: int,
) -> torch.Tensor:
    forward_context = get_forward_context()
    self = forward_context.no_compile_layers[_resolve_layer_name(layer_name)]
    return self._project_in_z_stream(hidden_states, gate)


def bolt36_mamba_project_in_fake(
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
    gate: torch.Tensor,
    ssm_in_size: int,
) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0], ssm_in_size))


direct_register_custom_op(
    op_name="bolt36_mamba_project_in",
    op_func=bolt36_mamba_project_in,
    mutates_args=["gate"],
    fake_impl=bolt36_mamba_project_in_fake,
)


class BoltMambaMixer2(ReleasedMambaMixer2):
    """Keep released state execution while supporting mixed projection formats.

    The plugin owns scaled-state prefill conversion and FlashInfer dispatch.
    """

    def __init__(
        self,
        hidden_size: int,
        ssm_state_size: int,
        conv_kernel_size: int,
        intermediate_size: int,
        use_conv_bias: bool,
        use_bias: bool,
        *,
        quant_config=None,
        prefix: str = "",
        bolt_int8_state: bool = False,
        **kwargs,
    ):
        self.ssm_state_quantized = bolt_int8_state or os.getenv("BOLT36_INT8_STATE") == "1"
        self._warming_up_ssd = False
        super().__init__(
            hidden_size,
            ssm_state_size,
            conv_kernel_size,
            intermediate_size,
            use_conv_bias,
            use_bias,
            quant_config=None,
            prefix=prefix,
            **kwargs,
        )
        if self.ssm_state_quantized and self.cache_config.enable_prefix_caching:
            raise ValueError("Bolt INT8 state requires --no-enable-prefix-caching")
        if self.tp_size != 1:
            raise ValueError("The initial Bolt plugin adapter supports TP=1 only")
        capability = current_platform.get_device_capability()
        self._gb10_replayssm_profile_allowed = (
            self.use_flashinfer_replayssm
            and not envs.VLLM_BATCH_INVARIANT
            and capability is not None
            and capability.to_int() == 121
        )
        del self.in_proj
        self.in_proj_groups = projection_groups(quant_config, prefix)
        widths = dict(
            zip(
                SLICES,
                (
                    intermediate_size,
                    intermediate_size,
                    self.groups_ssm_state_size,
                    self.groups_ssm_state_size,
                    self.num_heads,
                ),
            )
        )
        for group in self.in_proj_groups:
            name = group_name(group)
            sizes = [widths[slice_name] for slice_name in group]
            if len(group) == 1:
                layer = ColumnParallelLinear(
                    hidden_size,
                    sizes[0],
                    bias=use_bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.{name}",
                )
            else:
                if quant_config is not None:
                    quant_config.packed_modules_mapping = {
                        **quant_config.packed_modules_mapping,
                        name: [f"{slice_name}_proj" for slice_name in group],
                    }
                layer = MergedColumnParallelLinear(
                    input_size=hidden_size,
                    output_sizes=sizes,
                    bias=use_bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.{name}",
                )
                layer.requires_shared_weight_global_scale = True
            setattr(self, name, layer)
        self.out_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=use_bias,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        from .marlin import select_mamba_marlin_kernels

        vllm_config = get_current_vllm_config()
        select_mamba_marlin_kernels(self, vllm_config)
        self._z_stream: torch.cuda.Stream | None = None
        self._z_stream_joins = False
        if (
            self._gb10_replayssm_profile_allowed
            and self.in_proj_groups == [("z",), SLICES[1:]]
            and (hidden_size, intermediate_size, self.n_groups) == (4096, 8192, 8)
            and self.model_config is not None
            and self.model_config.dtype == torch.bfloat16
            and vllm_config.lora_config is None
            and torch.cuda.get_device_properties().multi_processor_count == 48
        ):
            from .quant.modelopt_prq import (
                PRQ2,
                ModelOptPrqLinearMethod,
            )

            z_quant = self.z_proj.quant_method
            if (
                isinstance(z_quant, ModelOptPrqLinearMethod)
                and z_quant.codec == PRQ2
                and z_quant.group_size == 16
            ):
                self._z_stream = aux_stream()
                self.z_proj._gb10_mamba_z_decode = True

    def _project_in(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return gate (`z`) and conv + SSM input (`in_proj` or `x, B, C, dt`)."""
        if len(self.in_proj_groups) == 1:
            projected_states = self.in_proj(hidden_states)[0]
            gate = projected_states[..., : self.tped_intermediate_size]
            return gate, projected_states
        slices: dict[str, torch.Tensor] = {}
        ssm_in: torch.Tensor | None = None
        rest = SLICES[1:]
        for group in self.in_proj_groups:
            layer = getattr(self, group_name(group))
            out, _ = layer(hidden_states)
            if group == rest:
                ssm_in = out
            else:
                slices.update(
                    zip(group, out.split(layer.output_partition_sizes, dim=-1))
                )
        if ssm_in is None:
            ssm_in = torch.cat([slices[name] for name in rest], dim=-1)
        return slices["z"], ssm_in

    def _project_in_z_stream(
        self, hidden_states: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """`_project_in` with the gate on the side stream in measured decode
        steps. Runs inside an opaque op, so the step check is not traced; the
        `mamba_mixer2` op joins the side stream after conv and SSU."""
        assert self._z_stream is not None
        z = self.z_proj
        metadata = get_forward_context().attn_metadata
        mamba = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        if not (
            hidden_states.shape[0] in (1, 8, 16, 128)
            and not in_piecewise_cudagraph()
            and isinstance(mamba, Mamba2AttentionMetadata)
            and mamba.num_prefills == 0
            and mamba.num_decode_tokens > 0
            # Only workspace-free Z plans may run on vLLM's auxiliary stream.
            and not self.z_proj.quant_method.runtime.workspace_bytes[True]
        ):
            z.quant_method.runtime(hidden_states, z.bias, out=gate)
            return self.x_B_C_dt_proj(hidden_states)[0]
        # Conv and SSU depend on the remainder projection. The gate is
        # first consumed by the norm after both branches finish.
        projected_states = self.x_B_C_dt_proj(hidden_states)[0]
        # Inductor may reuse the storage of hidden_states once this op returns,
        # so the side stream reads a copy.
        z_input = hidden_states.clone()
        main_stream = torch.cuda.current_stream()
        self._z_stream.wait_stream(main_stream)
        with torch.cuda.stream(self._z_stream):
            z.quant_method.runtime(z_input, z.bias, out=gate)
        z_input.record_stream(self._z_stream)
        self._z_stream_joins = True
        return projected_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        mup_vector: torch.Tensor | None = None,
    ):
        # 1. Gated MLP's linear projection
        if self._z_stream is None:
            gate, projected_states = self._project_in(hidden_states)
        else:
            # The captured norm must read the same gate address on each replay.
            gate = hidden_states.new_empty(
                (hidden_states.shape[0], self.z_proj.output_size_per_partition)
            )
            projected_states = torch.ops.vllm.bolt36_mamba_project_in(
                hidden_states,
                _encode_layer_name(self.prefix),
                gate,
                self.x_B_C_dt_proj.output_size_per_partition,
            )
        if mup_vector is not None:
            assert len(self.in_proj_groups) == 1, "mup_vector needs a fused in_proj"
            projected_states = projected_states * mup_vector
            gate = projected_states[..., : self.tped_intermediate_size]

        output = torch.empty(
            (hidden_states.shape[0], self.intermediate_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.mamba_mixer2(projected_states, output, _encode_layer_name(self.prefix))
        return self.out_proj(self.norm(output, gate))[0]

    def get_state_dtype(self):
        dtypes = super().get_state_dtype()
        if self.ssm_state_quantized and not self._warming_up_ssd:
            return (dtypes[0], torch.int8, *dtypes[2:])
        return dtypes

    def get_state_shape(self):
        shapes = tuple(super().get_state_shape())
        if self.ssm_state_quantized:
            return (shapes[0], packed_state_shape(shapes[1]), *shapes[2:])
        return shapes

    def get_kv_cache_spec(self, vllm_config):
        config = super().get_kv_cache_config(vllm_config)
        return config.spec

    @property
    def ssm_state_scale(self):
        if not self.ssm_state_quantized:
            raise ValueError("The mixer does not use scaled INT8 state")
        return split_state(self.kv_cache[1])[1]

    @property
    def bolt_state(self):
        blocks = self.kv_cache[1]
        return split_state(blocks)[0] if self.ssm_state_quantized else blocks

    def store_quantized_ssm_state(self, states, state_indices, source_indices=None):
        quantize_ssm_state(
            states, self.bolt_state, self.ssm_state_scale,
            state_indices, source_indices,
        )

    def _warmup_ssd_kernels(self, projected_states):
        self._warming_up_ssd = True
        try:
            return super()._warmup_ssd_kernels(projected_states)
        finally:
            self._warming_up_ssd = False

    def conv_ssm_forward(self, projected_states, output):
        # The released op calls this method for both linear and tree steps.
        if len(self.in_proj_groups) == 1:
            projected_states = projected_states[..., self.tped_intermediate_size :]
        self._conv_ssm_forward(projected_states, output)
        if self._z_stream_joins:
            torch.cuda.current_stream().wait_stream(self._z_stream)
            self._z_stream_joins = False

    def _conv_ssm_forward(
        self,
        projected_states: torch.Tensor,
        output: torch.Tensor,
    ):
        hidden_states_B_C, dt = torch.split(
            projected_states,
            [self.tped_conv_size, self.tped_dt_size],
            dim=-1,
        )

        forward_context = get_forward_context()
        # attn_metadata contains metadata necessary for the mamba2 triton
        # kernels to operate in continuous batching and in chunked prefill
        # modes; they are computed at top-level model forward since they
        # stay the same and reused for all mamba layers in the same iteration
        attn_metadata_raw = forward_context.attn_metadata

        assert self.cache_config is not None
        use_spec_decode = self.num_spec > 0
        ssm_state_quantized = self.ssm_state_quantized
        ring_start = prev_num_accepted = None

        attn_metadata: AttentionMetadata | None = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is not None:
            assert isinstance(attn_metadata, Mamba2AttentionMetadata)
            # conv_state must be (..., dim, width-1) for the conv kernels.
            # DS layout stores it that way directly; SD layout needs a
            # transpose (which keeps dim contiguous via stride tricks).
            conv_state = (
                self.kv_cache[0]
                if is_conv_state_dim_first()
                else self.kv_cache[0].transpose(-1, -2)
            )
            ssm_state = self.bolt_state
            if self.use_replayssm:
                # The x/B/dt rings precede the ring trackers, the last state.
                x_cache, dt_cache, B_cache = self.kv_cache[-3:]
                ring_start = self._replayssm_ring_start
                if self.use_replayssm_trackers:
                    prev_num_accepted = self._replayssm_prev_num_accepted
            else:
                x_cache = dt_cache = B_cache = None
            has_initial_states_p = attn_metadata.has_initial_states_p
            prep_initial_states = attn_metadata.prep_initial_states
            chunk_size = attn_metadata.chunk_size
            seq_idx_p = attn_metadata.seq_idx_p
            query_start_loc_p = attn_metadata.query_start_loc_p
            cu_chunk_seqlen_p = attn_metadata.cu_chunk_seqlen_p
            last_chunk_indices_p = attn_metadata.last_chunk_indices_p
            state_indices_tensor_p = attn_metadata.state_indices_tensor_p
            state_indices_tensor_d = attn_metadata.state_indices_tensor_d
            replayssm_state_indices_d = attn_metadata.replayssm_state_indices_d
            num_accepted_tokens = attn_metadata.num_accepted_tokens
            query_start_loc_d = attn_metadata.query_start_loc_d
            num_decodes = attn_metadata.num_decodes
            num_decode_tokens = attn_metadata.num_decode_tokens
            checkpoint_chunk_idx = attn_metadata.checkpoint_chunk_idx
            checkpoint_meta = attn_metadata.checkpoint_meta

        if attn_metadata is None:
            # V1 profile run -- warm up SSD kernels so that autotuning
            # completes before SSM cache allocation.
            self._warmup_ssd_kernels(projected_states)
            hidden_states_B_C = (
                hidden_states_B_C.transpose(0, 1).clone().transpose(0, 1)
            ).contiguous()
            hidden_states, _B, _C = self.split_hidden_states_B_C_fn(hidden_states_B_C)
            return hidden_states

        num_prefills = attn_metadata.num_prefills
        num_prefill_tokens = attn_metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        num_actual_tokens = num_prefill_tokens + num_decode_tokens

        # Split along token dimension
        hidden_states_B_C_d, hidden_states_B_C_p = torch.split(
            hidden_states_B_C[:num_actual_tokens],
            [num_decode_tokens, num_prefill_tokens],
            dim=0,
        )
        dt_d, dt_p = torch.split(
            dt[:num_actual_tokens],
            [num_decode_tokens, num_prefill_tokens],
            dim=0,
        )

        preallocated_ssm_out_d, preallocated_ssm_out_p = torch.split(
            output[:num_actual_tokens],
            [num_decode_tokens, num_prefill_tokens],
            dim=0,
        )

        # Process prefill requests
        if has_prefill:
            # 2. Convolution sequence transformation
            # - It will read the initial states for every sequence,
            #   that has "has_initial_states_p" == True,
            #   from "cache_indices", using "state_indices_tensor_p".
            # - It writes the state at the sequence end to the "conv_state"
            #   cache in positions pointed to by "state_indices_tensor_p".
            x = hidden_states_B_C_p.transpose(
                0, 1
            )  # this is the form that causal-conv see
            hidden_states_B_C_p = causal_conv1d_fn(
                x,
                self.conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_states_p,
                cache_indices=state_indices_tensor_p,
                metadata=attn_metadata,
                query_start_loc=query_start_loc_p,
            ).transpose(0, 1)[:num_prefill_tokens]

            hidden_states_p, B_p, C_p = self.split_hidden_states_B_C_fn(
                hidden_states_B_C_p
            )

            # 3. State Space Model sequence transformation
            # NOTE: final output is an in-place update of out tensor
            assert preallocated_ssm_out_p is not None
            assert state_indices_tensor_p is not None
            has_checkpoints = checkpoint_chunk_idx is not None
            if self.use_flashinfer_prefill and not has_checkpoints:
                assert query_start_loc_p is not None
                mamba_chunk_scan_flashinfer(
                    hidden_states_p.view(
                        num_prefill_tokens,
                        self.num_heads // self.tp_size,
                        self.head_dim,
                    ),
                    dt_p,
                    self.A,
                    B_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    C_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    self.D_bf16(),
                    self.dt_bias,
                    query_start_loc_p,
                    preallocated_ssm_out_p.view(num_prefill_tokens, -1, self.head_dim),
                    ssm_state,
                    state_indices_tensor_p,
                    has_initial_states_p if prep_initial_states else None,
                )
            else:
                initial_states = None
                if has_initial_states_p is not None and prep_initial_states:
                    assert state_indices_tensor_p is not None
                    if ssm_state_quantized:
                        initial_states = dequantize_ssm_state(
                            ssm_state,
                            self.ssm_state_scale,
                            state_indices_tensor_p,
                            has_initial_states_p,
                        )
                    else:
                        initial_states = torch.where(
                            has_initial_states_p[:, None, None, None],
                            ssm_state[state_indices_tensor_p],
                            0,
                        )
                # Without checkpoints, the SSD scan writes each sequence's final
                # state straight into its ssm_state slot.
                varlen_states = mamba_chunk_scan_combined_varlen(
                    hidden_states_p.view(
                        num_prefill_tokens,
                        self.num_heads // self.tp_size,
                        self.head_dim,
                    ),
                    dt_p,
                    self.A,
                    B_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    C_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    chunk_size=chunk_size,
                    D=self.D,
                    z=None,
                    dt_bias=self.dt_bias,
                    seq_idx=seq_idx_p,
                    cu_seqlens=query_start_loc_p,
                    cu_chunk_seqlens=cu_chunk_seqlen_p,
                    last_chunk_indices=last_chunk_indices_p,
                    initial_states=initial_states,
                    return_intermediate_states=has_checkpoints,
                    dt_softplus=True,
                    dt_limit=(0.0, float("inf")),
                    out=preallocated_ssm_out_p.view(
                        num_prefill_tokens, -1, self.head_dim
                    ),
                    state_dtype=torch.float32
                    if ssm_state_quantized
                    else ssm_state.dtype,
                    final_states_out=None
                    if has_checkpoints or ssm_state_quantized
                    else ssm_state,
                    final_state_indices=None
                    if has_checkpoints or ssm_state_quantized
                    else state_indices_tensor_p,
                )

            if has_checkpoints:
                # update ssm states
                # - varlen state is a (num_chunks, nheads, headdim, dstate)
                #   tensor
                final_states = varlen_states[last_chunk_indices_p]
                assert checkpoint_meta is not None
                assert query_start_loc_p is not None
                self._checkpoint_exporter.export(
                    checkpoint_meta,
                    raw_qkv=x.transpose(0, 1),
                    conv_state=conv_state,
                    recurrent_checkpoint=None if ssm_state_quantized else varlen_states,
                    recurrent_state=None if ssm_state_quantized else ssm_state,
                    cu_seqlens=query_start_loc_p,
                    recurrent_rows=checkpoint_chunk_idx,
                )
                if not ssm_state_quantized:
                    ssm_state[state_indices_tensor_p] = final_states
            if ssm_state_quantized:
                self.store_quantized_ssm_state(
                    final_states if has_checkpoints else varlen_states,
                    state_indices_tensor_p,
                )
                if has_checkpoints:
                    assert checkpoint_meta is not None
                    self.store_quantized_ssm_state(
                        varlen_states,
                        checkpoint_meta.state_indices,
                        source_indices=checkpoint_chunk_idx,
                    )
            if (
                ring_start is not None
                and not self.use_replayssm_trackers
                and self._plans_replayssm_decode
            ):
                # Triton decode appends to the ring that prefill leaves empty.
                ring_start.index_fill_(0, state_indices_tensor_p.long(), 0)

        # Process decode requests
        if has_decode:
            assert state_indices_tensor_d is not None

            # 2. Convolution sequence transformation
            hidden_states_B_C_d = causal_conv1d_update(
                hidden_states_B_C_d,
                conv_state,
                self.conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=state_indices_tensor_d,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc_d,
                # ReplaySSM keeps one physical state block while a speculative
                # decode call still processes the full target + draft window.
                max_query_len=(
                    1 + self.num_spec
                    if self.use_replayssm and use_spec_decode
                    else state_indices_tensor_d.size(-1)
                ),
            )

            hidden_states_d, B_d, C_d = self.split_hidden_states_B_C_fn(
                hidden_states_B_C_d
            )

            # 3. State Space Model sequence transformation
            n_groups = self.n_groups // self.tp_size
            A_d = (
                self.A[:, None, ...][:, :, None]
                .expand(-1, self.head_dim, self.ssm_state_size)
                .to(dtype=torch.float32)
            )
            dt_d = dt_d[:, :, None].expand(-1, -1, self.head_dim)
            dt_bias = self.dt_bias[:, None, ...].expand(-1, self.head_dim)
            D_d = self.D[:, None, ...].expand(-1, self.head_dim)
            B_d = B_d.view(-1, n_groups, B_d.shape[1] // n_groups)
            C_d = C_d.view(-1, n_groups, C_d.shape[1] // n_groups)
            hidden_states_d = hidden_states_d.view(
                -1, self.num_heads // self.tp_size, self.head_dim
            )

            assert preallocated_ssm_out_d is not None
            # - the hidden is reshaped into (bs, num_heads, head_dim)
            # - mamba_cache_params.ssm_state's slots will be selected
            #   using state_indices_tensor_d
            # NOTE: final output is an in-place update of out tensor
            preallocated_ssm_out_d = preallocated_ssm_out_d.view(
                num_decode_tokens, -1, self.head_dim
            )
            if self.use_replayssm:
                assert self.replayssm_buffer_len is not None
                if self.use_replayssm_trackers:
                    # Both kernels replay a window of ring_len - (1 + num_spec).
                    assert x_cache is not None
                    assert (
                        x_cache.size(2) == self.replayssm_buffer_len + 1 + self.num_spec
                    )
                if self.mamba_config.backend == MambaBackendEnum.FLASHINFER:
                    assert ring_start is not None
                    assert prev_num_accepted is not None
                    assert attn_metadata.replayssm_scratch is not None
                    fi_cu_seqlens = query_start_loc_d
                    fi_max_seqlen = None
                    if use_spec_decode:
                        spec_query_len = 1 + self.num_spec
                        fi_max_seqlen = spec_query_len
                        assert replayssm_state_indices_d is not None
                        decode_batch = replayssm_state_indices_d.size(0)
                        if num_decode_tokens == decode_batch * spec_query_len:
                            hidden_states_d = _view_mtp_decode_tensor(
                                hidden_states_d, decode_batch, spec_query_len
                            )
                            dt_d = _view_mtp_decode_tensor(
                                dt_d, decode_batch, spec_query_len
                            )
                            B_d = _view_mtp_decode_tensor(
                                B_d, decode_batch, spec_query_len
                            )
                            C_d = _view_mtp_decode_tensor(
                                C_d, decode_batch, spec_query_len
                            )
                            preallocated_ssm_out_d = _view_mtp_decode_tensor(
                                preallocated_ssm_out_d,
                                decode_batch,
                                spec_query_len,
                            )
                            fi_cu_seqlens = None
                            fi_max_seqlen = None
                    if self._replayssm_rand_seeds is not None:
                        self._replayssm_rand_seeds.random_(0, 2**32)
                    selective_state_update_replayssm_flashinfer(
                        ssm_state,
                        hidden_states_d,
                        dt_d,
                        A_d,
                        B_d,
                        C_d,
                        preallocated_ssm_out_d,
                        x_cache,
                        B_cache,
                        dt_cache,
                        ring_start,
                        prev_num_accepted,
                        D=D_d,
                        dt_bias=dt_bias,
                        dt_softplus=True,
                        state_batch_indices=replayssm_state_indices_d,
                        scratch=attn_metadata.replayssm_scratch,
                        enable_stochastic_rounding=(
                            self.mamba_config.enable_stochastic_rounding
                        ),
                        stochastic_rounding_philox_rounds=(
                            self.mamba_config.stochastic_rounding_philox_rounds
                        ),
                        rand_seed=self._replayssm_rand_seed,
                        cu_seqlens=fi_cu_seqlens,
                        max_seqlen=fi_max_seqlen,
                        enable_pdl=False,
                        use_gb10_profile=(
                            self._gb10_replayssm_profile_allowed
                            and self.mamba_config.ssu_algorithm is None
                        ),
                        state_scale=self.ssm_state_scale
                        if ssm_state_quantized
                        else None,
                    )
                elif self.use_replayssm_trackers:
                    assert ring_start is not None
                    assert prev_num_accepted is not None
                    assert replayssm_state_indices_d is not None
                    assert query_start_loc_d is not None
                    selective_state_update_replayssm_spec(
                        ssm_state,
                        x_cache,
                        B_cache,
                        dt_cache,
                        ring_start,
                        prev_num_accepted,
                        hidden_states_d,
                        dt_d,
                        A_d,
                        B_d,
                        C_d,
                        preallocated_ssm_out_d,
                        cu_seqlens=query_start_loc_d,
                        max_seqlen=1 + self.num_spec,
                        state_batch_indices=replayssm_state_indices_d,
                        D=D_d,
                        dt_bias=dt_bias,
                        dt_softplus=True,
                    )
                else:
                    assert ring_start is not None
                    assert attn_metadata.write_pos_d is not None
                    assert attn_metadata.is_flush_d is not None
                    if self._plans_replayssm_decode:
                        # Plan this step once per cache group: every layer of
                        # the group reads the same write_pos/is_flush rows.
                        plan_replayssm_decode(
                            ring_start,
                            state_indices_tensor_d,
                            attn_metadata.write_pos_d,
                            attn_metadata.is_flush_d,
                            buffer_len=self.replayssm_buffer_len,
                            seq_lens=attn_metadata.replayssm_seq_lens_d,
                            align_block_size=attn_metadata.replayssm_align_block_size,
                        )
                    selective_state_update_replayssm_output_only(
                        ssm_state,
                        hidden_states_d,
                        dt_d,
                        A_d,
                        B_d,
                        C_d,
                        D_d,
                        dt_bias,
                        dt_softplus=True,
                        x_cache=x_cache,
                        dt_cache=dt_cache,
                        B_cache=B_cache,
                        bc_pre=attn_metadata.bc_pre_scratch,
                        write_pos=attn_metadata.write_pos_d,
                        is_flush=attn_metadata.is_flush_d,
                        max_cache_len=self.replayssm_buffer_len,
                        state_batch_indices=state_indices_tensor_d,
                        out=preallocated_ssm_out_d,
                        enable_stochastic_rounding=(
                            self.mamba_config.enable_stochastic_rounding
                        ),
                        cache_philox_rounds=(
                            self.mamba_config.stochastic_rounding_philox_rounds
                        ),
                    )
            else:
                selective_state_update(
                    ssm_state,
                    hidden_states_d,
                    dt_d,
                    A_d,
                    B_d,
                    C_d,
                    D_d,
                    dt_bias,
                    dt_softplus=True,
                    state_batch_indices=state_indices_tensor_d,
                    dst_state_batch_indices=state_indices_tensor_d,
                    out=preallocated_ssm_out_d,
                    num_accepted_tokens=num_accepted_tokens,
                    cu_seqlens=query_start_loc_d,
                    is_blackwell=self.is_blackwell,
                )


MambaMixer2 = BoltMambaMixer2
