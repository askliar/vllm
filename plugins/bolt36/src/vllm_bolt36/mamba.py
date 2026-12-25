"""Bolt Mamba2 gate overlap on top of native vLLM state management."""

import torch
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MAMBA2_IN_PROJ_SLICES,
    MambaMixer2 as ReleasedMambaMixer2,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    aux_stream,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata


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


class MambaMixer2(ReleasedMambaMixer2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.tp_size != 1:
            raise ValueError("The initial Bolt plugin adapter supports TP=1 only")
        from .marlin import select_mamba_marlin_kernels

        vllm_config = get_current_vllm_config()
        select_mamba_marlin_kernels(self, vllm_config)
        self._z_stream: torch.cuda.Stream | None = None
        self._z_stream_joins = False
        if (
            self.use_flashinfer_replayssm
            and not envs.VLLM_BATCH_INVARIANT
            and current_platform.is_device_capability(121)
            and self.in_proj_groups == [("z",), MAMBA2_IN_PROJ_SLICES[1:]]
            and (self.intermediate_size, self.n_groups) == (8192, 8)
            and self.z_proj.input_size == 4096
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

    def _project_in(self, hidden_states):
        if self._z_stream is None:
            return super()._project_in(hidden_states)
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
        return gate, projected_states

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

    def conv_ssm_forward(self, projected_states, output):
        self._conv_ssm_forward(projected_states, output)
        if self._z_stream_joins:
            torch.cuda.current_stream().wait_stream(self._z_stream)
            self._z_stream_joins = False

    def _conv_ssm_forward(self, projected_states, output):
        super().conv_ssm_forward(projected_states, output)
