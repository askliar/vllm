# SPDX-License-Identifier: Apache-2.0
"""Prepared native NVFP4 owners for Bolt shared experts on vLLM 0.35."""

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.kernels.linear.nvfp4.b12x import (
    B12xNvFp4LinearKernel,
    B12xNvFp4W4A16LinearKernel,
)
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.modelopt import (
    FormatScheme, ModelOptLinearMethod, _DropInputScale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static
from vllm.utils.b12x import reuse_packed_weight_storage

from .b12x_prefill import (
    apply_shared_relu2,
    bind_native_shared_packet,
    close_shared_prefill,
    select_shared_relu2_input_transform,
    shared_prefill_owner,
    try_native_shared_packet,
    validate_native_shared_packets,
    warm_native_shared_packets,
    warm_shared_prefill,
)
from .block_quant import plan_b12x_blockscaled
from .warmup import B12xWarmupUnit, get_b12x_blockscaled


class BoltNativeNvFp4Kernel(B12xNvFp4W4A16LinearKernel):
    # The released method has no phase-switching activation protocol.
    activation_keys = None

    def bind_shared_relu2_activation(self, layer, act_fn):
        from weakref import ref

        if layer.prefix.endswith(".shared_experts.down_proj"):
            layer._b12x_shared_packet_activation = ref(act_fn)

    def bind_calibrated_shared_packet(self, layer, up_proj):
        return bind_native_shared_packet(layer, up_proj)

    def try_apply_calibrated_shared_packet(self, layer, up_proj, source, act_fn):
        return try_native_shared_packet(layer, up_proj, source, act_fn)

    def select_relu2_input_transform(self, layer, x, act_fn):
        return select_shared_relu2_input_transform(layer, x, act_fn)

    def apply_with_input_transform(self, layer, x, *, input_transform):
        return apply_shared_relu2(
            layer, x, get_b12x_blockscaled(), input_transform=input_transform
        )

    def process_weights_after_loading(self, layer):
        close_shared_prefill(layer)
        config = get_current_vllm_config()
        hf_config = config.model_config.hf_config
        enabled = getattr(hf_config, "_b12x_native_shared_prefill_a4", True)
        if type(enabled) is not bool:
            raise ValueError("_b12x_native_shared_prefill_a4 must be a bool")
        layer.b12x_native_shared_prefill_a4 = enabled
        # Swizzle canonical scales once. The intermediate released W4A16
        # implementation would also pack through the generic API.
        B12xNvFp4LinearKernel.process_weights_after_loading(self, layer)
        api = get_b12x_blockscaled()
        packed = api.pack_weight(
            layer.weight,
            layer.weight_scale,
            recipe="nvfp4",
            global_scale=layer.weight_global_scale,
        )
        layer.b12x_nvfp4_packed_weight = reuse_packed_weight_storage(
            getattr(layer, "b12x_nvfp4_packed_weight", None), packed
        )
        layer.b12x_nvfp4_a16_max_tokens = None
        query, plan = plan_b12x_blockscaled(
            api,
            config,
            dict(
                recipe="nvfp4",
                in_features=packed.in_features,
                padded_in_features=packed.padded_in_features,
                out_features=packed.out_features,
                activation_mode="a16",
                activation_scale_available=False,
                global_scale_kind=packed.global_scale_kind,
            ),
        )
        layer.b12x_nvfp4_plan_query = query
        layer.b12x_nvfp4_plan = plan

    def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
        api = get_b12x_blockscaled()
        packed = layer.b12x_nvfp4_packed_weight
        plan = layer.b12x_nvfp4_plan
        capacity = max(token_counts, default=0)
        packet = getattr(layer, "_b12x_shared_packet_up_proj", None) is not None

        def compile():
            for rows in sorted(set(token_counts) | set(plan.token_counts)):
                source = torch.zeros(
                    (rows, packed.in_features), dtype=output_dtype,
                    device=packed.values.device,
                )
                api.mm(source, packed, plan=plan, required_mode="a16")
            warm_shared_prefill(layer, api, capacity)
            if packet:
                warm_native_shared_packets(layer, capacity)

        return B12xWarmupUnit(
            name="Bolt NVFP4 W4A16",
            key=(type(self), plan.handle, output_dtype),
            compile=compile,
            finalize=(lambda: warm_native_shared_packets(layer, capacity, refresh=True))
            if packet else None,
            validate=(lambda: validate_native_shared_packets(layer)) if packet else None,
        )

    def apply_weights(self, layer, x, bias=None):
        if x.dtype != torch.bfloat16:
            raise ValueError("Bolt native NVFP4 requires BF16 inputs")
        api = get_b12x_blockscaled()
        source = x.reshape(-1, x.shape[-1]).contiguous()
        if not torch.compiler.is_compiling() and source.shape[0] > layer.b12x_nvfp4_plan_query.num_tokens:
            raise ValueError("Native NVFP4 input exceeds prepared row capacity")
        owner = shared_prefill_owner(layer, source, api)
        if owner is not None:
            output = owner.run(source, api)
            if bias is not None:
                output = output + bias
        else:
            output = api.mm(
                source, layer.b12x_nvfp4_packed_weight,
                plan=layer.b12x_nvfp4_plan, required_mode="a16", bias=bias,
            )
        return output.view(*x.shape[:-1], layer.weight.shape[0])


@register_weight_loader_v2_supported_method
class BoltNativeNvFp4Method(ModelOptLinearMethod):
    def create_weights(self, *args, **kwargs):
        super().create_weights(*args, **kwargs)
        if type(self.kernel) is B12xNvFp4W4A16LinearKernel:
            self.kernel = BoltNativeNvFp4Kernel(self.kernel.config)

    def _native_shared_relu2_kernel_hook(self, name):
        if (
            self.spec.weight != kNvfp4Static
            or self.spec.activation is not None
            or type(self.fmt) not in (FormatScheme, _DropInputScale)
        ):
            return None
        return getattr(self.kernel, name, None)

    def bind_shared_relu2_activation(self, layer, act_fn):
        binder = self._native_shared_relu2_kernel_hook("bind_shared_relu2_activation")
        if binder is not None:
            binder(layer, act_fn)

    def bind_calibrated_shared_packet(self, layer, up_proj):
        binder = self._native_shared_relu2_kernel_hook("bind_calibrated_shared_packet")
        if binder is not None and binder(layer, up_proj):
            self.try_apply_calibrated_shared_packet = (
                self.kernel.try_apply_calibrated_shared_packet
            )

    def select_relu2_input_transform(self, layer, x, act_fn):
        # Only the plain weight-only NVFP4 format may bypass Linear.forward.
        # Custom format epilogues keep their existing activation/apply path.
        if (
            self.spec.weight != kNvfp4Static
            or self.spec.activation is not None
            or type(self.fmt) not in (FormatScheme, _DropInputScale)
        ):
            return None
        selector = getattr(self.kernel, "select_relu2_input_transform", None)
        return None if selector is None else selector(layer, x, act_fn)

    def apply_with_input_transform(self, layer, x, *, input_transform):
        if (
            self.spec.weight != kNvfp4Static
            or self.spec.activation is not None
            or type(self.fmt) not in (FormatScheme, _DropInputScale)
        ):
            raise ValueError("selected native ReLU2 format changed")
        return self.kernel.apply_with_input_transform(
            layer, x, input_transform=input_transform
        )
