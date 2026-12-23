# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned Q8 latent prefill integration over the released block weight loader."""

from types import ModuleType
from typing import Any
import torch
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.quantization.modelopt_block_quant import (
    ModelOptBlockQuantLinearMethod,
)
from vllm.utils.b12x import reuse_packed_weight_storage
from .warmup import B12xWarmupUnit, get_b12x_blockscaled
from .modelopt_block_quant_prefill import (
    close_q8_latent_prefill,
    q8_latent_prefill_owner,
    register_q8_latent_output_join,
    warm_q8_latent_prefill,
    warm_q8_latent_output_join,
)


def b12x_plan_capacity(vllm_config: "VllmConfig") -> tuple[int, tuple[int, ...]]:
    """Return the largest row count the scheduler can send to a linear and the
    CUDA graph capture sizes below it. Planning these at load time keeps b12x
    from preparing an undeclared row count on first use after CUDA graph
    capture. On GB10 that crashed NVFP4 W4A16 Nemotron-3.5-Bolt; it does not
    reproduce with b12x alone yet, so there is no upstream issue to link."""
    scheduler = vllm_config.scheduler_config
    capture_sizes = vllm_config.compilation_config.cudagraph_capture_sizes or []
    capacity = max(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_scheduled_tokens or 0,
        *capture_sizes,
    )
    return capacity, tuple(sorted({m for m in capture_sizes if 0 < m < capacity}))


def plan_b12x_blockscaled(
    api: ModuleType,
    vllm_config: "VllmConfig",
    query_fields: dict[str, Any],
    **plan_kwargs: Any,
) -> tuple[Any, Any]:
    """Plan a b12x blockscaled linear for every row count it can be called with.

    `query_fields` are the `BlockscaledQuery` fields other than `num_tokens`;
    `plan_kwargs` are passed to `plan_regimes`. Returns the query and its plan.
    """
    capacity, exact_m = b12x_plan_capacity(vllm_config)
    query = api.BlockscaledQuery(num_tokens=capacity, **query_fields)
    return query, api.plan_regimes(query, exact_m=exact_m, **plan_kwargs)


def _q8_latent_input_regime_plan(layer, query, plan, config):
    """Load-time optional exact-row Q8 input schedules, with generic fallbacks."""
    if (
        not getattr(layer, "prefix", "").endswith(".fc1_latent_proj")
        or getattr(layer, "bias", None) is not None
        or query.recipe != "q8_0"
        or (query.out_features, query.in_features) != (1024, 4096)
        or query.num_tokens < 1024
    ):
        return plan
    from flashinfer.experimental.bolt.moe import nemotron_h_prefill
    from vllm_bolt36.quant.modelopt_block_quant_prefill import (
        _q8_ordinary_prefill_device,
    )

    factory = getattr(nemotron_h_prefill, "plan_q8_latent_input_regimes", None)
    if factory is None or not _q8_ordinary_prefill_device(
        layer.b12x_block_weight.values.device
    ):
        return plan
    from flashinfer.experimental.bolt.preparation.device import detect_device

    replacement = factory(
        query,
        exact_m=b12x_plan_capacity(config)[1],
        device_identity=detect_device(layer.b12x_block_weight.values.device).identity,
    )
    return plan if replacement is None else replacement


class BoltQ8LatentMethod(ModelOptBlockQuantLinearMethod):
    def process_weights_after_loading(self, layer):
        from vllm.model_executor.utils import replace_parameter

        close_q8_latent_prefill(layer)
        api = get_b12x_blockscaled()
        assert api is not None
        config = get_current_vllm_config()
        weight = layer.weight.data
        packed = api.pack_weight(weight, recipe=self.codec)
        query, plan = plan_b12x_blockscaled(
            api,
            config,
            dict(
                recipe=self.codec,
                in_features=packed.in_features,
                padded_in_features=packed.in_features,
                out_features=packed.out_features,
                activation_mode="a16",
            ),
        )
        layer.b12x_block_weight = reuse_packed_weight_storage(
            getattr(layer, "b12x_block_weight", None), packed
        )
        layer.b12x_block_plan = _q8_latent_input_regime_plan(layer, query, plan, config)
        register_q8_latent_output_join(layer)
        replace_parameter(
            layer, "weight", torch.empty(0, dtype=torch.uint8, device=weight.device)
        )
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        plans = (layer.b12x_block_plan,)

        def compile() -> None:
            packed = layer.b12x_block_weight
            for tokens in sorted(set(token_counts) | set(plans[0].token_counts)):
                source = torch.zeros(
                    (tokens, packed.in_features),
                    dtype=output_dtype,
                    device=packed.values.device,
                )
                self.apply(layer, source)
            warm_q8_latent_prefill(
                layer,
                get_b12x_blockscaled(),
                tuple(sorted(set(token_counts) | set(plans[0].token_counts))),
                output_dtype,
            )
            warm_q8_latent_output_join(
                layer,
                get_b12x_blockscaled(),
                tuple(sorted(set(token_counts) | set(plans[0].token_counts))),
                output_dtype,
            )

        return B12xWarmupUnit(
            name=self.codec.upper()
            + (" embedding" if self.is_embedding else " linear"),
            key=(type(self), *(plan.handle for plan in plans)),
            compile=compile,
        )

    def apply(self, layer, x, bias=None):
        if x.dtype != torch.bfloat16:
            raise ValueError(
                "Block-quantized dense execution requires BF16 activations"
            )
        api = get_b12x_blockscaled()
        assert api is not None
        source = x.reshape(-1, x.shape[-1]).contiguous()
        owner = q8_latent_prefill_owner(layer, source, api, bias=bias)
        output = (
            owner.run(source, api)
            if owner is not None
            else api.mm(
                source, layer.b12x_block_weight, plan=layer.b12x_block_plan, bias=bias
            )
        )
        return output.view(*x.shape[:-1], layer.b12x_block_weight.out_features)
