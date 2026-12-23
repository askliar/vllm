# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PRQ mixed quantization registered separately from stock ModelOpt."""

from collections.abc import Hashable
from typing import Any

from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)

from . import OMNI_ARCHITECTURE

ROUTED_PROJECTIONS = (
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "w1",
    "w2",
    "w3",
)


class BoltMixedPrecisionConfig(ModelOptMixedPrecisionConfig):
    @classmethod
    def get_name(cls):
        return "bolt36_mixed"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MIXED_PRECISION":
            return None
        explicit = user_quant == cls.get_name()
        if user_quant is not None and not explicit:
            return None
        architectures = getattr(hf_config, "architectures", None) or ()
        bolt_architectures = {
            OMNI_ARCHITECTURE,
            "Bolt36ForCausalLM",
            "Bolt36ForConditionalGeneration",
            "Bolt36LiLiCorrDraftModel",
        }
        if not explicit and not bolt_architectures.intersection(architectures):
            return None
        if explicit:
            return cls.get_name()
        config = hf_quant_cfg.get("quantization", hf_quant_cfg)
        recipes = config.get("quantized_layers", {})
        if any(
            str(recipe.get("quant_algo", "")).upper() in {"PRQ1", "PRQ2", "PRQ3"}
            for recipe in recipes.values()
        ):
            return cls.get_name()
        return None

    def get_quant_method(self, layer, prefix):
        from vllm_bolt36.quant.modelopt_prq import get_prq_quant_method

        if self.is_layer_excluded(prefix):
            return super().get_quant_method(layer, prefix)
        quant_algo = self._resolve_quant_algo(prefix)
        if quant_algo == "Q8_0" and prefix.endswith(
            (".fc1_latent_proj", ".fc2_latent_proj")
        ):
            from vllm.model_executor.layers.linear import LinearBase
            from .quant.block_quant import BoltQ8LatentMethod

            if isinstance(layer, LinearBase):
                return BoltQ8LatentMethod(codec="q8_0")
        method = get_prq_quant_method(self, layer, prefix, quant_algo)
        if method is not None:
            return method
        method = super().get_quant_method(layer, prefix)
        if quant_algo == "W4A16_NVFP4" and ".shared_experts." in prefix:
            from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
            from .quant.native_nvfp4 import BoltNativeNvFp4Method

            if type(method) is ModelOptLinearMethod:
                return BoltNativeNvFp4Method(method.spec, method.ctx, method.fmt)
        return method

    def get_linear_format(self, prefix: str) -> Hashable:
        """The layer's `quantized_layers` entry; None for unquantized layers."""
        if self.is_layer_excluded(prefix):
            return None
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            if candidate in self.quantized_layers:
                info = self.quantized_layers[candidate]
                return tuple(
                    sorted(
                        (key, value.upper() if isinstance(value, str) else str(value))
                        for key, value in info.items()
                        if key != "input_quant_algo"
                    )
                )
        return None

    def _resolve_layer_field(self, prefix: str, field: str, default: Any = None) -> Any:
        """Look up a `quantized_layers` field for a vLLM-side layer prefix.

        Tries three strategies in order:
        1. Direct lookup in `quantized_layers`.
        2. Packed/fused-layer lookup (unfuse via `packed_modules_mapping`).
        3. Prefix-based lookup for RoutedExperts (any child key starts with
           `prefix + "."`).

        Returns the field's value (upper-cased if a string), or *None* if the
        prefix is not found. An entry that lacks the field gives *default*, so
        fused shards that omit a defaulted field match shards that state it.
        """

        def value(info: dict[str, Any]) -> Any:
            v = info.get(field, default)
            return v.upper() if isinstance(v, str) else v

        def fused_value(values: set[Any]) -> Any:
            if len(values) == 1:
                return values.pop()
            if field == "input_quant_algo":
                return None
            raise ValueError(
                f"Mixed {field} within fused layer {prefix}: "
                f"{values}. All shards must use the same quantization."
            )

        # 1. Direct lookup
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            if candidate in self.quantized_layers:
                return value(self.quantized_layers[candidate])

        # 2. Packed / fused layer lookup
        proj_name = prefix.rsplit(".", 1)[-1]
        if self.packed_modules_mapping and proj_name in self.packed_modules_mapping:
            values: set[Any] = set()
            base = prefix.rsplit(".", 1)[0]
            for base_candidate in self._quantized_layer_prefix_candidates(base):
                for shard_name in self.packed_modules_mapping[proj_name]:
                    shard_prefix = f"{base_candidate}.{shard_name}"
                    if shard_prefix in self.quantized_layers:
                        values.add(value(self.quantized_layers[shard_prefix]))
            if values:
                return fused_value(values)

        # 3. Prefix-based lookup (for RoutedExperts / parent modules)
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            prefix_dot = candidate + "."
            for key, info in self.quantized_layers.items():
                if key.startswith(prefix_dot):
                    return value(info)

        # RoutedExperts expert prefix is e.g. "...moe.experts", while ModelOpt's
        # quantized_layers entries use "...moe.gate_proj" / "...moe.up_proj".
        # Only the routed projections count: a shared_experts entry under the
        # same parent must not decide the routed experts' format.
        if prefix.endswith(".experts"):
            parent = prefix.rsplit(".experts", 1)[0]
            for c in self._quantized_layer_prefix_candidates(parent):
                for p in ROUTED_PROJECTIONS:
                    if (key := f"{c}.{p}") in self.quantized_layers:
                        return value(self.quantized_layers[key])

        # 4. Parent-prefix fallback for fused projections whose config lists
        # shard names instead of vLLM's packed module name.
        fused_projection_shards = {
            "qkv_proj": ("q_proj", "k_proj", "v_proj"),
            "gate_up_proj": ("gate_proj", "up_proj"),
        }
        shard_names = fused_projection_shards.get(proj_name)
        if shard_names is not None:
            for candidate in self._quantized_layer_prefix_candidates(prefix):
                parent_dot = candidate.rsplit(".", 1)[0] + "."
                shard_values: set[Any] = set()
                for shard_name in shard_names:
                    shard_prefix = f"{parent_dot}{shard_name}"
                    if shard_prefix in self.quantized_layers:
                        shard_values.add(value(self.quantized_layers[shard_prefix]))
                if shard_values:
                    return fused_value(shard_values)

        return None


def register():
    register_quantization_config("bolt36_mixed")(BoltMixedPrecisionConfig)
