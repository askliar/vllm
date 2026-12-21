# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Borrow loaded Shared projection plans with explicit decode-side scratch."""

from dataclasses import dataclass, replace
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class DecodeProjection:
    """One A16 decode role, established before starting CUDA graph capture."""

    layer: torch.nn.Module
    rows: int
    n: int
    k: int
    api: Any | None
    packed: object | None
    plan: object | None
    scratch_bytes: int
    bf16_relu2: bool = False

    @classmethod
    def prepare(cls, layer, *, rows, n, k, tactic=None, bf16_relu2=False):
        from flashinfer.experimental.bolt.gemm import blockscaled

        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )
        from vllm.model_executor.layers.quantization.modelopt_prq import (
            ModelOptPrqLinearMethod,
        )

        if (
            type(layer) not in (ColumnParallelLinear, RowParallelLinear)
            or layer.tp_size != 1
            or layer.bias is not None
            or (layer.input_size, layer.output_size) != (k, n)
            or (k, n) not in ((4096, 5376), (5376, 4096))
            or rows <= 0
        ):
            raise ValueError(
                "Expected a bias-free, unwrapped TP1 Bolt Shared projection"
            )
        method = layer.quant_method
        if type(method) is UnquantizedLinearMethod:
            if (
                layer.weight.shape != (n, k)
                or layer.weight.dtype != torch.bfloat16
                or tactic is not None
                or bf16_relu2
            ):
                raise ValueError("Expected the ordinary BF16 Shared projection")
            return cls(layer, rows, n, k, None, None, None, 0)
        if type(method) is ModelOptPrqLinearMethod:
            runtime = method.runtime
            packed = runtime.packed
            if rows > runtime.decode_capacity or (
                packed.in_features,
                packed.out_features,
            ) != (k, n):
                raise ValueError(
                    "Shared PRQ decode rows or dimensions exceed the loaded role"
                )
            if tactic is None:
                if bf16_relu2:
                    raise ValueError(
                        "Fused Shared ReLU2 requires an explicit native Up tactic"
                    )
                # Keep the loaded regime and selected split/reduction behavior.
                # Its existing maximum-size request is safe across exact and
                # bounded variants. No runtime workspace lookups are needed.
                plan = runtime.plans[True]
                scratch = runtime.workspace_bytes[True]
                return cls(layer, rows, n, k, runtime.api, packed, plan, scratch)
            variants = runtime.plans[True].variants
            default = variants.get(rows, variants[max(variants)])
            query = default.query
        else:
            packed = getattr(layer, "b12x_nvfp4_packed_weight", None)
            query = getattr(layer, "b12x_nvfp4_plan_query", None)
            if (
                not isinstance(packed, blockscaled.NVFP4LinearWeight)
                or query is None
                or layer.b12x_nvfp4_a16_max_tokens is not None
            ):
                raise ValueError("Expected the native always-A16 NVFP4 owner")
        if bf16_relu2:
            tile = {"nvfp4": (16, 64, 128), "prq3_g16": (8, 64, 256)}.get(query.recipe)
            if (
                rows != 8
                or (k, n) != (4096, 5376)
                or tile is None
                or query.activation_mode != "a16"
                or tactic is None
                or (
                    tactic.mode,
                    tactic.tile_m,
                    tactic.tile_n,
                    tactic.tile_k,
                    tactic.split_k,
                )
                != ("a16", *tile, 1)
            ):
                raise ValueError(
                    "BF16 ReLU2 requires an admitted exact Shared Up tactic"
                )
        # An alternative exact plan has caller-provided destination and scratch.
        # Inherit native recipe/scale policy, source layout and compact weights.
        exact = replace(
            query,
            num_tokens=rows,
            expected_m=rows,
            output_mode="provided",
            workspace_form="provided",
            workspace_nbytes=None,
            shared_bf16_relu2=bf16_relu2,
        )
        if (packed.in_features, packed.out_features) != (
            k,
            n,
        ) or exact.activation_mode != "a16":
            raise ValueError(
                "Shared decode projection changed its native recipe or geometry"
            )
        with torch.accelerator.device_index(packed.values.device.index):
            plan = blockscaled.plan(exact, override=tactic)
            scratch = plan.memory_requirements().scratch_nbytes
        return cls(layer, rows, n, k, blockscaled, packed, plan, scratch, bf16_relu2)

    def __call__(self, source, *, scratch=None, out=None):
        if source.dtype != torch.bfloat16 or source.shape != (self.rows, self.k):
            raise ValueError("Expected the projection's exact BF16 decode input")
        if self.api is None:
            if out is not None:
                raise ValueError("Ordinary BF16 Shared projection owns its destination")
            return self.layer(source)[0]
        from vllm.model_executor.layers.quantization.modelopt_prq import (
            _aligned_contiguous,
        )

        target = source.new_empty((self.rows, self.n)) if out is None else out
        if self.scratch_bytes and (
            scratch is None or scratch.numel() < self.scratch_bytes
        ):
            raise ValueError(
                "Caller must supply stable, independent Shared side scratch"
            )
        return self.api.mm(
            _aligned_contiguous(source),
            self.packed,
            target,
            plan=self.plan,
            workspace=scratch if self.scratch_bytes else None,
            required_mode="a16",
        )
