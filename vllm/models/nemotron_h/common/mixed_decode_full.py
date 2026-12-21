# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tuned Routed and delayed Shared Down roles for one A16 execution lane."""

from dataclasses import replace

import torch

from .decode_projection import DecodeProjection
from .mixed_decode_dispatch import decode_stream_resource

_SHARED_PRQ_CODECS = frozenset(("prq2_g16", "prq3_g16", "prq3"))


def _routed_width_supported(runtime, rows):
    from vllm.model_executor.layers.quantization.modelopt_prq import PrqMoERuntime
    from vllm.model_executor.layers.quantization.modelopt_prq_bolt import (
        packed_rows,
        supports_geometry,
    )

    if (
        not isinstance(runtime, PrqMoERuntime)
        or type(rows) is not int
        or rows not in packed_rows()
        or rows > runtime.decode_capacity
    ):
        return False
    plan = runtime.decode_experts.plan
    source = plan.source
    geometry = plan.geometry
    return (
        plan.prepared_format.packing.value == "prq2_compact_n_major"
        and source.format.value == "prq2"
        and (source.prq_codec, source.prq2_group_size, source.prq2_w2_group_size)
        == ("p2", 128, 128)
        and not source.prq_w2s
        and plan.activation.io_dtype is torch.bfloat16
        and plan.activation.a16_max_tokens >= rows
        and plan.activation.nonlinearity == "relu2"
        and (geometry.hidden_size, runtime.hidden) == (1024, 1024)
        and supports_geometry(
            (geometry.num_experts, geometry.hidden_size, geometry.intermediate_size, 22)
        )
    )


def reserve_routed_workspace(runtime, widths):
    """Reserve the existing vLLM Routed arena for all selected widths before capture."""
    from vllm.model_executor.layers.quantization.modelopt_prq_bolt import (
        DecodeTactic,
        TunedRouted,
    )

    tactics = {
        rows: DecodeTactic("full")
        for rows in widths
        if _routed_width_supported(runtime, rows)
    }
    if tactics:
        TunedRouted(runtime).reserve_tuned_workspace(tactics, top_k=22)


def _prepare_down(layer, rows, device, tactic):
    from flashinfer.experimental.bolt.gemm.blockscaled import NVFP4LinearWeight

    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.modelopt_prq import (
        ModelOptPrqLinearMethod,
    )

    if (
        type(layer) is not RowParallelLinear
        or layer.tp_size != 1
        or layer.bias is not None
        or (layer.input_size, layer.output_size) != (5376, 4096)
        or (tactic is not None and tactic.mode != "a16")
    ):
        return None
    method = layer.quant_method
    if type(method) is ModelOptPrqLinearMethod:
        dense = getattr(method, "runtime", None)
        if dense is None:
            return None
        packed = dense.packed
        if (
            packed is None
            or packed.codec not in _SHARED_PRQ_CODECS
            or rows > dense.decode_capacity
        ):
            return None
    else:
        packed = getattr(layer, "b12x_nvfp4_packed_weight", None)
        query = getattr(layer, "b12x_nvfp4_plan_query", None)
        if (
            not isinstance(packed, NVFP4LinearWeight)
            or query is None
            or query.activation_mode != "a16"
            or query.num_tokens < rows
            or layer.b12x_nvfp4_a16_max_tokens is not None
        ):
            return None
    if (packed.in_features, packed.out_features) != (
        5376,
        4096,
    ) or packed.values.device != device:
        return None
    down = DecodeProjection.prepare(layer, rows=rows, n=4096, k=5376, tactic=tactic)
    if type(method) is ModelOptPrqLinearMethod and tactic is None:
        # Borrow the same child selected by the loaded A16 regime and its
        # exact scratch requirement. The fallback child is capacity-bounded.
        variants = down.plan.variants
        plan = variants.get(rows, variants[max(variants)])
        query = plan.query
        if (
            query.activation_mode != "a16"
            or query.output_mode != "provided"
            or query.workspace_form != "provided"
        ):
            return None
        down = replace(down, plan=plan, scratch_bytes=down.api.workspace_size(plan))
    return down


class MixedDecodeFull:
    """Own the Routed cue and borrowed Shared Down plan for one row/resource key.

    Prepare on the model's eager A16 warmup, then run that exact key before
    capture. Keep the role through graph destruction. The model scheduler owns
    Norm, Shared Up/ReLU², the mask-aware router and the final completion join.
    """

    @classmethod
    def prepare(
        cls,
        runtime,
        down_layer,
        *,
        rows,
        main,
        side,
        tactic=None,
        programmatic=False,
        routed_grid_size=None,
    ):
        from cuda.bindings import driver

        from vllm.model_executor.layers.quantization.modelopt_prq_bolt import (
            TunedRouted,
        )

        if not _routed_width_supported(runtime, rows) or main == side:
            return None
        with torch.cuda.stream(main):
            if torch.cuda.is_current_stream_capturing():
                return None
            routed = TunedRouted(runtime)
            if not routed.is_decode(rows):
                return None
        resource = decode_stream_resource(main, runtime.device)
        if resource is None or decode_stream_resource(side, runtime.device) != resource:
            return None
        if routed_grid_size is not None and resource != (48, 48, 0):
            return None
        with torch.cuda.stream(side):
            down = _prepare_down(down_layer, rows, runtime.device, tactic)
            if down is None:
                return None
            scratch = (
                torch.empty(
                    down.scratch_bytes, device=runtime.device, dtype=torch.uint8
                )
                if down.scratch_bytes
                else None
            )
        event = torch.cuda.Event(enable_timing=False)
        event.record(main)
        return cls(
            routed,
            down,
            scratch,
            event,
            driver,
            main,
            side,
            resource,
            programmatic,
            routed_grid_size,
        )

    def __init__(
        self,
        routed,
        down,
        scratch,
        event,
        driver,
        main,
        side,
        resource,
        programmatic,
        routed_grid_size,
    ):
        self.routed = routed
        self.down = down
        self.scratch = scratch
        self.event = event
        self.driver = driver
        self.cue = driver.CUevent(event.cuda_event)
        self.main = main
        self.side = side
        self.resource = resource
        self.programmatic = programmatic
        self.routed_grid_size = routed_grid_size

    def _same_lane(self, main, side):
        if main == side or side != self.side:
            return False
        if main != self.main:
            if decode_stream_resource(main, self.routed.device) != self.resource:
                return False
            self.main = main
        return True

    def run_routed(self, latent, weights, ids):
        main = torch.cuda.current_stream(self.routed.device)
        if latent.shape[0] != self.down.rows or not self._same_lane(main, self.side):
            raise ValueError(
                "Tuned Routed rows or stream resource differ from preparation"
            )
        return self.routed(
            latent,
            weights,
            ids,
            routed_event=self.cue,
            top22_full=True,
            top22_prefix=False,
            routed_grid_size=self.routed_grid_size,
        )

    def run_down(self, activated, norm, main, side, capturing):
        from vllm.model_executor.layers.quantization.modelopt_prq import (
            _aligned_contiguous,
        )

        if not self._same_lane(main, side):
            raise ValueError(
                "Delayed Shared Down stream resource differs from preparation"
            )
        if (
            activated.dtype != torch.bfloat16
            or activated.device != self.routed.device
            or activated.shape != (self.down.rows, self.down.k)
            or norm.dtype != torch.bfloat16
            or norm.device != activated.device
            or norm.shape != (self.down.rows, self.down.n)
        ):
            raise ValueError(
                "Delayed Shared Down requires exact BF16 inputs and output geometry"
            )
        with torch.cuda.stream(side):
            # Complete allocator and contiguity work before the typed edge, so
            # the first CUDA node to consume that edge is the Down GEMM.
            out = norm.new_empty((self.down.rows, self.down.n))
            source = _aligned_contiguous(activated)
            if capturing and self.programmatic:
                driver = self.driver
                (status,) = driver.cuStreamWaitEvent(
                    driver.CUstream(side.cuda_stream), self.cue, 0
                )
                if status != driver.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"Routed-to-Shared-Down cue failed: {status}")
            else:
                side.wait_stream(main)
            return self.down.api.mm(
                source,
                self.down.packed,
                out,
                plan=self.down.plan,
                workspace=self.scratch,
                required_mode="a16",
            )
