# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local Bolt A16 overlap with ordinary CUDA stream dependencies."""

from dataclasses import dataclass
from enum import Enum
from functools import cache
from math import isfinite

import torch

from vllm.logger import init_logger

from .decode_projection import DecodeProjection

logger = init_logger(__name__)


class SharedOrder(Enum):
    EARLY = "early"
    DOWN_AFTER_TOPK = "down_after_topk"
    DOWN_AFTER_ROUTED = "down_after_routed"
    ALL_AFTER_TOPK = "all_after_topk"


@dataclass(frozen=True, slots=True)
class MixedDecodeTactic:
    order: SharedOrder = SharedOrder.EARLY
    separate_latent_stream: bool = False
    shared_up: object | None = None
    shared_down: object | None = None
    # None uses the ordinary Routed runtime. A boolean selects tuned Routed
    # and the dependency for delayed Down during graph capture.
    full_programmatic: bool | None = None
    routed_grid_size: int | None = None
    shared_up_after_gate: bool = False
    fp32_gate: bool = True
    compact_latent: bool = True
    topk_before_latent: bool = False
    fused_latent_up: bool = False
    serial_latent_down: bool = False
    shared_up_bf16_relu2: bool = False
    early_prq1_pack: bool = False
    shared_wait_before_early_pack: bool = False
    shared_wait_after_gate: bool = False
    prq1_whole_fc1: bool = False
    prq1_whole_fc2: bool = False
    latent_up_capture_preload: bool = False
    latent_up_preload_from_routed_sum: bool = False
    prq1_grouped_early_pack: bool = False
    latent_up_preload_from_both: bool = False
    latent_up_wait_for_shared_addend: bool = False


@dataclass(frozen=True, slots=True)
class DecodeRoles:
    gate: object | None = None  # (norm) -> FP32 scores
    latent: object | None = None  # down(norm), up(scaled routed output)


@dataclass(frozen=True, slots=True)
class _Execution:
    tactic: MixedDecodeTactic
    up: DecodeProjection | None
    down: DecodeProjection | None
    roles: DecodeRoles
    full: object | None = None
    early_packer: object | None = None
    latent_up_preload_plan: object | None = None


def compile_admitted(compilation) -> bool:
    """Eager or VLLM_COMPILE, with no graphs or decode-only FULL graphs.

    Plain FULL is refused: its token-keyed graph may also replay a prefill
    step. Under VLLM_COMPILE the layer reaches the dispatcher through the
    opaque `nemotron_h_mixed_decode_moe` op.
    """
    from vllm.config import CompilationMode, CUDAGraphMode

    return compilation.mode in (
        CompilationMode.NONE,
        CompilationMode.VLLM_COMPILE,
    ) and compilation.cudagraph_mode in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    )


def ordinary_piecewise_admitted(config) -> bool:
    """VLLM_COMPILE with PIECEWISE mixed steps and no speculative decoding:
    the runner may run a verified mixed step on the raw model (opt-in with an
    explicit VLLM_B12X_BOLT_MIXED_DECODE=1, as `ordinary_moe_requires_raw_step`).
    """
    import os

    from vllm.config import CompilationMode, CUDAGraphMode

    compilation = config.compilation_config
    return (
        os.getenv("VLLM_B12X_BOLT_MIXED_DECODE") == "1"
        and compilation.mode == CompilationMode.VLLM_COMPILE
        and compilation.cudagraph_mode.mixed_mode() == CUDAGraphMode.PIECEWISE
        and compilation.splitting_ops is not None
        and not compilation.use_inductor_graph_partition
        and config.speculative_config is None
    )


def _decode_phase(rows, runtime):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.layers.quantization import modelopt_prq as prq

    if not is_forward_context_available():
        return False
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
        return False
    partition = getattr(context, "host_token_partition", None)
    if partition is not None and partition.decode_rows == 0:
        return False
    return prq._decode_rows(rows, runtime.decode_query, runtime.single_request) == rows


def _shared_projection(projection, *, rows, n, k, tactic, bf16_relu2=False):
    from vllm.model_executor.layers.quantization.modelopt_prq import (
        ModelOptPrqLinearMethod,
    )

    if (
        isinstance(projection.quant_method, ModelOptPrqLinearMethod)
        or tactic is not None
        or bf16_relu2
    ):
        return DecodeProjection.prepare(
            projection, rows=rows, n=n, k=k, tactic=tactic, bf16_relu2=bf16_relu2
        )
    # Native NVFP4 and BF16 keep the loaded stock call unless a tactic is selected.
    return None


def _held_physical_l70_relu2(shared, tactic, rows, *, routed_grid_size=None):
    from vllm.model_executor.layers.activation import ReLUSquaredActivation
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
    from vllm.model_executor.layers.quantization.modelopt_prq import (
        ModelOptPrqLinearMethod,
    )

    up = tactic.shared_up
    if (
        rows != 8
        or not isinstance(shared.act_fn, ReLUSquaredActivation)
        or tactic.order is not SharedOrder.ALL_AFTER_TOPK
        or not tactic.topk_before_latent
        or not (
            tactic.fp32_gate
            and tactic.separate_latent_stream
            and tactic.compact_latent
            and tactic.fused_latent_up
            and tactic.latent_up_capture_preload
        )
        or tactic.full_programmatic is not None
        or tactic.routed_grid_size != routed_grid_size
        or tactic.serial_latent_down
        or tactic.latent_up_preload_from_routed_sum
        or tactic.latent_up_preload_from_both
        or tactic.shared_up_after_gate
        or tactic.shared_wait_after_gate
        or tactic.early_prq1_pack
        or tactic.shared_wait_before_early_pack
        or tactic.prq1_grouped_early_pack
        or tactic.prq1_whole_fc1
        or tactic.prq1_whole_fc2
        or tactic.shared_down is not None
        or up is None
        or (up.mode, up.tile_m, up.tile_n, up.tile_k, up.split_k)
        != ("a16", 16, 64, 128, 1)
    ):
        return False
    down = shared.down_proj
    method = down.quant_method
    if (
        type(method) is not ModelOptPrqLinearMethod
        or get_input_quant_key(down) is not None
    ):
        return False
    runtime = method.runtime
    if runtime.packed.codec != "prq3" or runtime.prefill_relu2:
        return False
    plan = runtime.plans[True].variants.get(rows)
    if plan is None:
        return False
    query = plan.query
    return (query.recipe, query.activation_mode) == ("prq3", "a16") and (
        query.num_tokens,
        query.in_features,
        query.out_features,
    ) == (rows, 5376, 4096)


def _held_physical_l59_relu2(shared, tactic, rows):
    from vllm.model_executor.layers.activation import ReLUSquaredActivation
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key

    up, down_tile = tactic.shared_up, tactic.shared_down
    if (
        rows != 8
        or not isinstance(shared.act_fn, ReLUSquaredActivation)
        or tactic.order is not SharedOrder.ALL_AFTER_TOPK
        or not tactic.topk_before_latent
        or not (
            tactic.fp32_gate
            and tactic.separate_latent_stream
            and tactic.compact_latent
            and tactic.fused_latent_up
            and tactic.latent_up_capture_preload
        )
        or tactic.full_programmatic is not None
        or tactic.routed_grid_size is not None
        or tactic.serial_latent_down
        or tactic.latent_up_preload_from_routed_sum
        or tactic.latent_up_preload_from_both
        or tactic.shared_up_after_gate
        or tactic.shared_wait_after_gate
        or tactic.early_prq1_pack
        or tactic.shared_wait_before_early_pack
        or tactic.prq1_grouped_early_pack
        or tactic.prq1_whole_fc1
        or tactic.prq1_whole_fc2
        or down_tile is None
        or (
            down_tile.mode,
            down_tile.tile_m,
            down_tile.tile_n,
            down_tile.tile_k,
            down_tile.split_k,
        )
        != ("a16", 16, 128, 128, 1)
        or up is None
        or (up.mode, up.tile_m, up.tile_n, up.tile_k, up.split_k)
        != ("a16", 16, 64, 128, 1)
    ):
        return False
    down = shared.down_proj
    query = getattr(down, "b12x_nvfp4_plan_query", None)
    return (
        query is not None
        and down.b12x_nvfp4_a16_max_tokens is None
        and get_input_quant_key(down) is None
        and (query.recipe, query.activation_mode, query.in_features, query.out_features)
        == ("nvfp4", "a16", 5376, 4096)
    )


def decode_stream_resource(stream, device):
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        prefill_device_resource,
    )

    with torch.cuda.stream(stream):
        return prefill_device_resource(device)


@cache
def _primary_decode_stream_pair(device):
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    # The worker's serial model lane joins both branches before advancing to the next
    # layer. Keep two default-priority streams outside PyTorch's rotating
    # pool so a later graph capture cannot reuse either as its main stream.
    # The raw handles remain valid for the lifetime of the worker process.
    with torch.accelerator.device_index(device.index):
        cudart = CudaRTLibrary()
        non_blocking = 1  # cudaStreamNonBlocking
        return tuple(
            torch.cuda.ExternalStream(
                cudart.cudaStreamCreateWithFlags(non_blocking), device=device
            )
            for _ in range(2)
        )


class MixedDecodeDispatch:
    """One serial model execution lane, with a stable Shared scratch owner.

    `row_policy(available_sms, rows)` returns a measured tactic or None. The
    optional `prepare_roles(layer, hidden, tactic)` creates borrowed-bank Gate
    and latent roles in eager setup. A caller may supply separately owned
    `shared_scratch`, sized before the first capture. A fixed-size local buffer
    is otherwise allocated at the first admitted eager call.
    """

    @classmethod
    def create(cls, layer, config, row_policy, *, ordinary_piecewise=False, **options):
        """Return a dispatcher for the loaded model hook, or None on a miss."""
        from flashinfer.experimental.bolt.gemm.blockscaled import NVFP4LinearWeight

        from vllm import envs
        from vllm.model_executor.layers.activation import ReLUSquaredActivation
        from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            GroupedTopKRouter,
        )
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )
        from vllm.model_executor.layers.quantization import modelopt_prq as prq
        from vllm.model_executor.layers.quantization import modelopt_prq_bolt as bolt

        if (
            config.model_config is None
            or config.lora_config is not None
            or not (
                ordinary_piecewise_admitted(config)
                if ordinary_piecewise
                else compile_admitted(config.compilation_config)
            )
            or envs.VLLM_BATCH_INVARIANT
            or not bolt.gb10_decode_enabled()
        ):
            return None
        parallel = config.parallel_config
        if (
            (
                parallel.tensor_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.data_parallel_size,
            )
            != (1, 1, 1)
            or parallel.enable_expert_parallel
            or parallel.enable_eplb
            or parallel.enable_dbo
            or parallel.use_sequence_parallel_moe
        ):
            return None
        spec = config.speculative_config
        if spec is not None and (
            spec.method != "dflash"
            or spec.enable_adaptive_verification
            or spec.num_speculative_tokens_per_batch_size is not None
        ):
            return None
        mixer = layer.mixer
        runner = mixer.experts
        method = runner.routed_experts.quant_method
        runtime = getattr(method, "runtime", None)
        shared = mixer.shared_experts
        d, u = mixer.fc1_latent_proj, mixer.fc2_latent_proj
        router = runner.router
        if (
            config.model_config.hf_text_config.model_type != "nemotron_h_puzzle"
            or not isinstance(runtime, prq.PrqMoERuntime)
            or (mixer.tp_size, mixer.ep_size, mixer.n_shared_experts) != (1, 1, 1)
            or mixer.is_sequence_parallel
            or shared is None
            or d is None
            or u is None
            or runner.routed_input_transform is not d
            or runner.routed_output_transform is not u
            or getattr(u, "accumulates_residual", False)
            or runner.routed_scale_mode is not RoutedScaleMode.OUTPUT
            or not isfinite(runner.routed_scaling_factor)
            or not isinstance(router, GroupedTopKRouter)
            or router.eplb_state is not None
            or (router.top_k, router.num_expert_group, router.topk_group) != (22, 1, 1)
            or router.scoring_func != "sigmoid"
            or router.routed_scaling_factor != 1.0
            or (
                runtime.hidden,
                runner.moe_config.hidden_dim,
                runner.moe_config.hidden_dim_unpadded,
            )
            != (1024, 1024, 1024)
            or runtime.layout.nonlinearity != "relu2"
            or type(shared.act_fn) is not ReLUSquaredActivation
            or not bolt.supports_decode_device(runtime.device)
        ):
            return None
        geometry = runtime.experts.plan.geometry
        if not bolt.supports_geometry(
            (
                geometry.num_experts,
                runtime.hidden,
                geometry.intermediate_size,
                router.top_k,
            )
        ):
            return None
        for projection, k, n in ((d, 4096, 1024), (u, 1024, 4096)):
            packed = getattr(projection, "b12x_block_weight", None)
            if (
                packed is None
                or packed.codec != "q8_0"
                or projection.bias is not None
                or (packed.in_features, packed.out_features) != (k, n)
            ):
                return None
        for projection, linear_type, k, n in (
            (shared.up_proj, ColumnParallelLinear, 4096, 5376),
            (shared.down_proj, RowParallelLinear, 5376, 4096),
        ):
            if (
                type(projection) is not linear_type
                or projection.tp_size != 1
                or projection.bias is not None
                or (projection.input_size, projection.output_size) != (k, n)
            ):
                return None
            quant = projection.quant_method
            if isinstance(quant, prq.ModelOptPrqLinearMethod):
                runtime_projection = getattr(quant, "runtime", None)
                if runtime_projection is None or (
                    runtime_projection.packed.in_features,
                    runtime_projection.packed.out_features,
                ) != (k, n):
                    return None
            elif type(quant) is UnquantizedLinearMethod:
                if (
                    projection.weight.dtype != torch.bfloat16
                    or projection.weight.shape != (n, k)
                ):
                    return None
            else:
                packed = getattr(projection, "b12x_nvfp4_packed_weight", None)
                query = getattr(projection, "b12x_nvfp4_plan_query", None)
                if (
                    not isinstance(packed, NVFP4LinearWeight)
                    or query is None
                    or query.activation_mode != "a16"
                    or projection.b12x_nvfp4_a16_max_tokens is not None
                    or (packed.in_features, packed.out_features) != (k, n)
                ):
                    return None
        prefix = method.prefix.removesuffix(".mixer.experts")
        # FULL decode graph widths: each gets an eager prepare before capture.
        widest = config.scheduler_config.max_num_seqs * runtime.decode_query
        full_widths = tuple(
            rows
            for rows in runtime.graph_sizes
            if 0 < rows <= min(widest, runtime.decode_capacity)
        )
        return cls(
            runtime,
            row_policy,
            layer_prefix=prefix,
            full_widths=full_widths,
            **options,
        )

    def __init__(
        self,
        runtime,
        row_policy,
        *,
        prepare_roles=None,
        scratch_bytes=None,
        shared_scratch=None,
        stream_factory=torch.cuda.Stream,
        layer_prefix=None,
        full_widths=(),
    ):
        if scratch_bytes is not None and scratch_bytes < 0:
            raise ValueError("Shared decode scratch size must be non-negative")
        if shared_scratch is not None and (
            shared_scratch.device != runtime.device
            or shared_scratch.dtype != torch.uint8
            or shared_scratch.ndim != 1
            or not shared_scratch.is_contiguous()
            or shared_scratch.data_ptr() % 16
            or (scratch_bytes is not None and shared_scratch.numel() < scratch_bytes)
        ):
            raise ValueError("Expected a stable aligned uint8 Shared scratch arena")
        self.runtime = runtime
        self.layer_prefix = layer_prefix
        self.row_policy = row_policy
        self.prepare_roles = prepare_roles
        self.stream_factory = stream_factory
        self.scratch_bytes = (
            scratch_bytes if shared_scratch is None else shared_scratch.numel()
        )
        self.scratch = shared_scratch
        self.full_widths = full_widths
        self.executions = {}
        self.logged_captures = set()
        self.logged_fallbacks = set()
        # (resource, rows) -> why the width runs the ordinary layer body.
        self.disabled_widths = {}
        self.streams = {}
        self.main_resource = None
        self.current_main = None

    def _log_capture(self, rows, available_sms, tactic):
        if self.layer_prefix is None:
            return
        bank = self.runtime.decode_experts.plan.prepared_format.packing.value
        key = (rows, available_sms, tactic, bank)
        if key in self.logged_captures:
            return
        self.logged_captures.add(key)
        routed = "ordinary"
        if tactic.full_programmatic is not None:
            routed = (
                "full_programmatic" if tactic.full_programmatic else "full_complete"
            )
            family = routed
        elif tactic.order is SharedOrder.ALL_AFTER_TOPK:
            family = "broad_after_topk"
        elif tactic.order is SharedOrder.EARLY:
            family = (
                "broad_three_streams"
                if tactic.separate_latent_stream
                else "broad_two_streams"
            )
        else:
            family = f"broad_{tactic.order.value}"
        up, down = (tactic.shared_up or "loaded", tactic.shared_down or "loaded")
        logger.info(
            "Bolt mixed A16 capture active layer=%s rows=%d available_sms=%d tactic=%s "
            "order=%s routed=%s routed_grid=%s shared_up_after_gate=%s "
            "latent_stream=%s fp32_gate=%s compact_latent=%s early_topk=%s "
            "fused_latent_up=%s "
            "shared_up=%s shared_down=%s packing=%s",
            self.layer_prefix,
            rows,
            available_sms,
            family,
            tactic.order.value,
            routed,
            tactic.routed_grid_size,
            tactic.shared_up_after_gate,
            tactic.separate_latent_stream,
            tactic.fp32_gate,
            tactic.compact_latent,
            tactic.topk_before_latent,
            tactic.fused_latent_up,
            up,
            down,
            bank,
        )

    def _log_fallback(self, rows, reason):
        """Once per width and reason: a FULL capture keeps the ordinary body."""
        if self.layer_prefix is None or (rows, reason) in self.logged_fallbacks:
            return
        self.logged_fallbacks.add((rows, reason))
        logger.info(
            "Bolt mixed A16 capture inactive layer=%s rows=%d reason=%s",
            self.layer_prefix,
            rows,
            reason,
        )

    def _prepare(self, layer, hidden, tactic, main, side):
        rows = hidden.shape[0]
        if tactic.topk_before_latent:
            from vllm.model_executor.layers.fused_moe.router import grouped_topk_router

            router = layer.mixer.experts.router
            if (
                type(router) is not grouped_topk_router.GroupedTopKRouter
                or tactic.order is not SharedOrder.ALL_AFTER_TOPK
                or not tactic.separate_latent_stream
            ):
                return None
        if tactic.fused_latent_up and not tactic.compact_latent:
            raise ValueError("Fused Latent Up requires the compact latent plan")
        shared = layer.mixer.shared_experts
        green_l3 = physical_l59 = False
        if tactic.shared_up_bf16_relu2:
            from vllm.model_executor.layers.activation import ReLUSquaredActivation

            from .nemotron_bolt_decode import (
                _L3_GROUPED_FORMAT,
                _L59_PHYSICAL_RELU2_FORMAT,
                _L70_PHYSICAL_RELU2_FORMAT,
                _format_key,
            )

            resource = decode_stream_resource(main, hidden.device)
            down_query = getattr(shared.down_proj, "b12x_nvfp4_plan_query", None)
            green = resource is not None and resource[0] == 40
            native_nvfp4 = (
                green and down_query is not None and down_query.activation_mode == "a16"
            )
            green_l3 = (
                green
                and resource[:2] == (40, 48)
                and bool(resource[2])
                and _format_key(layer.mixer, self.runtime) == _L3_GROUPED_FORMAT
                and tactic.order is SharedOrder.ALL_AFTER_TOPK
                and tactic.topk_before_latent
                and tactic.separate_latent_stream
                and tactic.compact_latent
                and tactic.fused_latent_up
                and tactic.full_programmatic is None
                and tactic.routed_grid_size in (None, 120)
                and tactic.shared_down is None
                and tactic.serial_latent_down
                and tactic.latent_up_capture_preload
                and not tactic.early_prq1_pack
                and not tactic.prq1_whole_fc1
                and not tactic.prq1_whole_fc2
                and not tactic.shared_wait_after_gate
                and not tactic.latent_up_preload_from_routed_sum
            )
            physical_l70 = (
                resource == (48, 48, 0)
                and _format_key(layer.mixer, self.runtime) == _L70_PHYSICAL_RELU2_FORMAT
                and _held_physical_l70_relu2(shared, tactic, rows, routed_grid_size=144)
            )
            physical_l59 = (
                resource == (48, 48, 0)
                and _format_key(layer.mixer, self.runtime) == _L59_PHYSICAL_RELU2_FORMAT
                and _held_physical_l59_relu2(shared, tactic, rows)
            )
            if (
                rows != 8
                or not isinstance(shared.act_fn, ReLUSquaredActivation)
                or not (native_nvfp4 or green_l3 or physical_l70 or physical_l59)
            ):
                raise ValueError(
                    "Fused Shared Up requires a held M8 A16 ReLU2 schedule"
                )
        if tactic.latent_up_wait_for_shared_addend and not physical_l59:
            raise ValueError(
                "Late Latent Up wait requires physical48 M8 with completed Sum "
                "and launch-ordered Shared Down"
            )
        up = _shared_projection(
            shared.up_proj,
            rows=rows,
            n=5376,
            k=4096,
            tactic=tactic.shared_up,
            bf16_relu2=tactic.shared_up_bf16_relu2,
        )
        full = None
        if tactic.full_programmatic is None:
            down = _shared_projection(
                shared.down_proj, rows=rows, n=4096, k=5376, tactic=tactic.shared_down
            )
        else:
            from .mixed_decode_full import MixedDecodeFull

            if tactic.order is not SharedOrder.DOWN_AFTER_ROUTED:
                raise ValueError("Tuned Routed requires delayed Shared Down")
            full = MixedDecodeFull.prepare(
                self.runtime,
                shared.down_proj,
                rows=rows,
                main=main,
                side=side,
                tactic=tactic.shared_down,
                programmatic=tactic.full_programmatic,
                routed_grid_size=tactic.routed_grid_size,
            )
            if full is None:
                return None
            down = None
        needed = max((p.scratch_bytes for p in (up, down) if p is not None), default=0)
        if self.scratch_bytes is None:
            self.scratch_bytes = max(
                needed,
                *(
                    getattr(
                        getattr(p.quant_method, "runtime", None), "workspace_bytes", {}
                    ).get(True, 0)
                    for p in (shared.up_proj, shared.down_proj)
                ),
            )
        if needed > self.scratch_bytes:
            raise ValueError("Shared decode tactic exceeds the fixed scratch budget")
        if self.scratch is None and self.scratch_bytes:
            self.scratch = torch.empty(
                self.scratch_bytes, dtype=torch.uint8, device=hidden.device
            )
        roles = (
            DecodeRoles()
            if self.prepare_roles is None
            else self.prepare_roles(layer, hidden, tactic)
        )
        if not isinstance(roles, DecodeRoles):
            raise TypeError("Expected prepared DecodeRoles for the selected tactic")
        if tactic.shared_wait_after_gate and (
            rows != 8
            or tactic.order is not SharedOrder.ALL_AFTER_TOPK
            or not tactic.topk_before_latent
            or not tactic.separate_latent_stream
            or not tactic.fp32_gate
            or roles.gate is None
            or tactic.shared_up_after_gate
            or tactic.early_prq1_pack
            or tactic.full_programmatic is not None
        ):
            raise ValueError(
                "The earlier Shared wait requires the M8 FP32 Gate, "
                "separate Latent and late-pack tactic"
            )
        early_packer = None
        if tactic.shared_wait_before_early_pack and (
            not tactic.early_prq1_pack
            or not tactic.topk_before_latent
            or tactic.order is not SharedOrder.ALL_AFTER_TOPK
            or tactic.shared_wait_after_gate
            or tactic.shared_up_after_gate
        ):
            raise ValueError(
                "Moving the Shared wait requires the M8 logits-only early-pack tactic"
            )
        if tactic.early_prq1_pack:
            from flashinfer.experimental.bolt.moe._shared.kernels.w4a16.route_pack import (
                EarlyPRQ1RoutePacker,
            )

            resource = decode_stream_resource(main, hidden.device)
            if (
                rows != 8
                or full is not None
                or not tactic.topk_before_latent
                or resource is None
                or resource[0] not in (40, 48)
            ):
                raise ValueError(
                    "Early PRQ1 packing requires the exact GB10 M8 logits-only tactic"
                )
            weight_plan = self.runtime.decode_experts.plan
            geometry, source = weight_plan.geometry, weight_plan.source
            if geometry.num_experts == 384 and (
                (resource[0], geometry.hidden_size, geometry.intermediate_size)
                != (40, 1024, 2048)
                or (
                    source.prq_codec,
                    source.p1_codebook,
                    source.prq2_group_size,
                )
                != ("p1", "dual32", 128)
                or not source.prq_static_input
                or source.prq_w2s
                or weight_plan.prepared_format.packing.value != "prq1_compact_paired"
                or tactic.prq1_whole_fc1
                or tactic.prq1_whole_fc2
                or tactic.routed_grid_size is not None
            ):
                raise ValueError(
                    "E384 early packing requires trained Green40 L72 paired decode"
                )
            if tactic.prq1_grouped_early_pack and (
                resource[:2] != (40, 48)
                or not resource[2]
                or geometry.num_experts != 384
                or not tactic.shared_wait_before_early_pack
                or not tactic.serial_latent_down
                or not tactic.latent_up_capture_preload
                or tactic.latent_up_preload_from_routed_sum
            ):
                raise ValueError(
                    "Grouped early packing requires the trained Green40 L72 "
                    "mixed schedule"
                )
            early_packer = EarlyPRQ1RoutePacker(
                hidden.device,
                geometry.num_experts,
                grouped_g128=tactic.prq1_grouped_early_pack,
            )
        preload_plan = None
        if tactic.latent_up_capture_preload and rows == 8 and roles.latent is not None:
            resource = decode_stream_resource(main, hidden.device)
            if (
                resource is not None
                and resource[:2] in ((40, 48), (48, 48))
                and bool(resource[2]) == (resource[0] == 40)
            ):
                allow_preload = not tactic.latent_up_preload_from_both or resource[
                    :2
                ] == (40, 48)
                if not allow_preload and resource == (48, 48, 0):
                    from .nemotron_bolt_decode import (
                        _format_key,
                        _held_l65_physical_preload,
                    )

                    allow_preload = _held_l65_physical_preload(
                        _format_key(layer.mixer, self.runtime), tactic, both_edges=True
                    )
                if allow_preload:
                    from .latent_up_capture import prepare_latent_up_preload

                    if (
                        green_l3
                        and tactic.routed_grid_size == 120
                        and tactic.fp32_gate
                        and not tactic.latent_up_preload_from_both
                    ):
                        preload_plan = prepare_latent_up_preload(
                            roles.latent, preissue_five=True
                        )
                    elif tactic.latent_up_wait_for_shared_addend:
                        preload_plan = prepare_latent_up_preload(
                            roles.latent, wait_for_shared_addend=True
                        )
                    if preload_plan is None:
                        preload_plan = prepare_latent_up_preload(roles.latent)
        return _Execution(tactic, up, down, roles, full, early_packer, preload_plan)

    def _stream_pair(self, resource, *, separate_latent):
        pair = self.streams.get(resource)
        if pair is None:
            device = self.runtime.device
            if resource[2] == 0 and self.stream_factory is torch.cuda.Stream:
                pair = _primary_decode_stream_pair(device)
            else:
                pair = self.stream_factory(device=device), None
            if pair[0] == pair[1] or any(
                decode_stream_resource(stream, device) != resource
                for stream in pair
                if stream is not None
            ):
                return None
        side, latent = pair
        if separate_latent and latent is None:
            latent = self.stream_factory(device=self.runtime.device)
            if (
                decode_stream_resource(latent, self.runtime.device) != resource
                or latent == side
            ):
                return None
        self.streams[resource] = side, latent
        return side, latent if separate_latent else None

    def __call__(self, layer, hidden):
        """The MoE block on the normalized layer input, or None to decline."""
        capture = torch.cuda.is_current_stream_capturing()
        if (
            hidden.ndim != 2
            or hidden.shape[1] != 4096
            or hidden.dtype != torch.bfloat16
            or hidden.device != self.runtime.device
            or not hidden.is_cuda
            or not hidden.is_contiguous()
        ):
            if capture and hidden.ndim == 2:
                self._log_fallback(hidden.shape[0], "unsupported input")
            return None
        rows = hidden.shape[0]
        if not 0 < rows <= self.runtime.decode_capacity or not _decode_phase(
            rows, self.runtime
        ):
            if capture:
                self._log_fallback(rows, "not a decode step")
            return None
        main = torch.cuda.current_stream(hidden.device)
        if main != self.current_main:
            self.current_main = main
            self.main_resource = decode_stream_resource(main, self.runtime.device)
        resource = self.main_resource
        if resource is None:
            if capture:
                self._log_fallback(rows, "no stream resource")
            return None
        key = (resource, rows)
        execution = self.executions.get(key)
        if execution is None:
            if capture:
                self._log_fallback(
                    rows,
                    self.disabled_widths.get(key, "no eager prepare before capture"),
                )
                return None
            output = self._admit(layer, hidden, key, main)
            # Prepare the other FULL decode widths now, on zero rows: the
            # runner may warm only some widths eagerly before it captures.
            for width in self.full_widths:
                other = (resource, width)
                if other not in self.executions and other not in self.disabled_widths:
                    zeros = hidden.new_zeros(width, hidden.shape[1])
                    self._admit(layer, zeros, other, main)
            return output
        side, latent = self.streams[resource]
        if main == side or (execution.tactic.separate_latent_stream and main == latent):
            if capture:
                self._log_fallback(rows, "main stream is a decode side stream")
            return None
        output = self._run(
            layer,
            hidden,
            execution,
            main,
            side,
            latent if execution.tactic.separate_latent_stream else None,
            capturing=capture,
        )
        if capture:
            self._log_capture(rows, resource[0], execution.tactic)
        return output

    def run_prompt_a16(self, layer, hidden):
        """Replay a normally warmed Bolt Full recipe for proven prompt rows.

        Opt-in (VLLM_B12X_BOLT_PROMPT_A16=1), eager steps without speculative
        decoding only: `hidden` is the normalized input of a short prompt
        chunk that host metadata proves holds only original prompt tokens.
        """
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.quantization.utils.phase_split import (
            prompt_only_proven,
        )

        if (
            torch.compiler.is_compiling()
            or hidden.ndim != 2
            or hidden.shape[1] != 4096
            or hidden.dtype != torch.bfloat16
            or hidden.device != self.runtime.device
            or not hidden.is_cuda
            or not hidden.is_contiguous()
        ):
            return None
        rows = hidden.shape[0]
        if (
            rows not in (16, 64, 127)
            or rows > self.runtime.decode_capacity
            or rows not in self.runtime.graph_sizes
            or not prompt_only_proven(rows)
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
        ):
            return None

        from .nemotron_bolt_decode import _format_key

        formats = _format_key(layer.mixer, self.runtime)
        if formats not in (
            (256, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3"),
            (
                512,
                2560,
                "p2",
                128,
                128,
                "prq2_compact_n_major",
                ("nvfp4", "a16"),
                ("nvfp4", "a16"),
            ),
        ):
            return None
        main = torch.cuda.current_stream(hidden.device)
        resource = decode_stream_resource(main, self.runtime.device)
        if resource != (48, 48, 0):
            return None
        execution = self.executions.get((resource, rows))
        if execution is None or execution.full is None:
            return None
        full = execution.full
        side, latent = self.streams[resource]
        if main == side or (
            execution.tactic.separate_latent_stream
            and (latent is None or main == latent)
        ):
            return None
        key = (rows, 22, int(full.cue), True, False)
        prepared = full.routed.executions.get(key)
        if (
            prepared is None
            or prepared[0].state == "CLOSED"
            or prepared[1].prepared is None
            or prepared[1].prepared.closed
            or not self.runtime._scratch_current(prepared[2], capture=True)
        ):
            return None
        return self._run(
            layer,
            hidden,
            execution,
            main,
            side,
            latent if execution.tactic.separate_latent_stream else None,
            capturing=torch.cuda.is_current_stream_capturing(),
        )

    def _admit(self, layer, hidden, key, main):
        """Eager first call of one width: select, prepare, run, then publish."""
        if key in self.disabled_widths:
            return None
        rows = hidden.shape[0]
        tactic = self.row_policy(key[0][0], rows)
        if tactic is None:
            self.disabled_widths[key] = "no measured tactic"
            return None
        if not isinstance(tactic.order, SharedOrder):
            raise ValueError("A mixed decode tactic must select a SharedOrder")
        if tactic.shared_up_after_gate and (
            tactic.full_programmatic is None or not tactic.separate_latent_stream
        ):
            raise ValueError(
                "Deferred Shared Up requires Full and a separate latent Down stream"
            )
        pair = self._stream_pair(key[0], separate_latent=tactic.separate_latent_stream)
        if pair is None:
            self.disabled_widths[key] = "no decode stream pair"
            return None
        if any(stream == main for stream in pair if stream is not None):
            return None
        execution = self._prepare(layer, hidden, tactic, main, pair[0])
        if execution is None:
            self.disabled_widths[key] = "tactic refused at prepare"
            return None
        output = self._run(layer, hidden, execution, main, *pair, capturing=False)
        # Publish only after all selected plans have executed successfully.
        self.executions[key] = execution
        return output

    def _project(self, projection, selected, source):
        return (
            projection(source)[0]
            if selected is None
            else selected(source, scratch=self.scratch)
        )

    def _shared_up(self, shared, execution, norm):
        from vllm.model_executor.layers.fusion.fused_act_quant import (
            maybe_fused_act_quant,
        )

        up = self._project(shared.up_proj, execution.up, norm)
        if execution.tactic.shared_up_bf16_relu2:
            if execution.up is None or not execution.up.bf16_relu2:
                raise RuntimeError(
                    "Cannot skip Shared ReLU2 without its prepared fused plan"
                )
            return up
        return maybe_fused_act_quant(shared.act_fn, up, shared.down_proj)

    @staticmethod
    def _latent_down(runner, roles, norm):
        if roles.latent is not None:
            return roles.latent.down(norm)
        return runner.apply_routed_input_transform(norm)[0]

    def _run(
        self,
        layer,
        norm,
        execution,
        main,
        side,
        latent_stream,
        *,
        capturing,
    ):
        mixer = layer.mixer
        runner = mixer.experts
        shared = mixer.shared_experts
        roles = execution.roles
        order = execution.tactic.order

        if order is not SharedOrder.ALL_AFTER_TOPK:
            side.wait_stream(main)
        if (
            order is not SharedOrder.ALL_AFTER_TOPK
            and not execution.tactic.shared_up_after_gate
        ):
            with torch.cuda.stream(side):
                activated = self._shared_up(shared, execution, norm)
                if order is SharedOrder.EARLY:
                    shared_out = self._project(
                        shared.down_proj, execution.down, activated
                    )
        if latent_stream is not None:
            latent_stream.wait_stream(main)
            with torch.cuda.stream(latent_stream):
                latent = self._latent_down(runner, roles, norm)
        scores = mixer.gate(norm)[0] if roles.gate is None else roles.gate(norm)
        gate_wait = (
            capturing
            and execution.tactic.shared_wait_after_gate
            and execution.latent_up_preload_plan is not None
        )
        if gate_wait:
            side.wait_stream(main)
        if execution.tactic.shared_up_after_gate:
            # Only launch order changes. Shared already waits for Norm and
            # neither Gate nor latent Down supplies any of its input.
            with torch.cuda.stream(side):
                activated = self._shared_up(shared, execution, norm)
        early_routes = None
        if execution.tactic.topk_before_latent:
            # The admitted logits-only grouped router uses hidden states for
            # token extent and does not need the Latent Down values.
            weights, ids = runner.router.select_experts(
                hidden_states=norm, router_logits=scores, topk_indices_dtype=torch.int32
            )
            wait_before_pack = execution.tactic.shared_wait_before_early_pack
            if wait_before_pack:
                side.wait_stream(main)
            if execution.early_packer is not None:
                early_routes = execution.early_packer(ids)
            if not gate_wait and not wait_before_pack:
                side.wait_stream(main)
        if latent_stream is None:
            latent = self._latent_down(runner, roles, norm)
        else:
            main.wait_stream(latent_stream)
            norm.record_stream(latent_stream)
            latent.record_stream(main)
        if not execution.tactic.topk_before_latent:
            weights, ids = runner.router.select_experts(
                hidden_states=latent,
                router_logits=scores,
                topk_indices_dtype=torch.int32,
            )
            if order in (SharedOrder.DOWN_AFTER_TOPK, SharedOrder.ALL_AFTER_TOPK):
                side.wait_stream(main)
        if order is SharedOrder.DOWN_AFTER_TOPK:
            with torch.cuda.stream(side):
                shared_out = self._project(shared.down_proj, execution.down, activated)
        if execution.full is None:
            grid = execution.tactic.routed_grid_size
            if early_routes is not None:
                routed = self.runtime(
                    latent, weights, ids, early_prq1_routes=early_routes
                )
            elif execution.tactic.prq1_whole_fc1:
                routed = self.runtime(
                    latent,
                    weights,
                    ids,
                    routed_grid_size=grid,
                    prq1_whole_fc1=True,
                    prq1_whole_fc2=execution.tactic.prq1_whole_fc2,
                )
            elif grid is None:
                routed = self.runtime(latent, weights, ids)
            else:
                routed = self.runtime(latent, weights, ids, routed_grid_size=grid)
        else:
            routed = execution.full.run_routed(latent, weights, ids)
        if execution.full is not None:
            shared_out = execution.full.run_down(activated, norm, main, side, capturing)
        elif order is SharedOrder.DOWN_AFTER_ROUTED:
            side.wait_stream(main)
            with torch.cuda.stream(side):
                shared_out = self._project(shared.down_proj, execution.down, activated)
        elif order is SharedOrder.ALL_AFTER_TOPK:
            with torch.cuda.stream(side):
                activated = self._shared_up(shared, execution, norm)
                shared_out = self._project(shared.down_proj, execution.down, activated)
        if not execution.tactic.fused_latent_up:
            _, routed = runner._maybe_apply_routed_scale_to_output(None, routed)
            routed = (
                runner.apply_routed_output_transform(routed)
                if roles.latent is None
                else roles.latent.up(routed)
            )
        preload_inputs = None
        if capturing and execution.latent_up_preload_plan is not None:
            from .latent_up_capture import capture_u_inputs

            preload_inputs = capture_u_inputs(main, side)
        main.wait_stream(side)
        norm.record_stream(side)
        shared_out.record_stream(main)
        if execution.tactic.fused_latent_up:
            if preload_inputs is not None:
                from .latent_up_capture import admit_latent_up_preload

                if admit_latent_up_preload(
                    preload_inputs,
                    from_routed_sum=execution.tactic.latent_up_preload_from_routed_sum,
                    from_both=execution.tactic.latent_up_preload_from_both,
                ):
                    return roles.latent.finish(
                        routed,
                        shared_out,
                        plan=execution.latent_up_preload_plan,
                    )
            return roles.latent.finish(routed, shared_out)
        return shared_out + routed
