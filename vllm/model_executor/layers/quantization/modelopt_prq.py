# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ1/PRQ2/PRQ3 random-seed weights through FlashInfer B12X.

Decode steps run BF16 activations (A16) and pure prefill steps run NVFP4
activations (A4) on the same uint8 seed planes. The phase comes from host
attention metadata only, and PRQ ops are piecewise splitting ops so FULL decode
CUDA graphs capture A16 safely. Optional checkpoint scalars: `prefill_global`
(W2-s A4 scales), `input_scale` (static A4 quantizer multiplier 1/input_scale),
and `weight_scale_2` (per-tensor multiplier applied by B12X).
"""

import math
import os
import weakref
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from typing import Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    _layer_name_type,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import modelopt_prq_bolt as bolt
from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
    make_retained_g32_prefill,
    make_routed_prefill,
    ordinary_prefill_device,
    prefill_device_resource,
    pure_prefill_proven,
    retained_g16_packing_supported,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    HostTokenPartition,
    active_mixed_moe_rows,
    ordinary_moe_short_a16,
    preparing_mixed_decode_rows,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.platforms import current_platform
from vllm.utils.b12x import (
    B12xWarmupUnit,
    get_b12x_blockscaled,
    get_b12x_fused_moe,
)
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# Ops that hold PRQ layers; piecewise CUDA graphs split around them.
# Attention metadata fields of backends that split decode and prefill rows.
_SPLIT_FIELDS = ("num_decodes", "num_decode_tokens", "num_prefills")
_PRQ_SPLITTING_OPS = (
    "vllm::prq_linear_out",
    "vllm::prq_moe_forward_out",
)
# Routed prefill chunks in this token range run the B12X staged kernels. Up to
# 128 tokens the fused A4 loop is bitwise equal to them and faster on GB10.
_STAGED_PREFILL_TOKENS = (129, 131072)
_PREPARED_SHORT_A16_ROWS = 128
# (Group size, experts, intermediate width) -> (route rows, K128 stages).
_WIDE_TILED_A16_TACTICS = {
    (32, 320, 2048): (16, 4),
    (32, 384, 2304): (8, 3),
    (16, 256, 2304): (16, 4),
}


@dataclass(frozen=True)
class PrqCodec:
    """One PRQ weight format: checkpoint layout and B12X names.

    A layer of K input features stores `seed_columns(K)` seed columns of
    `seed_dtype` per output row (`seed_cols` columns per `seed_weights`
    weights) and `K / group_size` float8_e4m3fn scales. Checkpoints and the
    loader parameters hold the seeds as their `seed_bytes(K)` little-endian
    bytes (uint8)."""

    quant_algo: str  # ModelOpt quant_algo, e.g. "PRQ2"
    b12x_codec: str  # B12X seed codec, e.g. "p2"
    dense_recipe: str  # B12X blockscaled recipe, e.g. "prq2"
    seed_dtype: torch.dtype
    seed_weights: int  # weights per group of seed columns
    seed_cols: int = 1  # seed columns per seed_weights weights
    group_sizes: tuple[int, ...] = (128,)  # routed scale groups
    dense_group_sizes: tuple[int, ...] = (128,)  # dense scale groups
    staged_prefill_required: bool = False  # no fused A4 kernel above 128 tokens
    default_codebook: str | None = None  # PRQ1 seed codebook

    def seed_columns(self, k: int) -> int:
        return k // self.seed_weights * self.seed_cols

    def seed_bytes(self, k: int) -> int:
        return self.seed_columns(k) * self.seed_dtype.itemsize

    def in_features(self, seed_bytes: int) -> int:
        columns = seed_bytes // self.seed_dtype.itemsize
        return columns // self.seed_cols * self.seed_weights

    def moe_source(
        self,
        moe,
        group_size: int,
        codebook: str | None = None,
        w2s: bool = False,
        static_input: bool = False,
    ):
        """The B12X `PackedSource` of routed experts in this format."""
        extra: dict[str, Any] = {}
        if w2s:
            extra["prq_w2s"] = True
        if static_input:
            extra["prq_static_input"] = True
        if self.b12x_codec != "p2":
            extra["prq_codec"] = self.b12x_codec
        if codebook is not None:
            extra["p1_codebook"] = codebook
        return moe.PackedSource(format="prq2", prq2_group_size=group_size, **extra)


PRQ2 = PrqCodec(
    "PRQ2",
    "p2",
    "prq2",
    torch.uint16,
    seed_weights=8,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(256, 128, 64, 32, 16),
)
PRQ1 = PrqCodec(
    "PRQ1",
    "p1",
    "prq1",
    torch.uint16,
    seed_weights=16,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(256, 128, 64, 32, 16),
    staged_prefill_required=True,
    default_codebook="dual32",
)
PRQ3 = PrqCodec(
    "PRQ3",
    "p3",
    "prq3",
    torch.int32,
    seed_weights=32,
    seed_cols=3,
    group_sizes=(128, 32, 16),
    dense_group_sizes=(256, 128, 64, 32, 16),
    staged_prefill_required=True,
)
PRQ_CODECS = {codec.quant_algo: codec for codec in (PRQ1, PRQ2, PRQ3)}
PRQ_QUANT_ALGOS = tuple(PRQ_CODECS)


def _require_prq_b12x(codec: "PrqCodec") -> None:
    """Fail at config time when the installed FlashInfer lacks the B12X PRQ API."""
    moe, dense = get_b12x_fused_moe(), get_b12x_blockscaled()
    weights_cls = getattr(moe, "PRQ2Weights", None)
    fields = getattr(weights_cls, "__dataclass_fields__", ())
    if (
        moe is None
        or dense is None
        or weights_cls is None
        or (fields and "w13_weight_scale_2" not in fields)
    ):
        raise ValueError(
            f"{codec.quant_algo} weights require flashinfer-python>=0.7.9 "
            "with the B12X PRQ API"
        )


def prq_codec(quant_algo: str) -> PrqCodec:
    """The codec of a PRQ quant_algo, or ValueError."""
    try:
        return PRQ_CODECS[quant_algo.upper()]
    except KeyError as e:
        raise ValueError(f"unsupported PRQ format {quant_algo}") from e


@dataclass(frozen=True)
class PrqRecipe:
    """The parsed `quantized_layers` entry of one PRQ layer."""

    codec: PrqCodec
    group_size: int
    w2_group_size: int  # routed experts' FC2 scale group; group_size elsewhere
    codebook: str | None = None  # PRQ1 seed codebook

    @property
    def staged_prefill_required(self) -> bool:
        """B12X runs PRQ1, PRQ3 and G32/G16 prefill above 128 tokens only in
        the staged kernels."""
        return self.codec.staged_prefill_required or self.group_size != 128


def prq_recipe(recipe: dict[str, Any], prefix: str) -> PrqRecipe:
    """Parse and check a PRQ layer recipe, or raise ValueError."""
    codec = prq_codec(str(recipe.get("quant_algo", "")))
    group = recipe.get("group_size")
    w2_group = recipe.get("moe_w2_group_size", group)
    # Dense-only groups are checked again where a routed layer uses them.
    groups = codec.group_sizes + codec.dense_group_sizes
    if group not in groups or w2_group != group:
        raise ValueError(
            f"unsupported {codec.quant_algo} recipe for {prefix}: {recipe}; expected "
            f"group_size in {tuple(sorted(set(groups), reverse=True))} and "
            "moe_w2_group_size equal to it"
        )
    book = None
    if codec.default_codebook is not None:
        book = str(recipe.get("seed_decode_codebook", codec.default_codebook)).lower()
        if book != codec.default_codebook:
            raise ValueError(
                f"{codec.quant_algo} seed_decode_codebook must be "
                f"{codec.default_codebook}: {prefix}"
            )
    if str(recipe.get("scale_kind", "direct")).lower() != "direct":
        raise ValueError(
            f"{prefix}: PRQ scale_kind {recipe['scale_kind']!r} is not supported "
            "(only direct group scales)"
        )
    return PrqRecipe(codec, group, w2_group, book)


@dataclass(frozen=True)
class PrqMoELayout:
    """How routed experts with one vLLM activation map to B12X."""

    nonlinearity: str  # B12X nonlinearity, e.g. "relu2"
    w13_parts: int  # FC1 row blocks: 1 (up), 2 (gate and up)
    shard_ids: tuple[str, ...]  # checkpoint projections in FC1 row order, then "w2"


# MoEActivation -> layout of the routed experts PRQ supports.
PRQ_MOE_LAYOUTS = {
    MoEActivation.RELU2_NO_MUL: PrqMoELayout("relu2", 1, ("w1", "w2")),
}


def prq_moe_layout(activation: MoEActivation) -> PrqMoELayout:
    layout = PRQ_MOE_LAYOUTS.get(activation)
    if layout is None:
        raise ValueError(
            f"PRQ routed experts do not support activation {activation.value}; "
            f"supported: {sorted(a.value for a in PRQ_MOE_LAYOUTS)}"
        )
    return layout


# --------------------------------------------------------------------------
# Engine settings shared by the dense and routed runtimes.
# --------------------------------------------------------------------------


def _decode_query(config) -> int:
    """New tokens of the widest decode request: 1 + K speculative tokens plus
    any extra drafting slots (vLLM's own decode/prefill builders use the same
    limit)."""
    from vllm.v1.attention.backend import max_decode_query_len

    return max_decode_query_len(config)


def _decode_capacity(config) -> int:
    """Rows of the A16 decode plans: the largest decode step, padded up to a
    CUDA graph size, and at most the largest graph size (FULL decode graphs are
    no larger). Larger eager decode steps run A16 in pieces of this size."""
    rows = config.scheduler_config.max_num_seqs * _decode_query(config)
    sizes = config.compilation_config.cudagraph_capture_sizes or ()
    return min(
        (size for size in sizes if size >= rows), default=max(sizes, default=rows)
    )


def _pieces(start: int, stop: int, size: int):
    """Row slices of at most `size` rows that cover [start, stop)."""
    return [slice(i, min(i + size, stop)) for i in range(start, stop, size)]


def _graph_sizes(config) -> tuple[int, ...]:
    """Row counts that FULL CUDA graphs capture; () when vLLM runs eagerly.

    The runtimes plan and warm these sizes at load time, and refuse to capture
    a size that did not run eagerly first. With speculative decoding each size
    is also rounded up to whole requests (Model Runner V2). Piecewise graphs
    split around the PRQ ops (see the module docstring)."""
    compilation = config.compilation_config
    mode = getattr(compilation.cudagraph_mode, "name", "NONE")
    if config.model_config.enforce_eager or mode == "NONE":
        return ()
    if getattr(compilation, "use_breakable_cudagraph", False):
        raise ValueError(
            "PRQ does not support breakable CUDA graphs; set "
            "VLLM_USE_BREAKABLE_CUDAGRAPH=0"
        )
    if mode == "FULL":
        raise ValueError(
            "PRQ runs decode in A16 and prefill in A4; cudagraph_mode=FULL "
            "captures mixed batches. Use FULL_AND_PIECEWISE or FULL_DECODE_ONLY."
        )
    if envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY:
        raise ValueError("PRQ CUDA graphs require natural routing")
    # The runner resolves the final graph mode after loading (speculative
    # decoding can turn FULL_DECODE_ONLY into PIECEWISE): split around the PRQ
    # ops whenever the graph is split.
    if compilation.splitting_ops is not None:
        for op in _PRQ_SPLITTING_OPS:
            if op not in compilation.splitting_ops:
                compilation.splitting_ops.append(op)
    sizes = set(compilation.cudagraph_capture_sizes or ())
    # The target runner captures 1 + K tokens per request (no drafting slots).
    speculative = config.speculative_config
    query = 1 + ((speculative and speculative.num_speculative_tokens) or 0)
    if query > 1 and sizes:
        sizes |= {-(-size // query) * query for size in sizes}
    largest = getattr(compilation, "max_cudagraph_capture_size", None) or 0
    if sizes and largest:
        sizes.add(largest)
    return tuple(sorted(sizes))


def _token_capacity(config, graph_sizes) -> int:
    """The largest call in rows: a scheduled step or a graph size."""
    scheduler = config.scheduler_config
    return max(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_scheduled_tokens or 0,
        *(config.compilation_config.cudagraph_capture_sizes or []),
        *graph_sizes,
    )


def _prefill_rows(config, graph_sizes) -> int:
    """The largest reachable call in rows: the token capacity, capped by what the
    running sequences can hold (the profile run is capped the same way)."""
    scheduler = config.scheduler_config
    return min(
        _token_capacity(config, graph_sizes),
        scheduler.max_num_seqs * config.model_config.max_model_len,
    )


def _check_parallel(config) -> None:
    if envs.VLLM_BATCH_INVARIANT:
        raise ValueError("PRQ does not support VLLM_BATCH_INVARIANT=1")
    if getattr(config, "weight_transfer_config", None) is not None:
        raise ValueError("PRQ does not support weight transfer")
    spec = getattr(config, "speculative_config", None)
    models = (
        getattr(config, "model_config", None),
        getattr(spec, "target_model_config", None),
        getattr(spec, "draft_model_config", None),
    )
    if any(getattr(m, "enable_sleep_mode", False) for m in models):
        raise ValueError("PRQ does not support sleep mode")
    offload = getattr(config, "offload_config", None)
    if offload is not None and (
        offload.prefetch.offload_group_size > 0 or offload.uva.cpu_offload_gb > 0
    ):
        raise ValueError("PRQ does not support weight offloading")
    parallel = config.parallel_config
    # Context parallelism also changes the decode/prefill split (Mamba's
    # decode threshold falls back to 1).
    for field in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, field, 1) != 1:
            raise ValueError(f"PRQ requires {field}=1")
    for field in ("enable_expert_parallel", "enable_eplb", "enable_dbo"):
        if getattr(parallel, field, False):
            raise ValueError(f"PRQ requires {field}=False")


def _step_split(context) -> tuple[int | None, int | None, int | None]:
    """(decode rows, longest query, active request count) from host attention
    metadata, cached once per step on the forward context."""
    metadata = context.attn_metadata
    cached = getattr(context, "_prq_step_split", None)
    if cached is not None and cached[0] is metadata:
        return cached[1]
    decode = longest = requests = None
    seen: set[int] = set()
    for group in metadata if isinstance(metadata, list) else [metadata]:
        for item in group.values() if isinstance(group, dict) else [group]:
            if id(item) in seen:
                continue
            seen.add(id(item))
            max_q = getattr(item, "max_query_len", None)
            if isinstance(max_q, int):
                longest = max(longest or 0, max_q)
                if max_q > 0 and max_q == getattr(item, "num_actual_tokens", None):
                    requests = max(requests or 0, 1)
            prefill_tokens = getattr(item, "num_prefill_tokens", None)
            if getattr(item, "num_prefills", None) == 1 and isinstance(
                prefill_tokens, int
            ):
                # FlashInfer and Mamba metadata omit max_query_len.
                longest = max(longest or 0, prefill_tokens)
            decodes, decode_tokens, prefills = (
                getattr(item, f, None) for f in _SPLIT_FIELDS
            )
            if not (
                isinstance(decodes, int)
                and isinstance(decode_tokens, int)
                and isinstance(prefills, int)
            ):
                continue
            spec_tokens = getattr(item, "num_spec_decode_tokens", None)
            decode_tokens += spec_tokens if isinstance(spec_tokens, int) else 0
            decode = max(decode or 0, decode_tokens)
            spec_reqs = getattr(item, "num_spec_decodes", None)
            requests = max(
                requests or 0,
                decodes + prefills + (spec_reqs if isinstance(spec_reqs, int) else 0),
            )
    split = (decode, longest, requests)
    context._prq_step_split = (metadata, split)
    return split


def _decode_rows(rows: int, decode_query: int, single_request: bool = False) -> int:
    """How many of the step's `rows` run as decode (A16): 0 or `rows`.

    FULL CUDA graphs always run A16. Calls without a forward context (compiled
    encoders) run A4. Otherwise, a step with any decode token runs all rows A16
    and only a pure prefill step runs A4; with speculative decoding
    (`decode_query` > 1), only a lone request with `longest > decode_query`
    proves pure prefill."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if preparing_mixed_decode_rows(rows, decode_query):
        return rows
    if not is_forward_context_available():
        return 0
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return rows
    scoped = active_mixed_moe_rows(rows)
    if scoped is not None and scoped.decode_query == decode_query:
        return scoped.decode_rows
    proof = context.host_token_partition
    if (
        isinstance(proof, HostTokenPartition)
        and proof.ordinary_moe_decode_rows == 0
        and 129 <= rows == proof.logical_rows == proof.physical_rows
        and proof.decode_query == decode_query
    ):
        return 0
    if (
        context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        return rows
    decode, longest, requests = _step_split(context)
    if decode is None and longest is None:
        return 0
    one = requests == 1 or (requests is None and single_request)
    if decode_query > 1:
        return 0 if one and longest is not None and longest > decode_query else rows
    if decode is not None:
        return rows if decode > 0 else 0
    assert longest is not None
    if longest <= decode_query or not one:
        if longest > decode_query:
            logger.warning_once(
                "PRQ: the attention backend reports no decode/prefill split, so "
                "steps with prefill tokens run all rows with BF16 activations"
            )
        return rows
    return 0


def _trace_dispatch(rows: int) -> bool:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if rows != 8 and rows < 1024:
        return False
    if not is_forward_context_available():
        return False
    context = get_forward_context()
    if rows == 8:
        return torch.cuda.is_current_stream_capturing()
    # Exclude dummy profile and workspace calls without attention metadata.
    return _step_split(context)[1] is not None


def _check_capture(rows: int, graph_sizes, warmed) -> None:
    """Allow capture of row counts up to the largest graph size that ran eagerly,
    in FULL (decode) graphs only."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    # FULL graphs capture with the runtime mode FULL (V1 runner) or NONE (Model
    # Runner V2); a PIECEWISE capture means the PRQ ops were not split out.
    if (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
    ):
        raise RuntimeError(
            "PRQ ops must not be captured in piecewise CUDA graphs; they are "
            f"splitting ops ({', '.join(_PRQ_SPLITTING_OPS)})"
        )
    limit = max(graph_sizes, default=0)
    if rows > limit:
        raise RuntimeError(
            f"PRQ graph capture of {rows} rows is above the largest planned "
            f"CUDA graph size {limit}"
        )
    if rows not in warmed:
        raise RuntimeError(
            f"PRQ graph capture of {rows} rows requires an eager call of that size"
        )


# PRQ linear layers by prefix, for compiled calls without a forward context (a
# compiled multimodal encoder runs before the decoder step sets one).
_LINEAR_LAYERS: "dict[str, weakref.WeakSet[torch.nn.Module]]" = {}


def _register_linear_layer(prefix: str, layer: torch.nn.Module) -> None:
    _LINEAR_LAYERS.setdefault(prefix, weakref.WeakSet()).add(layer)


def _linear_layer(prefix: str) -> torch.nn.Module:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available():
        return get_forward_context().no_compile_layers[prefix]
    owners = list(_LINEAR_LAYERS.get(prefix, ()))
    if len(owners) == 1:
        return owners[0]
    if len(owners) > 1:
        # The compiled call names the layer by prefix only; it must not pick
        # another model's weights.
        raise RuntimeError(
            f"PRQ layer {prefix} runs without a forward context (a compiled "
            "multimodal encoder) while several models in this process have a "
            "layer of that name; run one such model per process"
        )
    raise KeyError(f"no live PRQ layer {prefix}")


def _workspace_views(specs, device) -> tuple[torch.Tensor, ...]:
    """Views of vLLM's shared workspace; fresh tensors outside a worker."""
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    specs = [(tuple(shape), dtype) for shape, dtype in specs]
    if not specs:
        return ()
    if not is_workspace_manager_initialized():
        return tuple(torch.empty(s, dtype=d, device=device) for s, d in specs)
    if _on_shared_experts_stream():
        raise RuntimeError(
            "PRQ layers must not run on vLLM's auxiliary CUDA stream (for "
            "example shared experts run outside MoERunner: set "
            "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1)"
        )
    return tuple(current_workspace_manager().get_simultaneous(*specs))


def _workspace_lane_state() -> dict[str, Any] | None:
    """Per-(ubatch, lane) scratch tracking stored in WorkspaceManager."""
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        return None
    return current_workspace_manager().get_persistent_resource(
        "prq_moe_lane", lambda: {"ptr": None, "runtimes": weakref.WeakSet()}
    )


def _on_shared_experts_stream() -> bool:
    """Whether the current CUDA stream is vLLM's auxiliary stream (shared
    experts and other overlapped work)."""
    from vllm.utils.torch_utils import aux_stream

    stream = aux_stream()
    return stream is not None and torch.cuda.current_stream() == stream


def _storage(tensors) -> int | None:
    return tensors[0].untyped_storage().data_ptr() if tensors else None


def _aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


_OPTIONAL_SCALARS = ("prefill_global", "input_scale", "weight_scale_2")


def _register_scalar_buffer(layer, name: str, shape, loader, shards) -> None:
    """Register an optional CPU float32 scalar buffer (NaN = absent)."""
    layer.register_buffer(
        name, torch.full(shape, float("nan"), dtype=torch.float32, device="cpu")
    )
    buf = getattr(layer, name)
    buf.weight_loader = loader
    buf.dummy_weight_value = float("nan")
    buf.w2s_loaded = set()
    buf.w2s_shards = tuple(shards)
    buf.prq_name = name


def _store_scalar(param, loaded_weight, shard, index, name: str) -> None:
    """Validate one finite positive float32 scalar and enforce shard agreement."""
    if loaded_weight.numel() != 1 or loaded_weight.dtype != torch.float32:
        raise ValueError(
            f"invalid PRQ scalar {name}: expected one float32, got "
            f"{loaded_weight.dtype}{tuple(loaded_weight.shape)}"
        )
    value = loaded_weight.reshape(()).to(param.device)
    if not bool(torch.isfinite(value)) or not bool(value > 0):
        raise ValueError(f"PRQ scalar {name} must be finite and positive")
    current = param.data[index]
    if not bool(torch.isnan(current)) and not bool(current == value):
        raise ValueError(
            f"PRQ {name}: projections of one GEMM have different {param.prq_name}"
        )
    current.copy_(value)
    param.w2s_loaded.add((shard, index))


def _load_scalar(
    param, name: str, *, kind: str = "prefill_global"
) -> torch.Tensor | None:
    """Return loaded optional scalar(s), or None if absent (or all-1 weight_scale_2)."""
    if not param.w2s_loaded:
        if not bool(torch.isnan(param.data).all()):
            raise ValueError(
                f"PRQ {name}: {param.prq_name} written without the PRQ weight loader"
            )
        return None
    indices = range(param.numel()) if param.dim() else [()]
    if param.w2s_loaded != {(sh, i) for sh in param.w2s_shards for i in indices}:
        raise ValueError(
            f"PRQ {name}: {param.prq_name} must be given for every projection"
        )
    values = param.data.reshape(-1).contiguous()
    if kind == "input_scale":
        if not bool((values == values[0]).all()):
            raise ValueError(f"PRQ {name}: static input scales differ within the layer")
        if not bool(torch.isfinite(1.0 / values[0])):
            raise ValueError(f"PRQ {name}: 1 / input_scale is not a finite float32")
        logger.info_once("PRQ static A4 input scales loaded (A4 rows only)")
        return values[:1].clone()
    if kind == "weight_scale_2":
        return None if bool((values == 1).all()) else values
    if param.prq_name.endswith("prefill_global"):
        logger.info_once("PRQ W2-s prefill globals loaded (A4 rows only)")
    return values


def _copy_dense_scalar(param, loaded_weight, loaded_shard_id=None, *args, **kwargs):
    """Dense weight loader for replicated optional scalars."""
    if loaded_shard_id is None:
        shards = param.w2s_shards
    elif isinstance(loaded_shard_id, tuple):
        shards = loaded_shard_id
    else:
        shards = (loaded_shard_id,)
    name = ".".join(filter(None, (getattr(param, "prq_layer", ""), param.prq_name)))
    for shard in shards:
        _store_scalar(param, loaded_weight, shard, (), name)


# --------------------------------------------------------------------------
# Dense layers (shared experts).
# --------------------------------------------------------------------------


@torch.library.custom_op("vllm::prq_linear_out", mutates_args=("out",))
def _prq_linear_out_op(
    x: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor, prefix: str
) -> None:
    """Dense PRQ call into a caller output. As a piecewise splitting op its output
    must keep its address between capture and replay (the next graph piece reads
    it), so the caller allocates `out` in traced code, as for attention."""
    _linear_layer(prefix).quant_method.runtime(x, bias, out=out)


@_prq_linear_out_op.register_fake
def _prq_linear_out_fake(x, bias, out, prefix) -> None:
    return None


def _supports_relu2_input_transform() -> bool:
    """Cold compatibility check; never prepares a plan or queries a device."""
    import inspect

    function = getattr(get_b12x_blockscaled(), "plan_regimes", None)
    if not callable(function):
        return False
    try:
        parameter = inspect.signature(inspect.unwrap(function)).parameters.get(
            "_input_transform"
        )
    except (TypeError, ValueError):
        return False
    return (
        parameter is not None
        and parameter.kind
        in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and parameter.default == "identity"
    )


class PrqLinearRuntime:
    """Prepared B12X PRQ dense matrix: an A16 plan for decode rows and an A4
    plan for prefill rows (A16 for Mamba Z), on the same packed weight."""

    single_request = False  # the engine schedules one request (max_num_seqs 1)

    def __init__(
        self,
        seeds: torch.Tensor,
        scales: torch.Tensor,
        *,
        codec: PrqCodec = PRQ2,
        capacity: int,
        graph_sizes: tuple[int, ...],
        decode_capacity: int,
        decode_query: int = 1,
        prefill_a16: bool = False,
        codebook: str | None = None,
        prefill_global: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        weight_scale_2: torch.Tensor | None = None,
        shared_decode: bool = False,
        prefill_relu2: bool = False,
        shared_prefill_capture: bool = False,
    ):
        if type(shared_prefill_capture) is not bool:
            raise TypeError("shared prefill capture option must be bool")
        api = get_b12x_blockscaled()
        assert api is not None
        self.api = api
        if weight_scale_2 is not None and prefill_global is not None:
            raise ValueError(
                "PRQ dense layers do not support weight_scale_2 together with "
                "W2-s prefill globals yet"
            )
        self.outputs, seed_k = seeds.shape
        self.k, self.device = codec.in_features(seed_k), seeds.device
        # Bolt Shared decode (modelopt_prq_bolt): Shared Up runs repacked seeds.
        self.shared_decode_geometry = shared_decode
        repack = shared_decode and (self.k, self.outputs) == (4096, 5376)
        options = {"prq2_shared_up_seed_repack": True} if repack else {}
        self.packed = api.pack_weight(
            _aligned_contiguous(seeds),
            _aligned_contiguous(scales),
            recipe=codec.dense_recipe,
            **options,
            **({} if codebook is None else {"p1_codebook": codebook}),
            **(
                {}
                if prefill_global is None
                else {"global_scale": prefill_global.to(seeds.device)}
            ),
            **(
                {}
                if weight_scale_2 is None
                else {"weight_scale_2": weight_scale_2.to(seeds.device)}
            ),
        )
        scale_kind = (
            "w2s"
            if prefill_global is not None
            else "none"
            if weight_scale_2 is None
            else "multiplier"
        )
        self.activation_scale = (
            torch.ones(1, dtype=torch.float32, device=self.device)
            if input_scale is None
            else (1.0 / input_scale.to(self.device, torch.float32)).reshape(1)
        )

        def plan(mode, tokens, exact_m):
            return api.plan_regimes(
                api.BlockscaledQuery(
                    recipe=self.packed.codec,
                    num_tokens=tokens,
                    in_features=self.k,
                    padded_in_features=self.k,
                    out_features=self.packed.out_features,
                    activation_mode="quantized" if mode == "a4" else "a16",
                    activation_scale_available=mode == "a4",
                    global_scale_kind=scale_kind,
                    output_mode="provided",
                    workspace_form="provided",
                    **options,
                ),
                exact_m=exact_m,
            )

        self.graph_sizes = frozenset(graph_sizes)
        self.warmed: set[int] = set()
        self.decode_capacity = decode_capacity
        self.decode_query = decode_query
        exact = {m for m in self.graph_sizes if m <= decode_capacity} | {1}
        self.plans = {
            True: plan("a16", decode_capacity + 1, tuple(sorted(exact))),
            # A4 capacity plan (A16 for Mamba Z); optional shared capture needs
            # real eager warm proof.
            False: plan("a16" if prefill_a16 else "a4", capacity, ()),
        }
        self.prefill_a16 = prefill_a16
        self._mamba_z_plans = {}
        self.capacity = capacity
        self.shared_prefill_capture = shared_prefill_capture
        if shared_prefill_capture and not (
            (
                self.packed.codec in ("prq3_g16", "prq3")
                and (self.k, self.outputs) in ((4096, 5376), (5376, 4096))
            )
            or (
                self.packed.codec == "prq2_g16"
                and (self.k, self.outputs) in ((5376, 4096), (4096, 5376))
            )
        ):
            raise ValueError(
                "shared prefill capture requires supported PRQ2 or PRQ3 geometry"
            )
        self._prefill_capture_warmed: dict[int | tuple[int, str], tuple] = {}
        self.prefill_sf_streams: dict[tuple, tuple] = {}
        self.ordinary_short_a16_shared = False
        self.ordinary_short_a16_plan = None
        self.ordinary_short_a16_workspace = None
        self.ordinary_short_a16_bytes = 0
        # Calibrated shared ReLU2 Down (K5376, N4096): pure-prefill
        # 1K/8K rows may take the raw Up output (B12X `_input_transform`).
        self.prefill_relu2 = prefill_relu2
        if prefill_relu2 and (
            not (
                (self.packed.codec == "prq2_g16" and prefill_global is not None)
                or (
                    self.packed.codec in ("prq3", "prq3_g16")
                    and prefill_global is None
                    and weight_scale_2 is not None
                )
            )
            or input_scale is None
            or (self.k, self.outputs) != (5376, 4096)
        ):
            raise ValueError(
                "the ReLU2 input transform requires a calibrated PRQ2/G16 or PRQ3 "
                "K5376/N4096 Down"
            )
        # (rows, transform) -> B12X plan whose activation quantizer applies
        # ReLU2 (then BF16 rounding) to the raw Up output.
        self.prefill_relu2_roles: dict[tuple, Any] = {}
        dev_ctx = (
            torch.accelerator.device_index(self.device.index)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with dev_ctx:
            self.workspace_bytes = {
                decode: max(
                    api.workspace_size(c)
                    for c in (getattr(p, "variants", None) or {0: p}).values()
                )
                for decode, p in self.plans.items()
            }

    def prepare_mamba_z_decode_plans(self) -> None:
        query = self.plans[True].variants[self.decode_capacity + 1].query
        # Measured windows for the 48-SM split-z projection. Bounded plans
        # share compiled code across widths, including uncaptured eager rows.
        for tile_m, windows in ((32, ((49, 64), (81, 96))), (64, ((97, 128),))):
            if self.decode_capacity < windows[0][0]:
                continue
            capacity = min(self.decode_capacity, windows[-1][1])
            tactic = self.api.BlockscaledConfig(
                mode="a16", tile_m=tile_m, tile_n=128, tile_k=128, split_k=1
            )
            bounded = replace(query, num_tokens=capacity)
            plan = self.api.plan(bounded, override=tactic)
            self.workspace_bytes[True] = max(
                self.workspace_bytes[True], self.api.workspace_size(plan)
            )
            for first, last in windows:
                for rows in range(first, min(last, capacity) + 1):
                    self._mamba_z_plans[rows] = plan

    @staticmethod
    def _prefill_tensor_signature(tensor, *, scratch=False):
        if tensor is None:
            return None
        return (
            id(tensor),
            tensor.data_ptr(),
            tensor.untyped_storage().data_ptr(),
            tensor.untyped_storage().nbytes(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
            None if scratch or torch.is_inference(tensor) else tensor._version,
        )

    def _prefill_capture_state(self, plan=None):
        if plan is None:
            plan = self.plans[False]
        children = tuple((getattr(plan, "variants", None) or {}).values())
        owners = (plan, *children)
        linked_raw = (
            getattr(self.packed, "codec", None) in ("prq3", "prq3_g16")
            and plan is not self.plans[False]
        )
        if linked_raw:
            raw = self.plans[False]
            owners += (raw, *tuple((getattr(raw, "variants", None) or {}).values()))
        programs = []
        for child in owners:
            prepared = child.prepared
            if prepared is None or prepared.closed or not prepared.programs:
                raise RuntimeError(
                    "shared A4 capture requires live eagerly run programs"
                )
            programs.append(
                (
                    id(child),
                    child.handle,
                    id(prepared),
                    tuple(sorted(map(str, prepared.programs))),
                )
            )
        if linked_raw:
            from flashinfer.experimental.bolt._lib.compile_plan import (
                _RESIDENT_PROGRAMS,
                program_keys,
            )
            from flashinfer.experimental.bolt.preparation.types import Plan

            for child in children:
                state = child.prepared.state
                raw_state = raw.prepared.state.resolve_rows(child.query.num_tokens)
                raw_children = tuple((getattr(raw, "variants", None) or {}).values())
                matches = [
                    leaf
                    for leaf in raw_children
                    if isinstance(leaf, Plan)
                    and leaf.prepared is not None
                    and leaf.prepared.state is raw_state
                    and leaf.query == raw_state.query
                ]
                if len(matches) != 1 or child.query != state.query:
                    raise RuntimeError(
                        "shared PRQ3 capture requires an exact live raw leaf"
                    )
                for name, launcher in state.programs.items():
                    keys = set(program_keys(launcher))
                    if name == "quantize" or not keys:
                        continue
                    baseline = raw_state.programs.get(name)
                    baseline_keys = (
                        set(program_keys(baseline)) if baseline is not None else set()
                    )
                    borrowed = launcher is baseline and keys == baseline_keys
                    # A raw Atom24 baseline wraps the exact ordinary cached
                    # launcher that a transformed role reuses; the live raw
                    # plan owns it.
                    wrapped = getattr(baseline, "__b12x_dependencies__", ())
                    borrowed = borrowed or (
                        any(launcher is item for item in wrapped)
                        and keys <= baseline_keys
                        and keys <= set(raw.prepared.programs)
                    )
                    owned = keys <= set(child.prepared.programs)
                    if not (borrowed or owned):
                        raise RuntimeError(
                            "shared PRQ3 launcher has no live raw or selected owner"
                        )
                # A borrowed launcher is strongly held by both exact live SDK
                # states. Cache-hit registrations can omit its already-loaded
                # key; resident identity is checked below, never inferred from
                # that incomplete registration set alone.
            # Registrations can be incremental on cache hits. Keep exact live
            # scalar execution states/launchers and resident modules, as well
            # as the raw baseline session that owns a borrowed shared GEMM.
            for owner in owners:
                if not isinstance(owner, Plan):
                    continue
                state = owner.prepared.state
                launchers = tuple(
                    (name, id(value), tuple(sorted(map(str, program_keys(value)))))
                    for name, value in sorted(state.programs.items())
                    if program_keys(value)
                )
                keys = set(program_keys(state.programs))
                if not keys or any(
                    key not in _RESIDENT_PROGRAMS
                    or key not in program_keys(_RESIDENT_PROGRAMS[key])
                    for key in keys
                ):
                    raise RuntimeError(
                        "shared PRQ3 capture requires resident live launchers"
                    )
                programs.append(
                    (
                        "execution_state",
                        id(owner),
                        id(state),
                        launchers,
                        tuple(
                            sorted(
                                (str(key), id(_RESIDENT_PROGRAMS[key])) for key in keys
                            )
                        ),
                    )
                )
        tensors = (
            self.packed.values,
            self.packed.metadata,
            self.packed.weight_scale_2,
            self.packed.w2s_alpha,
            self.activation_scale,
        )
        return (
            self.workspace_bytes[False],
            tuple(programs),
            tuple(self._prefill_tensor_signature(t) for t in tensors),
        )

    def _raw_prefill_selected(self, rows):
        return (
            self.shared_prefill_capture
            and type(rows) is int
            and 0 < rows <= min(self.capacity, 8192)
            and pure_prefill_proven(rows)
            and self._relu2_stream_ok()
        )

    def _prefill_capture_selected(self, rows):
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        # A splitting op can run A4 outside PIECEWISE capture. Capturing
        # this op itself is still limited to ordinary whole-layer graphs.
        return (
            self._raw_prefill_selected(rows)
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        )

    def _prefill_capture_key(self, rows, transform):
        if transform is not None:
            return (rows, transform) if rows in (1024, 2048, 4096, 8192) else None
        if rows in (1024, 2048, 4096, 8192):
            return rows
        if not self._prefill_capture_selected(rows):
            return None
        return self._identity_capacity_key(rows)

    def _identity_capacity_key(self, rows):
        prepared = self.plans[False].prepared
        if prepared is None or prepared.closed:
            return None
        regime = prepared.state
        state = regime.resolve_rows(rows)
        query = state.query
        if (
            state is not regime.capacity
            or state.input_transform != "identity"
            or query.activation_mode != "quantized"
            or query.expected_m is not None
            or query.output_mode != "provided"
            or query.workspace_form != "provided"
        ):
            return None
        return (query.num_tokens, "identity_capacity")

    def _remember_prefill_capture(
        self, rows, workspace, *, transform=None, startup=False
    ):
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if not self.shared_prefill_capture:
            return
        key = self._prefill_capture_key(rows, transform)
        keys = set() if key is None else {key}
        if startup:
            if transform is not None or rows != min(self.capacity, 8192):
                raise RuntimeError("shared A4 startup requires its raw capacity primer")
            key = self._identity_capacity_key(rows)
            if key is None:
                raise RuntimeError(
                    "shared A4 startup requires a live identity capacity"
                )
            keys.add(key)
        if not keys or workspace is None or not is_workspace_manager_initialized():
            return
        manager = current_workspace_manager()
        slot = manager._get_workspace_id()
        arena = manager._current_workspaces[slot]
        if arena is None or not manager.owns_current_storage((workspace,)):
            raise RuntimeError("actual shared A4 warm call did not use current scratch")
        # Weak refs do not retain an obsolete arena or a second weight bank
        # when model profiling grows/replaces the manager's current storage.
        plan = self.plans[False] if transform is None else self.prefill_relu2_roles[key]
        witness = (
            weakref.ref(manager),
            slot,
            weakref.ref(arena),
            self._prefill_tensor_signature(arena, scratch=True),
            weakref.ref(self.packed),
            weakref.ref(self.activation_scale),
            weakref.ref(plan),
            self._prefill_capture_state(plan),
        )
        for key in keys:
            self._prefill_capture_warmed[key] = witness

    def _prefill_capture_workspace(self, rows, *, transform=None):
        key = self._prefill_capture_key(rows, transform)
        if key is None:
            raise RuntimeError(
                "shared A4 capture requires an admitted prepared row owner"
            )
        if (
            transform is None
            and type(key) is int
            and key not in self._prefill_capture_warmed
            and self._prefill_capture_selected(rows)
        ):
            key = self._identity_capacity_key(rows) or key
        plan = self.plans[False] if transform is None else self.prefill_relu2_roles[key]
        return self._workspace_from_capture_proof(key, plan)

    def _workspace_from_capture_proof(self, key, plan):
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        proof = self._prefill_capture_warmed.get(key)
        if proof is None or not is_workspace_manager_initialized():
            raise RuntimeError("shared A4 capture requires a real eager API call")
        manager = current_workspace_manager()
        slot = manager._get_workspace_id()
        arena = manager._current_workspaces[slot]
        if (
            proof[0]() is not manager
            or proof[1] != slot
            or arena is None
            or proof[2]() is not arena
            or proof[3] != self._prefill_tensor_signature(arena, scratch=True)
            or proof[4]() is not self.packed
            or proof[5]() is not self.activation_scale
            or proof[6]() is not plan
            or proof[7] != self._prefill_capture_state(plan)
        ):
            raise RuntimeError("shared A4 capture found stale owner/programs/scratch")
        # Same manager, slot, allocation, capacity and exact byte request as
        # the successful warm call: this cannot grow. Keep normal manager
        # retained-tail invalidation and view creation rather than bypass it.
        workspace = _workspace_views(
            (((self.workspace_bytes[False],), torch.uint8),),
            self.device,
        )[0]
        if not manager.owns_current_storage((workspace,)):
            raise RuntimeError("shared A4 capture scratch changed")
        return workspace

    def _run(
        self,
        x: torch.Tensor,
        bias,
        decode: bool,
        out=None,
        *,
        _capture_workspace=None,
        _startup_identity=False,
    ) -> torch.Tensor:
        if out is None:
            out = x.new_empty((x.shape[0], self.outputs))
        options: dict[str, Any] = {}
        if self.workspace_bytes[decode]:
            options["workspace"] = (
                _capture_workspace
                if _capture_workspace is not None
                else _workspace_views(
                    (((self.workspace_bytes[decode],), torch.uint8),),
                    self.device,
                )[0]
            )
        if not decode and not self.prefill_a16:
            options["activation_global_scale"] = self.activation_scale
        if (
            self.prefill_a16
            and not getattr(self, "draft", False)
            and _trace_dispatch(x.shape[0])
        ):
            variants = self.plans[decode].variants
            plan = variants.get(x.shape[0], variants[max(variants)])
            logger.info_once(
                "Bolt dispatch Z rows=%d capture=%s decode=%s mode=%s codec=%s",
                x.shape[0],
                torch.cuda.is_current_stream_capturing(),
                decode,
                plan.query.activation_mode,
                self.packed.codec,
            )
        plan = self.plans[decode]
        if decode and self._mamba_z_plans:
            plan = self._mamba_z_plans.get(x.shape[0], plan)
        result = self.api.mm(x, self.packed, out, plan=plan, bias=bias, **options)
        if (
            self.shared_prefill_capture
            and not decode
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._remember_prefill_capture(
                x.shape[0], options.get("workspace"), startup=_startup_identity
            )
        return result

    def warm_ordinary_short_a16(self):
        if not self.ordinary_short_a16_shared or not self._relu2_stream_ok():
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Short Shared A16 must be prepared before graph capture")
        plan = self.ordinary_short_a16_plan
        rows = _PREPARED_SHORT_A16_ROWS
        if plan is None:
            variants = self.plans[True].variants
            query = variants[max(variants)].query
            if query.activation_mode != "a16" or query.expected_m is not None:
                raise RuntimeError(
                    "Short Shared A16 requires the loaded capacity recipe"
                )
            with torch.accelerator.device_index(self.device.index):
                plan = self.api.plan_regimes(replace(query, num_tokens=rows))
                self.ordinary_short_a16_bytes = self.api.workspace_size(plan)
            self.ordinary_short_a16_plan = plan
        if self.ordinary_short_a16_bytes:
            self.ordinary_short_a16_workspace = _workspace_views(
                (((self.ordinary_short_a16_bytes,), torch.uint8),),
                self.device,
            )[0]
        source = torch.zeros((rows, self.k), dtype=torch.bfloat16, device=self.device)
        self._run_ordinary_short_a16(
            source, None, source.new_empty((rows, self.outputs))
        )

    def _run_ordinary_short_a16(self, source, bias, target):
        plan = self.ordinary_short_a16_plan
        if plan is None:
            raise RuntimeError("Short Shared A16 requires a warmed capacity owner")
        self.validate_ordinary_short_a16()
        workspace = self.ordinary_short_a16_workspace
        if self.ordinary_short_a16_bytes:
            workspace = _workspace_views(
                (((self.ordinary_short_a16_bytes,), torch.uint8),),
                self.device,
            )[0]
        return self.api.mm(
            source,
            self.packed,
            target,
            plan=plan,
            bias=bias,
            workspace=workspace,
            required_mode="a16",
        )

    def validate_ordinary_short_a16(self):
        if not self.ordinary_short_a16_shared or not self._relu2_stream_ok():
            return
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if self.ordinary_short_a16_plan is None:
            raise RuntimeError("Short Shared A16 capacity was not prepared")
        if self.ordinary_short_a16_bytes and is_workspace_manager_initialized():
            workspace = self.ordinary_short_a16_workspace
            if (
                workspace is None
                or not current_workspace_manager().owns_current_storage((workspace,))
            ):
                raise RuntimeError("Short Shared A16 found stale workspace")

    def warm_identity_prefill(self):
        if not self.shared_prefill_capture or not self._relu2_stream_ok():
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("shared A4 startup requires an eager stream")
        rows = min(self.capacity, 8192)
        source = torch.zeros((rows, self.k), dtype=torch.bfloat16, device=self.device)
        self._run(source, None, False, _startup_identity=True)

    def validate_identity_prefill(self):
        if not self.shared_prefill_capture or not self._relu2_stream_ok():
            return
        key = self._identity_capacity_key(min(self.capacity, 8192))
        self._workspace_from_capture_proof(key, self.plans[False])

    def _relu2_stream_ok(self) -> bool:
        """Whether the current stream is an ordinary 48-SM GB10 stream."""
        from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
            prefill_device_resource,
        )

        stream = torch.cuda.current_stream(self.device)
        scope = (stream.device, int(stream.cuda_stream))
        proof = self.prefill_sf_streams.get(scope)
        if proof is None:
            proof = (stream, prefill_device_resource(self.device))
            self.prefill_sf_streams[scope] = proof
        return proof[1] == (48, 48, 0)

    def select_relu2_role(self, rows: int, transform: str) -> str | None:
        """`transform` if the ReLU2 Down role serves these rows on this stream
        (pure-prefill steps only, see select_relu2_input_transform)."""
        if not self._relu2_stream_ok():
            return None
        key = (rows, transform)
        if key not in self.prefill_relu2_roles:
            if self.packed.codec in ("prq3", "prq3_g16") and (
                torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError("PRQ3 ReLU2 capture requires an eager role")
            variants = getattr(self.plans[False], "variants", None) or {
                self.capacity: self.plans[False]
            }
            capacity = max(variants)
            if rows > capacity:
                return None
            plan = self.api.plan_regimes(
                replace(variants[capacity].query, num_tokens=rows),
                _input_transform=transform,
            )
            # Metadata only: api.workspace_size would prepare the plan.
            needed = 0
            with torch.accelerator.device_index(self.device.index):
                for child in plan.variants.values():
                    scratch = child.memory_requirements().scratch
                    if len(scratch) > 1:
                        raise ValueError(
                            "the ReLU2 role requires one ordinary dense scratch buffer"
                        )
                    needed = max(needed, scratch[0].nbytes if scratch else 0)
            if needed > self.workspace_bytes[False]:
                raise ValueError("the ReLU2 role exceeds the raw A4 workspace")
            self.prefill_relu2_roles[key] = plan
            logger.info_once(
                "PRQ dense calibrated ReLU2 Down prefill role (%s) for %d rows",
                transform,
                rows,
            )
        return transform

    def call_with_input_transform(self, x, transform: str) -> torch.Tensor:
        """Down of the raw Up output `x` with a role that select_relu2_role
        returned for these rows."""
        rows = x.numel() // self.k
        plan = self.prefill_relu2_roles[(rows, transform)]
        p3 = self.packed.codec in ("prq3", "prq3_g16")
        capturing = p3 and torch.cuda.is_current_stream_capturing()
        workspace = None
        if capturing:
            if not self._prefill_capture_selected(rows):
                raise RuntimeError("PRQ3 ReLU2 capture requires proven shared prefill")
            workspace = self._prefill_capture_workspace(rows, transform=transform)
        out = None
        if p3:
            from vllm.model_executor.layers.quantization.utils import prq_caller_outputs

            out = prq_caller_outputs.shared_output(self.packed, x)
        if out is None:
            out = x.new_empty((*x.shape[:-1], self.outputs))
        if workspace is None:
            workspace = _workspace_views(
                (((self.workspace_bytes[False],), torch.uint8),), self.device
            )[0]
        result = self.api.mm(
            x,
            self.packed,
            out,
            plan=plan,
            activation_global_scale=self.activation_scale,
            workspace=workspace,
        )
        if p3 and self.shared_prefill_capture and not capturing:
            self._remember_prefill_capture(rows, workspace, transform=transform)
        return result

    def _decode(self, rows: int) -> int:
        return _decode_rows(rows, self.decode_query, self.single_request)

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        warmup: bool = False,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.k:
            raise ValueError("PRQ dense execution requires BF16 [..., K] input")
        rows = x.numel() // self.k
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        if (
            not warmup
            and self.ordinary_short_a16_shared
            and rows <= _PREPARED_SHORT_A16_ROWS
            and ordinary_moe_short_a16(rows)
            and self._relu2_stream_ok()
        ):
            if out is None:
                out = x.new_empty((*x.shape[:-1], self.outputs))
            source = _aligned_contiguous(x.reshape(-1, self.k))
            target = out.view(rows, self.outputs)
            if rows in self.graph_sizes and rows in self.warmed:
                self._run(source, bias, True, target)
            else:
                self._run_ordinary_short_a16(source, bias, target)
            return out
        raw_prefill = not warmup and self._raw_prefill_selected(rows)
        prefill_capture = (
            capturing and raw_prefill and self._prefill_capture_selected(rows)
        )
        capture_workspace = None
        if prefill_capture:
            # Reject cold/stale calls before allocating output or invoking mm.
            capture_workspace = self._prefill_capture_workspace(rows)
        shape = (*x.shape[:-1], self.outputs)
        if out is None:
            out = x.new_empty(shape)
        if not rows:
            return out
        decode = rows if warmup else (0 if raw_prefill else self._decode(rows))
        if capturing:
            from vllm.forward_context import is_forward_context_available

            if is_forward_context_available() and not prefill_capture:
                if raw_prefill:
                    # The ordinary owner is eligible, but this op is still
                    # expected to be split out of any true PIECEWISE capture.
                    _check_capture(rows, self.graph_sizes, self.warmed)
                if decode != rows:
                    raise RuntimeError(
                        "PRQ CUDA graph capture requires decode (A16) rows"
                    )
                _check_capture(rows, self.graph_sizes, self.warmed)
        elif decode == rows and rows <= max(self.graph_sizes, default=0):
            self.warmed.add(rows)
        source = _aligned_contiguous(x.reshape(-1, self.k))
        target = out.view(rows, self.outputs)
        is_decode = decode == rows
        limit = self.decode_capacity if is_decode else self.capacity
        for piece in _pieces(0, rows, limit):
            rows_in = source if piece == slice(0, rows) else source[piece]
            self._run(
                _aligned_contiguous(rows_in),
                bias,
                is_decode,
                target[piece],
                _capture_workspace=capture_workspace,
            )
        return out


class _PrqNoReload(torch.nn.Module, WeightReloadValidator):
    """Child module so `reload_weights` rejects PRQ before mutating any layer."""

    def validate_weight_reload(self) -> None:
        raise RuntimeError("Weight reloading is not supported for PRQ layers")


@register_weight_loader_v2_supported_method
class ModelOptPrqLinearMethod(LinearMethodBase):
    """Load PRQ seeds and scales and run the prepared B12X dense API."""

    shared_experts_on_main_stream = True

    def moe_forward_entry(self, has_shared_experts: bool):
        """For a PRQ shared-expert linear inside a non-PRQ MoE layer: the MoE
        layer runs through the PRQ splitting op (see MoERunner)."""
        return prq_moe_forward_entry(has_shared_experts)

    def __init__(self, recipe: PrqRecipe, prefix: str):
        self.prefill_a16 = prefix.endswith(".mixer.z_proj")
        self.recipe = recipe
        self.codec, self.group_size = recipe.codec, recipe.group_size
        self.prefix = prefix
        api = get_b12x_blockscaled()
        if api is None or not api.is_supported():
            raise ValueError("PRQ dense weights require B12X on SM12x")
        _require_prq_b12x(self.codec)
        if self.group_size not in self.codec.dense_group_sizes:
            raise ValueError(
                f"{self.codec.quant_algo} dense weights require group_size in "
                f"{self.codec.dense_group_sizes}: {prefix}"
            )

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        n, k = sum(output_partition_sizes), input_size_per_partition
        group = self.group_size
        if params_dtype != torch.bfloat16 or k % 64 or n % 8:
            raise ValueError(
                f"PRQ dense weights require BF16, K divisible by 64 and N by 8: "
                f"{self.prefix} has K{k} N{n}"
            )
        if k % group or input_size % group:
            raise ValueError(
                f"PRQ {self.prefix}: padded rows (K {k} not a multiple of group_size "
                f"{group}) are not supported yet "
                "(needs FlashInfer pack_weight(in_features=...) logical-K support)"
            )
        weight_loader = extra_weight_attrs["weight_loader"]
        for name, shape, dtype, width in (
            (
                "weight",
                (n, self.codec.seed_bytes(k)),
                torch.uint8,
                self.codec.seed_bytes(input_size),
            ),
            ("weight_scale", (n, k // group), torch.float8_e4m3fn, input_size // group),
        ):
            layer.register_parameter(
                name,
                ModelWeightParameter(
                    data=torch.empty(shape, dtype=dtype),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=self._checked_loader(weight_loader, dtype, width),
                ),
            )
        shards = tuple(getattr(layer, "shard_ids", (None,)))
        for name in _OPTIONAL_SCALARS:
            _register_scalar_buffer(layer, name, (), _copy_dense_scalar, shards)
        layer.weight_scale_2.prq_layer = self.prefix
        config = get_current_vllm_config()
        _check_parallel(config)
        self.graph_sizes = _graph_sizes(config)
        self.decode_capacity = max(
            _decode_capacity(config), max(self.graph_sizes, default=0)
        )
        self.decode_query = _decode_query(config)
        # prq_linear_out finds the layer through the forward context, or without
        # one (a compiled multimodal encoder) by its prefix in this process.
        forward_context = config.compilation_config.static_forward_context
        if forward_context.get(self.prefix, layer) is not layer:
            raise ValueError(
                f"Duplicate layer name in the forward context: {self.prefix}"
            )
        forward_context[self.prefix] = layer
        _register_linear_layer(self.prefix, layer)
        layer._prq_no_reload = _PrqNoReload()

    def _checked_loader(self, weight_loader, dtype: torch.dtype, width: int):
        """Check checkpoint dtype and full input width before TP sharding."""

        def load(param, loaded_weight: torch.Tensor, *args, **kwargs):
            if loaded_weight.dtype != dtype or (
                loaded_weight.dim() != 2 or loaded_weight.shape[1] != width
            ):
                raise ValueError(
                    f"invalid PRQ tensor for {self.prefix}: expected {dtype} "
                    f"[N, {width}], got {loaded_weight.dtype}"
                    f"{tuple(loaded_weight.shape)}"
                )
            return weight_loader(param, loaded_weight, *args, **kwargs)

        return load

    def process_weights_after_loading(self, layer):
        if getattr(self, "runtime", None) is not None:
            raise RuntimeError("Weight reloading is not supported for PRQ layers")
        padding = getattr(layer, "padding_size", 0)
        if padding:
            # A padded merged layer's loader zeroes extra rows in `weight` only.
            layer.weight_scale.data[-padding:].view(torch.uint8).zero_()
        config = get_current_vllm_config()
        capacity = _token_capacity(config, self.graph_sizes)
        prefill_global = _load_scalar(
            layer.prefill_global, f"{self.prefix}.prefill_global"
        )
        input_scale = _load_scalar(
            layer.input_scale, f"{self.prefix}.input_scale", kind="input_scale"
        )
        weight_scale_2 = _load_scalar(
            layer.weight_scale_2,
            f"{self.prefix}.weight_scale_2",
            kind="weight_scale_2",
        )
        relu2_prefill = getattr(layer, "_prq_relu2_down_prefill", False) is True
        # The default: other formats and backends keep the activation.
        relu2_prefill = (
            relu2_prefill
            and (
                (
                    self.codec == PRQ2
                    and self.group_size == 16
                    and prefill_global is not None
                )
                or (
                    self.codec == PRQ3
                    and self.group_size in (16, 128)
                    and self.prefix.endswith(".shared_experts.down_proj")
                    and prefill_global is None
                    and weight_scale_2 is not None
                    and getattr(
                        getattr(get_b12x_blockscaled(), "plan_regimes", None),
                        "_prq3_s2_relu2_bf16_v1",
                        False,
                    )
                    is True
                )
            )
            and tuple(layer.weight.shape) == (4096, self.codec.seed_bytes(5376))
            and input_scale is not None
            and getattr(layer, "tp_size", 1) == 1
            and getattr(layer, "bias", None) is None
            and _supports_relu2_input_transform()
        )
        self.runtime = PrqLinearRuntime(
            layer.weight.data,
            layer.weight_scale.data,
            codec=self.codec,
            capacity=capacity,
            graph_sizes=self.graph_sizes,
            decode_capacity=self.decode_capacity,
            decode_query=self.decode_query,
            codebook=self.recipe.codebook,
            prefill_a16=self.prefill_a16,
            prefill_global=prefill_global,
            input_scale=input_scale,
            weight_scale_2=weight_scale_2,
            shared_decode=bolt.shared_decode_qualified(self, layer),
            prefill_relu2=relu2_prefill,
            shared_prefill_capture=(
                os.environ.get("BOLT_PRQ_SHARED_PREFILL_CAPTURE") == "1"
                and ".shared_experts." in self.prefix
                and (
                    (self.codec == PRQ3 and self.group_size in (16, 128))
                    or (
                        self.codec == PRQ2
                        and self.group_size == 16
                        and self.prefix.endswith(".shared_experts.down_proj")
                        and tuple(layer.weight.shape) == (4096, PRQ2.seed_bytes(5376))
                    )
                    or (
                        self.codec == PRQ2
                        and self.group_size == 16
                        and self.prefix.endswith(".shared_experts.up_proj")
                        and tuple(layer.weight.shape) == (5376, PRQ2.seed_bytes(4096))
                        and input_scale is not None
                        and weight_scale_2 is not None
                        and prefill_global is None
                    )
                )
                and getattr(layer, "tp_size", 1) == 1
                and getattr(layer, "bias", None) is None
            ),
        )
        if relu2_prefill:
            logger.info("PRQ calibrated ReLU2 Down prefill enabled for %s", self.prefix)
        del layer.prefill_global, layer.input_scale, layer.weight_scale_2
        self.runtime.draft = self.prefill_a16 and not self.prefix.endswith(
            ".mixer.z_proj"
        )
        self.runtime.single_request = config.scheduler_config.max_num_seqs == 1
        if (
            getattr(layer, "_gb10_mamba_z_decode", False)
            and self.runtime.packed.codec == "prq2_g16"
            and self.runtime.packed.weight_scale_2 is not None
        ):
            self.runtime.prepare_mamba_z_decode_plans()
        self.runtime.ordinary_short_a16_shared = (
            config.speculative_config is None
            and self.prefix.endswith(
                (".shared_experts.up_proj", ".shared_experts.down_proj")
            )
            and (self.runtime.k, self.runtime.outputs) in ((4096, 5376), (5376, 4096))
            and getattr(layer, "tp_size", None) == 1
            and getattr(layer, "bias", None) is None
        )
        # The packed weight owns the storage; drop the loader parameters.
        del layer.weight, layer.weight_scale
        layer.register_buffer("prq2_seed_pairs", self.runtime.packed.values)
        layer.register_buffer("prq2_weight_scales", self.runtime.packed.metadata)
        # A [0, K/2] view of the logical width; LoRA reads the layer device
        # from it.
        layer.register_buffer(
            "weight",
            torch.empty(
                (0, self.runtime.k // 2), dtype=torch.uint8, device=self.runtime.device
            ),
            persistent=False,
        )
        # Prepare every decode graph size before capture.
        for rows in sorted(self.graph_sizes):
            if rows > self.decode_capacity:
                continue
            self.runtime(
                torch.zeros(
                    rows,
                    self.runtime.k,
                    dtype=torch.bfloat16,
                    device=layer.prq2_seed_pairs.device,
                ),
                warmup=True,
            )
        if (
            self.runtime.shared_prefill_capture
            or self._has_shared_relu2_startup()
            or self.runtime.ordinary_short_a16_shared
        ):
            layer.b12x_warmup_provider = self

    def _has_shared_relu2_startup(self):
        return self.runtime.prefill_relu2 and self.runtime.packed.codec in (
            "prq3",
            "prq3_g16",
        )

    def bind_shared_relu2_activation(self, layer, act_fn):
        """Cold MLP binding; no plans, device queries or synthetic phase context."""
        self._shared_relu2_startup_binding = (weakref.ref(layer), weakref.ref(act_fn))

    def _bind_native_shared_up_packet(self, layer, up_proj):
        suffix = ".mixer.shared_experts.down_proj"
        if (
            not self.prefix.endswith(
                (
                    ".layers.21" + suffix,
                    ".layers.43" + suffix,
                    ".layers.65" + suffix,
                    ".layers.70" + suffix,
                )
            )
            or getattr(layer, "prefix", None) != self.prefix
            or getattr(up_proj, "prefix", None)
            != self.prefix.removesuffix("down_proj") + "up_proj"
            or self.codec != PRQ3
            or self.group_size != 128
            or getattr(layer, "tp_size", None) != 1
            or getattr(up_proj, "tp_size", None) != 1
            or getattr(layer, "bias", None) is not None
            or getattr(up_proj, "bias", None) is not None
            or get_current_vllm_config().parallel_config.use_ubatching
        ):
            return False
        from vllm.model_executor.kernels.linear.nvfp4.b12x import (
            B12xNvFp4W4A16LinearKernel,
        )
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptLinearMethod,
        )

        method = getattr(up_proj, "quant_method", None)
        if (
            type(method) is not ModelOptLinearMethod
            or type(method.kernel) is not B12xNvFp4W4A16LinearKernel
            or method._native_shared_relu2_kernel_hook("bind_calibrated_shared_packet")
            is None
        ):
            return False
        if self.prefix.endswith((".layers.43" + suffix, ".layers.65" + suffix)):
            self._native_shared_up_packet_middles = ()
        self._native_shared_up_proj = weakref.ref(up_proj)
        return True

    _native_shared_up_packet_middles = (2048, 4096)

    def _warm_native_shared_up_packet(self, rows, transform, *, refresh):
        bridge = getattr(self, "_native_shared_up_proj", None)
        up_proj = bridge() if bridge is not None else None
        down = self.runtime
        if (
            up_proj is None
            or rows not in (1024, *self._native_shared_up_packet_middles, 8192)
            or (
                rows != 8192
                and self.prefix.endswith(".layers.65.mixer.shared_experts.down_proj")
            )
            or transform != "relu2_cuda_then_bf16_v1"
            or getattr(up_proj, "b12x_native_shared_prefill_a4", False) is not True
            or not down.shared_prefill_capture
            or down.packed.codec != "prq3"
            or down.packed.prq_sf_domain != "raw_signed"
            or down.packed.w2s_alpha is not None
        ):
            return
        from flashinfer.experimental.bolt.gemm.blockscaled import _preparation
        from vllm.model_executor.kernels.linear.nvfp4 import b12x_prefill as native

        middle = rows in self._native_shared_up_packet_middles
        source = torch.zeros((rows, 4096), dtype=torch.bfloat16, device=down.device)
        api = get_b12x_blockscaled()
        owner = native.shared_prefill_owner(up_proj, source, api, warmup=True)
        if owner is None or owner.activation_scale is None:
            return
        plan = (
            down.plans[False] if middle else down.prefill_relu2_roles[(rows, transform)]
        )
        packets = getattr(self, "_native_shared_up_packets", None)
        if refresh:
            selected = None if packets is None else packets.get(rows)
            if selected is None:
                return
            _, old_up, old_plan, old_up_prepared, old_down_prepared, bank, active = (
                selected
            )
            if (
                old_up is not owner
                or old_plan is not plan
                or old_up_prepared is not owner.plan.prepared
                or old_down_prepared is not plan.prepared
                or bank is not down.packed
                or active is not down.activation_scale
            ):
                raise RuntimeError(
                    "native Shared Up packet startup changed its original owners"
                )
            self._native_shared_up_ready = True
            return
        factory = getattr(_preparation, "_prepare_native_up_shared_packet", None)
        if factory is None:
            return
        # Warm the actual ordinary Up so it owns the same resident A4 arena as
        # stock. The original Down already warmed before selecting this pair.
        owner.run(source, api)
        native_l70 = self.prefix.endswith(".layers.70.mixer.shared_experts.down_proj")
        l21_endpoint = self.prefix.endswith(".layers.21.mixer.shared_experts.down_proj")
        if rows == 1024 and (native_l70 or l21_endpoint):
            packet = factory(owner.plan, plan, rows, _packet_ab4=True)
        elif native_l70 and rows in (2048, 4096, 8192):
            packet = factory(owner.plan, plan, rows, _native_fp4_up_packet_n256=True)
        else:
            packet = factory(owner.plan, plan, rows)
        if packet is not None:
            if packets is None:
                packets = self._native_shared_up_packets = {}
            packets[rows] = (
                packet,
                owner,
                plan,
                owner.plan.prepared,
                plan.prepared,
                down.packed,
                down.activation_scale,
            )

    def _try_native_shared_up_packet(self, layer, up_proj, x, act_fn):
        from flashinfer.experimental.bolt._lib.compile_plan import (
            _RESIDENT_PROGRAMS,
            program_keys,
        )
        from vllm.model_executor.kernels.linear.nvfp4 import b12x_prefill as native
        from vllm.model_executor.layers.quantization.utils import prq_caller_outputs
        from vllm.v1.worker.workspace import is_workspace_manager_initialized

        rows = x.shape[0] if x.ndim == 2 else 0
        selected = self._native_shared_up_packets.get(rows)
        if selected is None:
            return None
        packet, up, down_plan, up_prepared, down_prepared, down_bank, down_ag = selected
        down = self.runtime
        transform = "relu2_cuda_then_bf16_v1"
        down_transform = (
            None if rows in self._native_shared_up_packet_middles else transform
        )
        current_plan = (
            down.plans[False]
            if down_transform is None
            else down.prefill_relu2_roles.get((rows, down_transform))
        )
        if (
            not getattr(self, "_native_shared_up_ready", False)
            or self._native_shared_up_proj() is not up_proj
            or getattr(layer, "_prq_relu2_down_prefill", False) is not True
            or getattr(up_proj, "bias", None) is not None
            or getattr(layer, "bias", None) is not None
            or getattr(up_proj, "b12x_native_shared_prefill_a4", False) is not True
            or x.shape != (rows, 4096)
            or x.dtype != torch.bfloat16
            or x.device != down.device
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or not is_workspace_manager_initialized()
            or not pure_prefill_proven(rows)
            or _on_shared_experts_stream()
            or not down._relu2_stream_ok()
            or self._shared_relu2_transform(act_fn) != transform
            or current_plan is not down_plan
            or down.packed is not down_bank
            or down.activation_scale is not down_ag
            or up.plan.prepared is not up_prepared
            or up_prepared.closed
            or down_plan.prepared is not down_prepared
            or down_prepared.closed
        ):
            return None
        # The same retained native owner, query and scalar serve all calls.
        owner = getattr(up_proj, "_b12x_shared_prefill_owners", {}).get(up.plan.query)
        if owner is not up:
            return None
        up.validate(
            up_proj.b12x_nvfp4_packed_weight,
            activation_scale=up_proj._b12x_shared_prefill_activation_scale,
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            (key,) = program_keys(packet.producer)
            if key not in _RESIDENT_PROGRAMS or not down._prefill_capture_selected(
                rows
            ):
                return None
        up_work = native._a4_arena(down.device, up.required)[
            : packet.up.required_workspace
        ]
        down_work = down._prefill_capture_workspace(rows, transform=down_transform)[
            : packet.down.required_workspace
        ]
        logical = x.new_empty((rows, 5376))
        out = prq_caller_outputs.shared_output(down_bank, logical)
        if out is None:
            out = x.new_empty((rows, 4096))
        up.captured = up.captured or capturing
        with up.session.capture() if capturing else nullcontext():
            return packet.run(
                x,
                up.weight,
                down_bank,
                up.activation_scale,
                down_ag,
                out,
                (up_work, down_work, logical),
            )

    def bind_calibrated_shared_packet(self, layer, up_proj):
        """Cold association of the two original Shared projections."""
        if self._bind_native_shared_up_packet(layer, up_proj):
            return
        up_method = getattr(up_proj, "quant_method", None)
        if (
            type(up_method) is not ModelOptPrqLinearMethod
            or self.codec != PRQ3
            or self.group_size not in (16, 128)
            or up_method.codec != PRQ3
            or up_method.group_size not in (16, 128)
            or not self.prefix.endswith(".shared_experts.down_proj")
            or not up_method.prefix.endswith(".shared_experts.up_proj")
            or getattr(layer, "tp_size", 1) != 1
            or getattr(up_proj, "tp_size", 1) != 1
            or getattr(layer, "bias", None) is not None
            or getattr(up_proj, "bias", None) is not None
        ):
            return
        if get_current_vllm_config().parallel_config.use_ubatching:
            return
        self._shared_packet_up_proj = weakref.ref(up_proj)

    def _prepare_calibrated_shared_up(self, rows_set, transform):
        from flashinfer.experimental.bolt.gemm.blockscaled import _preparation

        bind = getattr(self, "_shared_packet_up_proj", None)
        factory = getattr(_preparation, "_prepare_calibrated_shared_packet", None)
        if bind is None or factory is None or transform != "relu2_cuda_then_bf16_v1":
            return
        layer = bind()
        if (
            layer is None
            or type(getattr(layer, "quant_method", None)) is not ModelOptPrqLinearMethod
        ):
            return
        up = layer.quant_method.runtime
        down = self.runtime
        up_codec = "prq3_g16" if layer.quant_method.group_size == 16 else "prq3"
        down_codec = "prq3_g16" if self.group_size == 16 else "prq3"
        if (
            not up.shared_prefill_capture
            or not down.shared_prefill_capture
            or up.packed.codec != up_codec
            or down.packed.codec != down_codec
            or (up.k, up.outputs, down.k, down.outputs) != (4096, 5376, 5376, 4096)
            or up.device != down.device
            or not up._relu2_stream_ok()
            or up.packed.w2s_alpha is not None
            or down.packed.w2s_alpha is not None
        ):
            return
        up_plan = up.plans[False]
        pairs = {}
        for rows in rows_set:
            if up_codec == "prq3_g16" and rows not in (1024, 2048, 4096, 8192):
                continue
            if rows > up.capacity:
                continue
            dummy = torch.zeros((rows, up.k), dtype=torch.bfloat16, device=up.device)
            up._run(dummy, None, False)
            down_plan = (
                down.plans[False]
                if rows in (2048, 4096)
                else down.prefill_relu2_roles[(rows, transform)]
            )
            pair = factory(up_plan, down_plan, rows)
            if pair is not None:
                pairs[rows] = (
                    pair,
                    up_plan,
                    down_plan,
                    up.packed,
                    down.packed,
                    up.activation_scale,
                    down.activation_scale,
                )
        self._calibrated_shared_live_donor = None
        bind_live = getattr(_preparation, "_bind_live_prq3_shared_packet", None)
        if (
            bind_live is not None
            and 2048 in pairs
            and up.capacity == down.capacity == 8192
        ):
            from vllm.v1.worker.workspace import (
                current_workspace_manager,
                is_workspace_manager_initialized,
            )

            pair = bind_live(pairs[2048][0], 8191)
            if pair is not None and is_workspace_manager_initialized():
                # The normal sizing pass may grow the borrowed arena. Its
                # finalizers reprove all owners on the final locked identity.
                current_workspace_manager().get_simultaneous(*pair.workspace_specs)
                self._calibrated_shared_live_donor = (bind_live, pairs[2048])
        self._calibrated_shared_packets = pairs

    def try_apply_calibrated_shared_packet(self, layer, up_proj, x, act_fn):
        """Launch the resident pair, or keep the original Up and Down call."""
        if getattr(self, "_native_shared_up_packets", None):
            return self._try_native_shared_up_packet(layer, up_proj, x, act_fn)
        from flashinfer.experimental.bolt._lib.compile_plan import program_keys
        from vllm.model_executor.layers.quantization.utils import prq_caller_outputs
        from vllm.v1.worker.workspace import (
            _VIEW_ALIGNMENT,
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        prepared = getattr(self, "_calibrated_shared_packets", None)
        if (
            not prepared
            or not is_workspace_manager_initialized()
            or x.ndim != 2
            or x.shape[1] != 4096
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or getattr(layer, "_prq_relu2_down_prefill", False) is not True
            or self._shared_packet_up_proj() is not up_proj
            or type(getattr(up_proj, "quant_method", None))
            is not ModelOptPrqLinearMethod
            or getattr(up_proj, "bias", None) is not None
            or getattr(layer, "bias", None) is not None
        ):
            return None
        rows = x.shape[0]
        selected = prepared.get(rows)
        donor = self._calibrated_shared_live_donor if selected is None else None
        if selected is None and donor is None:
            return None
        up, down = up_proj.quant_method.runtime, self.runtime
        transform = "relu2_cuda_then_bf16_v1"
        if (
            x.device != up.device
            or not pure_prefill_proven(rows)
            or _on_shared_experts_stream()
            or not up._relu2_stream_ok()
            or not down._relu2_stream_ok()
            or self._shared_relu2_transform(act_fn) != transform
        ):
            return None
        if donor is not None:
            bind_live, (existing, *owners) = donor
            pair = bind_live(existing, rows)
            if pair is None:
                return None
            selected = (pair, *owners)
        pair, up_plan, down_plan, up_bank, down_bank, up_ag, down_ag = selected
        down_transform = None if pair.down.input_transform == "identity" else transform
        current_down = (
            down.plans[False]
            if down_transform is None
            else down.prefill_relu2_roles.get((rows, down_transform))
        )
        if (
            up.plans[False] is not up_plan
            or current_down is not down_plan
            or up.packed is not up_bank
            or down.packed is not down_bank
            or up.activation_scale is not up_ag
            or down.activation_scale is not down_ag
            or up_plan.prepared is None
            or down_plan.prepared is None
            or up_plan.prepared.state.resolve_rows(rows) is not pair.up
            or down_plan.prepared.state.resolve_rows(rows) is not pair.down
        ):
            return None
        manager = current_workspace_manager()
        slot = manager._get_workspace_id()
        arena = manager._current_workspaces[slot]
        specs = pair.workspace_specs
        required = sum(
            (
                (math.prod(shape) * dtype.itemsize + _VIEW_ALIGNMENT - 1)
                // _VIEW_ALIGNMENT
            )
            * _VIEW_ALIGNMENT
            for shape, dtype in specs
        )
        retained = manager._retained[slot]
        if (
            arena is None
            or arena.numel() < required
            or (retained is not None and required > retained[1])
        ):
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # The opaque PIECEWISE splitting op executes eagerly. Actual CUDA
            # capture still requires the ordinary NONE-mode prefill contract.
            if not up._prefill_capture_selected(
                rows
            ) or not down._prefill_capture_selected(rows):
                return None
            # Reuse the same warmed plan/arena/launcher checks as each ordinary projection.
            from flashinfer.experimental.bolt._lib.compile_plan import (
                _RESIDENT_PROGRAMS,
            )

            (key,) = program_keys(pair.producer)
            if key not in _RESIDENT_PROGRAMS:
                return None
            up._prefill_capture_workspace(rows)
            down._prefill_capture_workspace(rows, transform=down_transform)
        workspace = manager.get_simultaneous(*specs)
        if manager._current_workspaces[
            slot
        ] is not arena or not manager.owns_current_storage(tuple(workspace)):
            raise RuntimeError(
                "calibrated Shared packet workspace changed during selection"
            )
        out = prq_caller_outputs.shared_output(down_bank, workspace[2])
        if out is not None and rows == 4096 and pair.up.query.recipe == "prq3_g16":
            # The outer caller scope uses the Routed input. Validate the
            # actual Shared source, arena and original banks after binding.
            reads = (
                x,
                *workspace,
                up_bank.values,
                up_bank.metadata,
                up_bank.weight_scale_2,
                down_bank.values,
                down_bank.metadata,
                down_bank.weight_scale_2,
                up_ag,
                down_ag,
            )
            if any(prq_caller_outputs._overlap(out, value) for value in reads):
                out = None
        if out is None:
            out = x.new_empty((rows, 4096))
        result = pair.run(x, up_bank, down_bank, up_ag, down_ag, out, workspace)
        if not capturing:
            up._remember_prefill_capture(rows, workspace[0])
            down._remember_prefill_capture(rows, workspace[1], transform=down_transform)
        return result

    def _shared_relu2_transform(self, act_fn):
        """Validate the actual bound activation identically for startup and serving."""
        selected = getattr(self, "_relu2_activation", None)
        if selected is None:
            import inspect

            from vllm.model_executor.layers.activation import ReLUSquaredActivation

            if type(act_fn) is not ReLUSquaredActivation:
                return None
            current = act_fn._forward_method
            target = current
            while hasattr(target, "_torchdynamo_orig_callable"):
                target = target._torchdynamo_orig_callable
            target = inspect.unwrap(target)
            target = getattr(target, "__func__", target)
            if target is ReLUSquaredActivation.forward_cuda:
                transform = "relu2_cuda_then_bf16_v1"
            elif target is ReLUSquaredActivation.forward_native:
                transform = "relu2_native_then_bf16_v1"
            else:
                return None
            selected = (act_fn, current, transform)
            self._relu2_activation = selected
        elif act_fn is not selected[0] or act_fn._forward_method is not selected[1]:
            raise ValueError("the selected ReLU2 activation dispatch changed")
        return selected[2]

    def _warm_shared_relu2_startup(self, layer, *, refresh=False):
        runtime = self.runtime
        binding = getattr(self, "_shared_relu2_startup_binding", None)
        if (
            not runtime.prefill_relu2
            or runtime.packed.codec not in ("prq3", "prq3_g16")
            or (runtime.k, runtime.outputs) != (5376, 4096)
            or not self.prefix.endswith(".shared_experts.down_proj")
            or getattr(layer, "_prq_relu2_down_prefill", False) is not True
            or getattr(layer, "tp_size", 1) != 1
            or getattr(layer, "bias", None) is not None
            or binding is None
            or binding[0]() is not layer
        ):
            raise RuntimeError(
                "shared PRQ3 startup requires the actual admitted Down binding"
            )
        act_fn = binding[1]()
        if act_fn is None:
            raise RuntimeError("shared PRQ3 startup activation no longer exists")
        transform = self._shared_relu2_transform(act_fn)
        if transform is None:
            return
        if not runtime._relu2_stream_ok() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("shared PRQ3 startup requires an ordinary eager stream")
        widths = tuple(m for m in (1024, 8192) if m <= runtime.capacity)
        states = None
        if refresh:
            states = tuple(
                runtime._prefill_capture_state(
                    runtime.prefill_relu2_roles[(m, transform)]
                )
                for m in widths
            )
        for rows in widths:
            source = torch.zeros(
                (rows, runtime.k), dtype=torch.bfloat16, device=runtime.device
            )
            # warmup=True is decode-only; use the actual ordinary raw A4 Plan.
            runtime._run(source, None, False)
            selected = runtime.select_relu2_role(rows, transform)
            if selected != transform:
                raise RuntimeError("shared PRQ3 startup role was not admitted")
            runtime.call_with_input_transform(source, transform)
        middle_rows = ()
        packet_up = getattr(self, "_shared_packet_up_proj", None)
        packet_up_layer = packet_up() if packet_up is not None else None
        packet_up_method = getattr(packet_up_layer, "quant_method", None)
        if (
            transform == "relu2_cuda_then_bf16_v1"
            and runtime.packed.codec in ("prq3", "prq3_g16")
            and runtime.shared_prefill_capture
            and type(packet_up_method) is ModelOptPrqLinearMethod
        ):
            packet_up_runtime = packet_up_method.runtime
            if (
                (
                    packet_up_runtime.packed.codec == "prq3_g16"
                    or packet_up_runtime.packed.codec == runtime.packed.codec == "prq3"
                    or (
                        packet_up_runtime.packed.codec == "prq3"
                        and runtime.packed.codec == "prq3_g16"
                        and packet_up_runtime.capacity == 8192
                        and prefill_device_resource(packet_up_runtime.device)
                        == (48, 48, 0)
                    )
                )
                and packet_up_runtime.shared_prefill_capture
                and packet_up_runtime.device == runtime.device
                and packet_up_runtime.packed.w2s_alpha is None
                and runtime.packed.w2s_alpha is None
            ):
                capacity = min(runtime.capacity, packet_up_runtime.capacity)
                middle_rows = tuple(m for m in (2048, 4096) if m <= capacity)
                for rows in middle_rows:
                    source = torch.zeros(
                        (rows, runtime.k), dtype=torch.bfloat16, device=runtime.device
                    )
                    runtime._run(source, None, False)
                    if refresh:
                        source = torch.zeros(
                            (rows, packet_up_runtime.k),
                            dtype=torch.bfloat16,
                            device=runtime.device,
                        )
                        packet_up_runtime._run(source, None, False)
        if not refresh:
            self._prepare_calibrated_shared_up((*widths, *middle_rows), transform)
        if getattr(self, "_native_shared_up_proj", None) is not None:
            for rows in widths:
                self._warm_native_shared_up_packet(rows, transform, refresh=refresh)
            if (
                transform == "relu2_cuda_then_bf16_v1"
                and runtime.shared_prefill_capture
                and runtime.capacity == 8192
            ):
                for rows in self._native_shared_up_packet_middles:
                    source = torch.zeros(
                        (rows, runtime.k), dtype=torch.bfloat16, device=runtime.device
                    )
                    runtime._run(source, None, False)
                    self._warm_native_shared_up_packet(rows, transform, refresh=refresh)
        if refresh:
            after = tuple(
                runtime._prefill_capture_state(
                    runtime.prefill_relu2_roles[(m, transform)]
                )
                for m in widths
            )
            if states != after:
                raise RuntimeError("shared PRQ3 final warm changed owners or programs")
            if widths:
                from vllm.v1.worker.workspace import current_workspace_manager

                manager = current_workspace_manager()
                slot = manager._get_workspace_id()
                arena = manager._current_workspaces[slot]
                if arena is None:
                    raise RuntimeError("shared PRQ3 final warm has no current arena")
                self._shared_startup_proof = (
                    transform,
                    widths,
                    after,
                    weakref.ref(manager),
                    slot,
                    weakref.ref(arena),
                    runtime._prefill_tensor_signature(arena, scratch=True),
                )

    def _validate_shared_relu2_startup(self, layer):
        proof = getattr(self, "_shared_startup_proof", None)
        runtime = self.runtime
        binding = getattr(self, "_shared_relu2_startup_binding", None)
        if proof is None:
            if (
                runtime.capacity >= 1024
                and binding is not None
                and binding[1]() is not None
                and self._shared_relu2_transform(binding[1]()) is not None
            ):
                raise RuntimeError("shared PRQ3 startup final proof missing")
            return
        from vllm.v1.worker.workspace import current_workspace_manager

        binding = self._shared_relu2_startup_binding
        if binding[0]() is not layer or binding[1]() is None:
            raise RuntimeError("shared PRQ3 startup binding changed")
        if self._shared_relu2_transform(binding[1]()) != proof[0]:
            raise RuntimeError("shared PRQ3 startup activation changed")
        manager = current_workspace_manager()
        slot = manager._get_workspace_id()
        arena = manager._current_workspaces[slot]
        states = tuple(
            runtime._prefill_capture_state(runtime.prefill_relu2_roles[(m, proof[0])])
            for m in proof[1]
        )
        if (
            states != proof[2]
            or proof[3]() is not manager
            or slot != proof[4]
            or arena is None
            or proof[5]() is not arena
            or runtime._prefill_tensor_signature(arena, scratch=True) != proof[6]
        ):
            raise RuntimeError(
                "shared PRQ3 startup proof became stale after finalizers"
            )

    def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
        if output_dtype != torch.bfloat16:
            raise ValueError("shared PRQ startup requires BF16")
        transformed = self._has_shared_relu2_startup()

        def warm(*, refresh=False):
            self.runtime.warm_identity_prefill()
            self.runtime.warm_ordinary_short_a16()
            if transformed:
                self._warm_shared_relu2_startup(layer, refresh=refresh)

        def validate():
            self.runtime.validate_identity_prefill()
            self.runtime.validate_ordinary_short_a16()
            if transformed:
                self._validate_shared_relu2_startup(layer)

        return B12xWarmupUnit(
            name="PRQ shared",
            key=(type(self), id(self.runtime)),
            compile=warm,
            finalize=lambda: warm(refresh=True),
            validate=validate,
        )

    def select_relu2_input_transform(self, layer, x, act_fn) -> str | None:
        """The ReLU2 input transform for the raw Up output `x` of this Down,
        or None for the ordinary activation then Down."""
        runtime = self.runtime
        if not runtime.prefill_relu2 or torch.compiler.is_compiling():
            return None
        from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
            pure_prefill_proven,
        )

        rows = x.numel() // runtime.k
        if (
            rows not in (1024, 8192)
            or x.dtype != torch.bfloat16
            or x.device != runtime.device
            or x.shape[-1] != runtime.k
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or not pure_prefill_proven(rows)
        ):
            return None
        transform = self._shared_relu2_transform(act_fn)
        if transform is None:
            return None
        return runtime.select_relu2_role(rows, transform)

    def apply_with_input_transform(self, layer, x, *, input_transform):
        """Down of the raw Up output `x`, for a transform that
        select_relu2_input_transform returned for `x`."""
        return self.runtime.call_with_input_transform(x, input_transform)

    def apply(self, layer, x, bias=None):
        runtime = self.runtime
        if not torch.compiler.is_compiling():
            from vllm.model_executor.layers.quantization.utils import prq_caller_outputs

            out = prq_caller_outputs.shared_output(runtime.packed, x)
            return runtime(x, bias, out=out)
        # The runtime picks its plans per step; keep that out of the traced graph
        # (a splitting op). The output is allocated here, in traced code, so its
        # address is the same at capture and replay of the next graph piece.
        out = x.new_empty((*x.shape[:-1], runtime.outputs))
        torch.ops.vllm.prq_linear_out(
            x.reshape(-1, x.shape[-1]), bias, out.view(-1, runtime.outputs), self.prefix
        )
        return out


# --------------------------------------------------------------------------
# Routed experts.
# --------------------------------------------------------------------------


class PrqMoERuntime:
    """Prepared B12X PRQ routed experts.

    Decode rows run W2A16 on the A4 planes (B12X `a16_max_tokens`) and
    prefill rows run W2A4; both handles share the weights. A calibrated
    N-major bank (no W2-s readers) runs prefill W2A16 except in its calibrated
    roles (`routed_prefill`). Decode executions
    are planned for exact token counts: every count up to the largest CUDA graph
    size is kept (graphs replay them); other decode counts use one capacity
    plan per power of two. Prefill
    executions are capacity plans (B12X binds fewer rows to them): one for
    chunks of up to 128 rows and one up to `prefill_rows`, so prompts of new
    lengths do not prepare B12X sessions (device syncs) while serving. Prefill
    chunks in `_STAGED_PREFILL_TOKENS` run the staged kernels where B12X
    admits the shape."""

    single_request = False  # see PrqLinearRuntime
    prefill_rows = 0  # the largest prefill call; 0: exact plans above 128 rows
    routed_prefill = None  # GB10 prefill roles (modelopt_prq_prefill)

    def __init__(
        self,
        w13_seeds: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_seeds: torch.Tensor,
        w2_scales: torch.Tensor,
        *,
        recipe: PrqRecipe | None = None,
        layout: PrqMoELayout = PRQ_MOE_LAYOUTS[MoEActivation.RELU2_NO_MUL],
        graph_sizes: tuple[int, ...],
        decode_capacity: int,
        decode_query: int = 1,
        prefill_globals: tuple[torch.Tensor, torch.Tensor] | None = None,
        input_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        weight_scales_2: tuple[torch.Tensor, torch.Tensor] | None = None,
        weight_constraints=None,
    ):
        recipe = recipe or PrqRecipe(PRQ2, 128, 128)
        moe = get_b12x_fused_moe()
        assert moe is not None
        self.moe = moe
        self.codec, self.layout = recipe.codec, layout
        self.staged_prefill_required = recipe.staged_prefill_required
        self.device = w13_seeds.device
        self.hidden = recipe.codec.in_features(w13_seeds.shape[2])
        # One lossless bank serves retained A4, ordinary staged A4 and A16.
        # This cold capability proof precedes choosing the persistent packing.
        self.calibrated_retained_g16 = retained_g16_packing_supported(
            recipe,
            layout,
            w13_seeds,
            self.hidden,
            self.device,
            prefill_globals,
            input_scales,
            weight_scales_2,
        )
        if self.calibrated_retained_g16:
            if weight_constraints is None:
                weight_constraints = moe.WeightPlanConstraints(
                    required_packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR
                )
            elif (
                weight_constraints.required_packing
                is not moe.WeightPacking.PRQ2_COMPACT_N_MAJOR
            ):
                self.calibrated_retained_g16 = False
        # Cold proof for the generic staged G32 reader of the same decode bank.
        # The loader selects this packing only under the explicit mixed-decode
        # opt-in; no W2-s globals are inferred from ModelOpt scale_2 metadata.
        self.staged_n_major_g32 = (
            recipe.codec.quant_algo == "PRQ2"
            and recipe.group_size == recipe.w2_group_size == 32
            and layout.nonlinearity == "relu2"
            and prefill_globals is None
            and input_scales is not None
            and weight_scales_2 is not None
            and weight_constraints is not None
            and weight_constraints.required_packing
            is moe.WeightPacking.PRQ2_COMPACT_N_MAJOR
        )
        # PRQ2 N-major staged readers lack W2-s support. Calibrated prefill
        # uses its dedicated role, and the other widths use A16 on that bank.
        self.a16_prefill = (
            weight_constraints is not None
            and weight_constraints.required_packing
            is getattr(moe.WeightPacking, "PRQ2_COMPACT_N_MAJOR", None)
            and prefill_globals is not None
            and not self.calibrated_retained_g16
        )
        self.w2s = prefill_globals is not None and not self.a16_prefill
        self.graph_sizes = frozenset(graph_sizes)
        self.decode_capacity = decode_capacity
        self.decode_query = decode_query
        self._pinned_executions: OrderedDict = OrderedDict()
        self._paired_exact_row_intervals = None
        self._paired_exact_executions: OrderedDict = OrderedDict()
        self._packed_a16_rows = None
        self._packed_a16_executions: OrderedDict = OrderedDict()
        self._executions: OrderedDict = OrderedDict()
        self._ordinary_short_a16_executions: OrderedDict = OrderedDict()
        self.ordinary_short_a16 = False
        self.ordinary_short_a16_experts = None
        self.prepared_calls = 0
        static = {}
        if input_scales is not None:
            static = {
                "w13_input_scale": input_scales[0].to(self.device),
                "w2_input_scale": input_scales[1].to(self.device),
            }
        if weight_scales_2 is not None:
            # Per-expert weight scales (ModelOpt weight_scale_2), float32 [E].
            static |= {
                "w13_weight_scale_2": weight_scales_2[0].to(self.device),
                "w2_weight_scale_2": weight_scales_2[1].to(self.device),
            }
        weights = moe.PRQ2Weights(
            w13_seeds=_aligned_contiguous(w13_seeds),
            w13_scales=_aligned_contiguous(w13_scales),
            w2_seeds=_aligned_contiguous(w2_seeds),
            w2_scales=_aligned_contiguous(w2_scales),
            # W2-s: per-expert FP32 prefill globals [E] (A4 only).
            **(
                {}
                if not self.w2s
                else {
                    "w13_prefill_global": prefill_globals[0].to(self.device),
                    "w2_prefill_global": prefill_globals[1].to(self.device),
                }
            ),
            **static,
        )

        constraints = (
            {} if weight_constraints is None else {"constraints": weight_constraints}
        )

        def prepare(a16_max_tokens, source=weights):
            plan = moe.plan_weights(
                source=recipe.codec.moe_source(
                    moe,
                    recipe.group_size,
                    recipe.codebook,
                    w2s=self.w2s,
                    static_input=input_scales is not None,
                ),
                activation=moe.ActivationSpec(
                    mode="a4",
                    nonlinearity=layout.nonlinearity,
                    io_dtype=torch.bfloat16,
                    a16_max_tokens=a16_max_tokens,
                ),
                geometry=moe.MoEGeometry(
                    num_experts=w13_seeds.shape[0],
                    hidden_size=self.hidden,
                    intermediate_size=w13_seeds.shape[1] // layout.w13_parts,
                ),
                **constraints,
            )
            return moe.prepare_weights(plan=plan, weights=source)

        self.experts = prepare(0)
        if self.staged_n_major_g32:
            record = self.experts._impl.representation_for("nvfp4")
            if (
                record.weight_layout != "prq2_n_major"
                or record.scale_format != "prq2_g32"
                or record.source_format != "prq2"
                or record.is_gated
                or not record.a4_static_input
                or record.a4_scale_domain != "raw_signed"
                or record.a4_w2s
                or self.experts._impl.prq_w2s
                or not self.experts._impl.prq_static_input
            ):
                raise RuntimeError(
                    "G32 staged A4 requires the exact raw signed decode bank"
                )
        self.small_group_n_major = (
            recipe.group_size in (16, 32)
            and recipe.w2_group_size == recipe.group_size
            and self.experts.plan.prepared_format.packing.value
            == "prq2_compact_n_major"
        )
        geometry = self.experts.plan.geometry
        self.wide_tiled_a16_tactic = None
        if (
            self.small_group_n_major
            and self.hidden == 1024
            and layout.nonlinearity == "relu2"
            and bolt.supports_decode_device(self.device)
        ):
            self.wide_tiled_a16_tactic = _WIDE_TILED_A16_TACTICS.get(
                (recipe.group_size, geometry.num_experts, geometry.intermediate_size)
            )
        # An explicitly packed bank is owned by both activation modes.
        self.decode_experts = prepare(
            decode_capacity, self.experts if constraints else weights
        )
        for name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
            if (
                getattr(self.decode_experts._impl, name).data_ptr()
                != getattr(self.experts._impl, name).data_ptr()
            ):
                raise RuntimeError("PRQ A16 decode must share the A4 weights")
        # A16 for every prefill row count (the cutoff is capped by the capacity).
        self.prefill_experts = (
            prepare(1 << 30, self.experts) if self.a16_prefill else self.experts
        )

    def _staged_geometry(self, top_k: int) -> bool:
        """Whether B12X has staged prefill kernels for these experts (SM12x)."""
        if torch.cuda.get_device_capability(self.device) not in ((12, 0), (12, 1)):
            return False
        from flashinfer.experimental.bolt.moe.fused_moe._tuning import (
            _prq2_staged_prefill_geometry,
        )

        geometry = self.experts.plan.geometry
        return _prq2_staged_prefill_geometry(
            geometry.num_experts, self.hidden, geometry.intermediate_size, top_k
        )

    def _prefill_chunk_limit(self, top_k: int) -> int:
        from flashinfer.experimental.bolt.moe.fused_moe._impl import (
            _dynamic_token_chunk_limit,
        )

        geometry = self.experts.plan.geometry
        limit = _dynamic_token_chunk_limit(
            geometry.num_experts,
            self.hidden,
            geometry.intermediate_size,
            top_k,
            "nvfp4",
        )
        if self.layout.nonlinearity == "relu2":
            limit = min(limit, _STAGED_PREFILL_TOKENS[1])
        return limit

    def check_long_prefill(self, top_k: int, max_rows: int) -> None:
        """Fail at load, not at the first long prefill, when calls of up to
        `max_rows` rows can exceed 128 and B12X has no A4 kernel above 128
        tokens for these experts (PRQ1, PRQ3, G32/G16)."""
        low, _ = _STAGED_PREFILL_TOKENS
        if max_rows < low or not self.staged_prefill_required:
            return
        group = self.experts.plan.source.prq2_group_size
        if not self._staged_geometry(top_k):
            raise ValueError(
                f"{self.codec.quant_algo} with group_size {group}: prefill above "
                "128 tokens needs a B12X staged geometry "
                "(_prq2_staged_prefill_geometry) on SM12x"
            )

    def _staged_prefill_config(self, tokens: int, top_k: int):
        low, high = _STAGED_PREFILL_TOKENS
        # The staged override is ReLU2 only; for gated experts B12X picks its
        # staged kernels itself.
        if not low <= tokens <= high or self.layout.nonlinearity != "relu2":
            return None
        if not self._staged_geometry(top_k):
            return None
        return self.moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_share_input=True,
            nvfp4_materialize_intermediate=True,
        )

    def _tiled_a16_config(self, tokens: int, top_k: int):
        if not self.small_group_n_major or top_k != 22:
            return None
        if self.wide_tiled_a16_tactic is not None and 64 < tokens <= 128:
            # These tactics were measured at the 128-row packed capacity.
            block_rows, stages = self.wide_tiled_a16_tactic
        elif tokens == 8 and prefill_device_resource(self.device) == (48, 48, 0):
            block_rows, stages = 8, 4
        else:
            return None
        return self._packed_a16_config(block_rows, stages)

    def _packed_a16_config(self, block_rows, stages, tile_n=128, tile_k=128):
        return self.moe.MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            w4a16_tile_config=(tile_k, tile_n, tile_k, tile_n),
            w4a16_block_size_m=block_rows,
            w4a16_pipeline_stages=stages,
        )

    def _scratch_current(self, scratch, *, capture=False) -> bool:
        """Whether `scratch` still views the current lane's workspace buffer."""
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if scratch is None:
            return False
        if not is_workspace_manager_initialized():
            return True
        if capture:
            return current_workspace_manager().owns_current_storage(scratch)
        if current_workspace_manager().is_locked():
            return True
        fresh = _workspace_views(((t.shape, t.dtype) for t in scratch), self.device)
        return _storage(fresh) == _storage(scratch)

    def _key(self, x, topk_ids, decode: bool) -> tuple[int, int, bool]:
        """Execution key: (planned tokens, top_k, decode)."""
        rows, top_k = x.shape[0], topk_ids.shape[1]
        low, high = _STAGED_PREFILL_TOKENS
        if not decode and rows < low:
            rows = low - 1  # the fused A4 loop
        elif not decode and rows <= high:
            rows = max(rows, self._prefill_capacities(top_k)[1])  # the staged kernels
        elif decode and rows not in self.graph_sizes:
            preferred = min(
                1 << (rows - 1).bit_length(), max(rows, self.decode_capacity)
            )
            # Tiled A16 selects its launch by packed capacity. A narrow eager
            # call may reuse a warm plan inside its capacity bucket.
            limit = (
                preferred
                if self.small_group_n_major and top_k == 22
                else self.decode_capacity
            )
            rows = min(
                (s for s in self.graph_sizes if rows <= s <= limit), default=preferred
            )
        return (rows, top_k, decode)

    def _prefill_capacities(self, top_k: int) -> tuple[int, int]:
        low, high = _STAGED_PREFILL_TOKENS
        return low - 1, min(self.prefill_rows, high, self._prefill_chunk_limit(top_k))

    def _declare_paired_exact_rows(self, intervals):
        plan = self.decode_experts.plan
        source, geometry = plan.source, plan.geometry
        if (
            geometry.hidden_size != 1024
            or (geometry.num_experts, geometry.intermediate_size)
            not in (
                (256, 2048),
                (256, 1280),
                (256, 1536),
                (384, 2048),
            )
            or self.layout.nonlinearity != "relu2"
            or (
                source.prq_codec,
                source.p1_codebook,
                source.prq2_group_size,
            )
            != ("p1", "dual32", 128)
            or not source.prq_static_input
            or source.prq_w2s
            or plan.prepared_format.packing.value != "prq1_compact_paired"
        ):
            return
        if self._paired_exact_row_intervals == intervals:
            return
        if self._paired_exact_row_intervals is not None or self.prepared_calls:
            raise RuntimeError("Exact PRQ1 rows must be declared before Routed warmup")
        self._paired_exact_row_intervals = intervals

    def _declare_packed_a16_rows(self, tactic, qualified_rows):
        """Keep an exact packed A16 owner for the observed live resource."""
        plan = self.decode_experts.plan
        source = plan.source
        if (
            not (self.small_group_n_major or source.prq2_group_size == 128)
            or self.hidden != 1024
            or self.layout.nonlinearity != "relu2"
            or source.prq_codec != "p2"
            or not source.prq_static_input
            or source.prq_w2s
            or plan.prepared_format.packing.value != "prq2_compact_n_major"
        ):
            return False
        resource = prefill_device_resource(self.device)
        if resource is None or not (
            resource == (48, 48, 0) or (resource[:2] == (40, 48) and resource[2])
        ):
            return False
        widths = frozenset(
            width
            for width in qualified_rows.get(resource[0], ())
            if 0 < width <= self.decode_capacity
        )
        if not widths:
            return False
        selected = (resource, widths, tactic)
        if self._packed_a16_rows == selected:
            return True
        if self._packed_a16_rows is not None or self.prepared_calls:
            raise RuntimeError(
                "Exact packed A16 rows must be declared before Routed warmup"
            )
        self._packed_a16_rows = selected
        return True

    def _uses_exact_packed_a16(self, rows):
        selected = self._packed_a16_rows
        return (
            selected is not None
            and rows in selected[1]
            and prefill_device_resource(self.device) == selected[0]
        )

    def _execution_selection(
        self, x, topk_ids, decode, *, allow_paired_exact=True, ordinary_short_a16=False
    ):
        """Select with the opt-out shared by exact A16 plans."""
        rows, top_k = x.shape[0], topk_ids.shape[1]
        if ordinary_short_a16:
            if not decode or not 1 <= rows <= _PREPARED_SHORT_A16_ROWS or top_k != 22:
                raise ValueError("Short Routed A16 needs real small top-22 rows")
            capacity = 8 if rows <= 8 else _PREPARED_SHORT_A16_ROWS
            return (capacity, top_k, True), self._ordinary_short_a16_executions
        intervals = self._paired_exact_row_intervals
        if (
            allow_paired_exact
            and decode
            and intervals
            and 3 <= rows <= self.decode_capacity
            and rows != 8
            and top_k == 22
        ):
            resource = prefill_device_resource(self.device)
            if resource is not None and any(
                lo <= rows <= hi for lo, hi in intervals.get(resource[0], ())
            ):
                # Ordinary bucketed eager plans may use the same cache key.
                return (rows, top_k, True), self._paired_exact_executions
        if (
            allow_paired_exact
            and decode
            and top_k == 22
            and self._uses_exact_packed_a16(rows)
        ):
            # The ordinary bucket may use the same key as this exact plan.
            return (rows, top_k, True), self._packed_a16_executions
        key = self._key(x, topk_ids, decode)
        pinned = decode or key[0] in self._prefill_capacities(key[1])
        return key, self._pinned_executions if pinned else self._executions

    def _prepare(
        self,
        x,
        topk_ids,
        topk_weights,
        decode: bool,
        *,
        allow_paired_exact=True,
        ordinary_short_a16=False,
    ):
        from flashinfer.experimental.bolt.preparation import (
            PreparationSession,
            PreparedCall,
        )

        moe = self.moe
        key, executions = self._execution_selection(
            x,
            topk_ids,
            decode,
            allow_paired_exact=allow_paired_exact,
            ordinary_short_a16=ordinary_short_a16,
        )
        exact_paired = executions is self._paired_exact_executions
        capacity = 3 if executions is self._executions else None
        cached = executions.get(key)
        if cached is not None and not self._scratch_current(
            cached[2], capture=ordinary_short_a16
        ):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PRQ graph capture found a moved vLLM workspace")
            executions.pop(key)[0].close()
            cached = None
        if cached is not None:
            if capacity is not None:
                executions.move_to_end(key)
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"PRQ graph capture of {key} requires an eager call")
        self.prepared_calls += 1
        if executions is self._packed_a16_executions:
            upper = self._packed_a16_rows
            assert upper is not None
            override = self._packed_a16_config(*upper[2])
        elif decode:
            override = self._tiled_a16_config(*key[:2])
        else:
            override = (
                None if self.a16_prefill else self._staged_prefill_config(*key[:2])
            )
        invocation = {"fast_math": False}
        if exact_paired:
            if override is not None:
                raise RuntimeError("Paired exact rows require the ordinary W4A16 plan")
            invocation.update(w4a16_block_size_m=8, w4a16_prq1_exact_rows=True)
        experts = self.decode_experts if decode else self.prefill_experts
        if ordinary_short_a16:
            experts = self.ordinary_short_a16_experts
            if experts is None:
                raise RuntimeError("Short Routed A16 has no borrowed expert bank")
        plan = moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=key[0], top_k=key[1]),
            invocation=invocation,
            routing=moe.RoutingSpec(deterministic_output=key[0] > 1 and not decode),
            override=override,
        )
        if capacity is not None and len(executions) == capacity:
            executions.popitem(last=False)[1][0].close()
        prepared_scratch = None

        def prepare_call(state):
            nonlocal prepared_scratch
            specs = [(s.shape, s.dtype) for s in state.scratch.scratch_specs()]
            # Bind workspace copies so the session holds no caller tensors.
            views = _workspace_views(
                specs + [(t.shape, t.dtype) for t in (x, topk_ids, topk_weights, x)],
                self.device,
            )
            scratch = views[: len(specs)]
            a, ids, weights, output = views[len(specs) :]
            a.copy_(x)
            ids.copy_(topk_ids)
            weights.copy_(topk_weights)
            prepared_scratch = scratch
            binding = state.bind(
                a=a, topk_ids=ids, topk_weights=weights, output=output, scratch=scratch
            )
            if override is not None and state.config.to_dict() != override.to_dict():
                raise RuntimeError("PRQ MoE planner did not honor the selected config")
            return PreparedCall(
                run=lambda: state.run(binding), output=output, owners=(scratch, binding)
            )

        session = PreparationSession(
            device=self.device, autotune=False, compile_workers=0
        )
        try:
            session.prepare((plan.request(name="prq2", prepare_call=prepare_call),))
            if prepared_scratch is None:
                raise RuntimeError("B12X preparation created no PRQ scratch")
        except BaseException:
            session.close()
            raise
        entry = (session, plan, prepared_scratch)
        executions[key] = entry
        state = _workspace_lane_state()
        storage = _storage(prepared_scratch)
        if state is not None:
            state["runtimes"].add(self)
            if storage != state["ptr"]:
                # Release this lane's old workspace across all layers before profiling.
                state["ptr"] = storage
                for runtime in list(state["runtimes"]):
                    runtime._drop_stale()
        if executions.get(key) is not entry:
            return self._prepare(
                x,
                topk_ids,
                topk_weights,
                decode,
                allow_paired_exact=allow_paired_exact,
                ordinary_short_a16=ordinary_short_a16,
            )
        return entry

    def _drop_stale(self) -> None:
        """Close executions viewing a replaced buffer and re-warm graph decode
        and pinned prefill plans on the new buffer. G32 also needs its
        largest staged plan because the profile run may lack a phase proof."""
        staged_g32 = getattr(self, "staged_n_major_g32", False)
        if staged_g32 and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Cannot refresh G32 PRQ workspace during capture")
        short = _STAGED_PREFILL_TOKENS[0] - 1
        rewarm_long = []
        rewarm_short = []
        rewarm_graphs = []
        for executions in (
            self._pinned_executions,
            self._paired_exact_executions,
            self._packed_a16_executions,
            self._executions,
            self._ordinary_short_a16_executions,
        ):
            for key, entry in list(executions.items()):
                if not self._scratch_current(entry[2]):
                    executions.pop(key)[0].close()
                    if (
                        executions is self._executions
                        or executions is self._ordinary_short_a16_executions
                    ):
                        continue
                    if not key[2] and key[0] == short:
                        rewarm_short.append(key[1])
                    elif staged_g32 and not key[2]:
                        # Only the short and maximum prefill capacities are pinned.
                        rewarm_long.append((key[0], key[1]))
                    elif key[2] and key[0] in self.graph_sizes:
                        if executions is self._packed_a16_executions:
                            upper = self._packed_a16_rows
                            assert upper is not None
                            if prefill_device_resource(self.device) != upper[0]:
                                continue
                        rewarm_graphs.append(
                            (
                                key[0],
                                key[1],
                                executions is not self._pinned_executions,
                            )
                        )
        if self.routed_prefill is not None:
            self.routed_prefill.drop_stale()
        for tokens, top_k, exact_paired in rewarm_graphs:
            self._run(
                *self._inputs(tokens, top_k), True, allow_paired_exact=exact_paired
            )
        for top_k in rewarm_short:
            self._warm_short_prefill(top_k)
        for tokens, top_k in rewarm_long:
            x, weights, ids = self._inputs(tokens, top_k)
            self._prepare(x, ids, weights, decode=False)

    def _inputs(self, tokens: int, top_k: int):
        experts = self.experts.plan.geometry.num_experts
        ids = torch.arange(tokens * top_k, dtype=torch.int32, device=self.device)
        x = torch.zeros(tokens, self.hidden, dtype=torch.bfloat16, device=self.device)
        weights = torch.full(
            (tokens, top_k), 1 / top_k, dtype=torch.float32, device=self.device
        )
        return x, weights, (ids % experts).reshape(tokens, top_k)

    def _warm_short_prefill(self, top_k: int) -> None:
        x, weights, ids = self._inputs(1, top_k)
        self._prepare(x, ids, weights, decode=False)

    def _warm_ordinary_short_a16(self, top_k):
        if (
            not self.ordinary_short_a16
            or not self.prefill_rows
            or self.hidden != 1024
            or top_k != 22
            or not ordinary_prefill_device(self.device)
        ):
            return
        rows = _PREPARED_SHORT_A16_ROWS
        if self.ordinary_short_a16_experts is None:
            moe = self.moe
            bank = self.decode_experts
            original = bank.plan
            if original.activation.a16_max_tokens < rows:
                packing = original.prepared_format.packing
                if packing not in (
                    moe.WeightPacking.PRQ1_COMPACT_PAIRED,
                    moe.WeightPacking.PRQ2_COMPACT_N_MAJOR,
                ):
                    return
                plan = moe.plan_weights(
                    source=original.source,
                    activation=replace(original.activation, a16_max_tokens=rows),
                    geometry=original.geometry,
                    constraints=moe.WeightPlanConstraints(required_packing=packing),
                )
                borrowed = moe.prepare_weights(plan=plan, weights=bank)
                for name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
                    if (
                        getattr(borrowed._impl, name).data_ptr()
                        != getattr(bank._impl, name).data_ptr()
                    ):
                        raise RuntimeError(
                            "Short Routed A16 must reuse the original expert bank"
                        )
                bank = borrowed
            self.ordinary_short_a16_experts = bank
        self._run(*self._inputs(8, top_k), True, ordinary_short_a16=True)
        self._run(*self._inputs(rows, top_k), True, ordinary_short_a16=True)

    def warmup(self, top_k: int) -> None:
        """Prepare decode graph sizes and the short prefill plan during b12x
        warm-up (after the profile run sizes the shared workspace)."""
        for tokens in sorted(self.graph_sizes):
            if tokens <= self.decode_capacity:
                self._run(*self._inputs(tokens, top_k), True)
        if self.prefill_rows:
            self._warm_short_prefill(top_k)
        self._warm_ordinary_short_a16(top_k)
        if self.routed_prefill is not None:
            self.routed_prefill.warmup(top_k, self.prefill_rows)
        if (
            getattr(self, "calibrated_retained_g16", False)
            or getattr(self, "staged_n_major_g32", False)
        ) and self.prefill_rows >= _STAGED_PREFILL_TOKENS[0]:
            # Always prepare the largest staged capacity independently on
            # this same arena, including when retained endpoints are enabled.
            rows = self._prefill_capacities(top_k)[1]
            x, weights, ids = self._inputs(rows, top_k)
            self._prepare(x, ids, weights, False)
            if self.routed_prefill is not None:
                # Restore retained owners if generic preparation grew the arena.
                self.routed_prefill.warmup(top_k, self.prefill_rows)

    def close(self) -> None:
        if self.routed_prefill is not None:
            self.routed_prefill.close()
        entries = (
            *self._executions.values(),
            *self._pinned_executions.values(),
            *self._paired_exact_executions.values(),
            *self._packed_a16_executions.values(),
            *self._ordinary_short_a16_executions.values(),
        )
        self._executions.clear()
        self._pinned_executions.clear()
        self._paired_exact_executions.clear()
        self._packed_a16_executions.clear()
        self._ordinary_short_a16_executions.clear()
        with ExitStack() as stack:
            for session, _, _ in entries:
                stack.callback(session.close)

    def _run(
        self,
        x,
        topk_weights,
        topk_ids,
        decode: bool,
        *,
        routed_grid_size=None,
        early_prq1_routes=None,
        prq1_whole_fc1: bool = False,
        prq1_whole_fc2: bool = False,
        allow_paired_exact: bool = True,
        ordinary_short_a16: bool = False,
    ) -> torch.Tensor:
        capturing = torch.cuda.is_current_stream_capturing()
        allow_paired_exact = (
            allow_paired_exact
            and routed_grid_size is None
            and early_prq1_routes is None
            and not prq1_whole_fc1
        )
        if capturing:
            key, executions = self._execution_selection(
                x,
                topk_ids,
                decode,
                allow_paired_exact=allow_paired_exact,
                ordinary_short_a16=ordinary_short_a16,
            )
            if not decode:
                if not (
                    getattr(self, "calibrated_retained_g16", False)
                    or getattr(self, "staged_n_major_g32", False)
                ) or not pure_prefill_proven(x.shape[0]):
                    raise RuntimeError(
                        "generic PRQ A4 capture requires a canonical small-group "
                        "pure-prefill proof"
                    )
            elif not ordinary_short_a16:
                warmed = {
                    k[0]
                    for k in executions
                    if k[0] in self.graph_sizes and k[1:] == key[1:]
                }
                _check_capture(key[0], self.graph_sizes, warmed)
            entry = executions.get(key)
            if entry is None or not self._scratch_current(entry[2], capture=True):
                raise RuntimeError("PRQ capture requires exact current eager scratch")
            session, execution, scratch = entry
            if (
                session.state == "CLOSED"
                or execution.prepared is None
                or execution.prepared.closed
            ):
                raise RuntimeError("PRQ capture owner was released")
        else:
            session, execution, scratch = self._prepare(
                x,
                topk_ids,
                topk_weights,
                decode,
                allow_paired_exact=allow_paired_exact,
                ordinary_short_a16=ordinary_short_a16,
            )
        output = torch.empty_like(x)
        with session.capture() if capturing else nullcontext():
            binding = self.moe.bind(
                execution,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                scratch=scratch,
                routed_grid_size=routed_grid_size,
                early_prq1_routes=early_prq1_routes,
                prq1_whole_fc1=prq1_whole_fc1,
                prq1_whole_fc2=prq1_whole_fc2,
            )
            if _trace_dispatch(x.shape[0]):
                logger.info_once(
                    "Bolt dispatch MoE rows=%d capture=%s decode=%s "
                    "quant_mode=%s fused_prq2_a4=%s codec=%s",
                    x.shape[0],
                    capturing,
                    decode,
                    binding.quant_mode,
                    binding.w4a16_prq2_a4,
                    self.codec.quant_algo,
                )
            self.moe.run(binding=binding)
        return output

    def __call__(
        self,
        x,
        topk_weights,
        topk_ids,
        *,
        routed_grid_size=None,
        early_prq1_routes=None,
        prq1_whole_fc1: bool = False,
        prq1_whole_fc2: bool = False,
    ):
        if prq1_whole_fc2 and not prq1_whole_fc1:
            raise ValueError("Whole PRQ1 FC2 is only available with whole FC1")
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.hidden:
            raise ValueError("PRQ MoE requires BF16 [tokens, hidden_size] input")
        if topk_ids.dtype != torch.int32 or topk_ids.shape != topk_weights.shape:
            raise ValueError("PRQ MoE requires matching routes and int32 expert IDs")
        rows = x.shape[0]
        if not rows:
            return torch.empty_like(x)
        x = _aligned_contiguous(x)
        topk_ids = topk_ids.contiguous()
        if topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.float()
        topk_weights = topk_weights.contiguous()
        if (
            self.ordinary_short_a16_experts is not None
            and topk_ids.shape[1] == 22
            and routed_grid_size is None
            and early_prq1_routes is None
            and not prq1_whole_fc1
            and rows <= _PREPARED_SHORT_A16_ROWS
            and ordinary_moe_short_a16(rows)
            and ordinary_prefill_device(self.device)
        ):
            use_capacity = rows not in self.graph_sizes or rows > self.decode_capacity
            return self._run(
                x, topk_weights, topk_ids, True, ordinary_short_a16=use_capacity
            )
        if (
            self.routed_prefill is not None
            and routed_grid_size is None
            and early_prq1_routes is None
            and not prq1_whole_fc1
        ):
            out = self.routed_prefill(x, topk_weights, topk_ids)
            if out is not None:
                return out
        # The actual runner's exact proof is authoritative for this new bank.
        # FULL capture, mixed and padded steps fail it and keep the A16 policy.
        is_decode = (
            not (
                (
                    getattr(self, "calibrated_retained_g16", False)
                    or getattr(self, "staged_n_major_g32", False)
                )
                and pure_prefill_proven(rows)
            )
            and _decode_rows(rows, self.decode_query, self.single_request) == rows
        )
        limit = (
            self.decode_capacity
            if is_decode
            else self._prefill_chunk_limit(topk_ids.shape[1])
        )
        if prq1_whole_fc1:
            if (
                not is_decode
                or rows != 8
                or rows > limit
                or not (
                    routed_grid_size == 116
                    if prq1_whole_fc2
                    else (
                        routed_grid_size is None
                        or (
                            type(routed_grid_size) is int
                            and routed_grid_size == 119
                            and topk_ids.shape == (8, 22)
                        )
                    )
                )
                or early_prq1_routes is not None
            ):
                raise ValueError(
                    "Whole PRQ1 FC1 requires one exact A16 M8 plan "
                    "and its admitted grid"
                )
            return self._run(
                x,
                topk_weights,
                topk_ids,
                is_decode,
                routed_grid_size=routed_grid_size,
                prq1_whole_fc1=True,
                prq1_whole_fc2=prq1_whole_fc2,
            )
        if early_prq1_routes is not None:
            if (
                not is_decode
                or rows != 8
                or rows > limit
                or routed_grid_size is not None
            ):
                raise ValueError("Early PRQ1 packing requires one exact A16 M8 plan")
            return self._run(
                x,
                topk_weights,
                topk_ids,
                is_decode,
                early_prq1_routes=early_prq1_routes,
            )
        if routed_grid_size is not None:
            if not is_decode or rows > limit:
                raise ValueError(
                    "A tuned Routed grid requires one exact A16 decode plan"
                )
            return self._run(
                x, topk_weights, topk_ids, is_decode, routed_grid_size=routed_grid_size
            )
        if rows <= limit:
            upper = self._packed_a16_rows
            if (
                is_decode
                and upper is not None
                and rows in upper[1]
                and pure_prefill_proven(rows)
                and self._uses_exact_packed_a16(rows)
            ):
                return self._run(
                    x, topk_weights, topk_ids, is_decode, allow_paired_exact=False
                )
            return self._run(x, topk_weights, topk_ids, is_decode)
        return torch.cat(
            [
                self._run(
                    x[r],
                    topk_weights[r],
                    topk_ids[r],
                    is_decode,
                    allow_paired_exact=False,
                )
                for r in _pieces(0, rows, limit)
            ]
        )


def _prq_moe_forward_out(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: _layer_name_type,
    out: torch.Tensor,
    shared_out: torch.Tensor | None,
    norm_up_work: torch.Tensor | None = None,
    norm_up_ready: torch.Tensor | None = None,
) -> None:
    """The MoE layer (routing, shared experts, PRQ routed experts) into caller
    outputs. As a piecewise splitting op its outputs must keep their addresses
    between capture and replay (the next graph piece reads them), so the entry
    allocates them in traced code, as for attention."""
    layer = get_layer_from_name(_resolve_layer_name(layer_name))
    from contextlib import nullcontext

    from vllm.model_executor.layers.quantization.utils.prq_caller_outputs import (
        caller_outputs,
        same_output,
    )

    norm_scope = nullcontext()
    if norm_up_ready is not None:
        from vllm.model_executor.kernels.linear.nvfp4.b12x_prefill import (
            received_norm_up_packet,
        )

        norm_scope = received_norm_up_packet(
            layer, shared_experts_input, norm_up_work, norm_up_ready
        )
    with (
        norm_scope,
        caller_outputs(
            layer,
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            out,
            shared_out,
        ),
    ):
        result = layer._forward_impl(
            hidden_states, router_logits, shared_experts_input, input_ids
        )
    shared, routed = result if isinstance(result, tuple) else (None, result)
    if not same_output(routed, out):
        out.copy_(routed)
    if shared_out is not None and not same_output(shared, shared_out):
        shared_out.copy_(shared)


def _prq_moe_forward_out_fake(
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids,
    layer_name,
    out,
    shared_out,
    norm_up_work=None,
    norm_up_ready=None,
) -> None:
    return None


direct_register_custom_op(
    op_name="prq_moe_forward_out",
    op_func=_prq_moe_forward_out,
    mutates_args=["out", "shared_out"],
    fake_impl=_prq_moe_forward_out_fake,
    tags=(torch.Tag.needs_exact_strides,),
)


def _routed_out(hidden_states: torch.Tensor, hidden_dim_unpadded: int):
    """The routed output buffer, as the moe_forward fake: narrower than the
    input when the routed kernel writes an unpadded hidden size (e.g. PRQ
    shared experts next to TRT-LLM MXFP4 routed experts)."""
    if hidden_dim_unpadded > 0:
        return hidden_states.new_empty((*hidden_states.shape[:-1], hidden_dim_unpadded))
    return torch.empty_like(hidden_states)


def prq_moe_forward_entry(has_shared_experts: bool):
    """The MoE forward entry for a layer whose routed or shared experts hold PRQ
    layers: the splitting op keeps the PRQ calls out of piecewise graphs."""
    return _prq_moe_shared_entry if has_shared_experts else _prq_moe_entry


def _call_prq_moe_entry(
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids,
    layer_name,
    hidden_dim_unpadded,
    *,
    with_shared: bool,
    norm_up_packet: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    out = _routed_out(hidden_states, hidden_dim_unpadded)
    shared_out = (
        torch.empty_like(
            hidden_states if shared_experts_input is None else shared_experts_input
        )
        if with_shared
        else None
    )
    torch.ops.vllm.prq_moe_forward_out(
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids,
        layer_name,
        out,
        shared_out,
        *(() if norm_up_packet is None else norm_up_packet),
    )
    return (shared_out, out) if with_shared else out


def _prq_moe_entry(*args):
    return _call_prq_moe_entry(*args, with_shared=False)


def _prq_moe_shared_entry(*args, norm_up_packet=None):
    return _call_prq_moe_entry(*args, with_shared=True, norm_up_packet=norm_up_packet)


class ModelOptPrqMoEMethod(FusedMoEMethodBase):
    """Load PRQ expert seeds and scales and run the B12X PRQ fused MoE."""

    shared_experts_on_main_stream = True  # see ModelOptPrqLinearMethod

    def __init__(self, moe_config: FusedMoEConfig, recipe: PrqRecipe, prefix: str):
        super().__init__(moe_config)
        self.recipe, self.codec = recipe, recipe.codec
        self.prefix = prefix
        moe = get_b12x_fused_moe()
        if moe is None or not moe.is_supported():
            raise ValueError("PRQ routed experts require B12X on SM12x")
        _require_prq_b12x(recipe.codec)
        if moe_config.moe_backend not in ("auto", "b12x"):
            raise ValueError("PRQ routed experts require the b12x MoE backend")
        parallel = moe_config.moe_parallel_config
        if parallel.use_ep or parallel.ep_size != 1 or parallel.enable_eplb:
            raise ValueError("PRQ routed experts support TP, not EP or EPLB")
        clamp = ("swiglu_limit", "swiglu_alpha", "swiglu_beta")
        if any(getattr(moe_config, name, None) is not None for name in clamp):
            raise ValueError(
                "PRQ routed experts do not support a SwiGLU limit/alpha/beta"
            )
        if moe_config.in_dtype != torch.bfloat16:
            raise ValueError("PRQ routed experts require BF16 activations")
        if moe_config.has_bias:
            raise ValueError("PRQ routed experts require bias-free experts")
        self.layout = prq_moe_layout(moe_config.activation)
        if recipe.group_size not in self.codec.group_sizes:
            raise ValueError(
                f"{self.codec.quant_algo} routed experts require group_size in "
                f"{self.codec.group_sizes}: {prefix}"
            )

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def moe_forward_entry(self, has_shared_experts: bool):
        """The MoERunner forward entry: vllm::prq_moe_forward_out with outputs
        allocated in traced code (a piecewise splitting op, see _graph_sizes)."""
        return prq_moe_forward_entry(has_shared_experts)

    def maybe_roundup_sizes(
        self,
        hidden_size,
        intermediate_size_per_partition,
        act_dtype,
        moe_parallel_config,
    ):
        # Keep the logical sizes: the checkpoint pads the FC2 rows to whole
        # groups (create_weights).
        if hidden_size % 128:
            raise ValueError(
                f"PRQ {self.prefix}: hidden {hidden_size} must align to 128"
            )
        if (
            self.layout.nonlinearity == "relu2"
            and intermediate_size_per_partition % 128
        ):
            raise ValueError(
                f"PRQ {self.prefix}: ReLU2 per-rank intermediate "
                f"{intermediate_size_per_partition} must align to 128"
            )
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if layer.apply_router_weight_on_input:
            raise ValueError("PRQ routed experts require output-weighted routing")
        self.maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, params_dtype, None
        )
        local_i, codec = intermediate_size_per_partition, self.codec
        w13_rows = local_i * self.layout.w13_parts
        seeds, e4m3 = torch.uint8, torch.float8_e4m3fn
        group, w2_group = self.recipe.group_size, self.recipe.w2_group_size
        if hidden_size % group:
            raise ValueError(
                f"PRQ hidden size {hidden_size} must align to group_size {group}"
            )
        if local_i % w2_group:
            raise ValueError(
                f"PRQ {self.prefix}: padded FC2 rows (I {local_i} not a multiple of "
                f"group_size {w2_group}) are not supported yet "
                "(needs FlashInfer pack_weight(in_features=...) logical-K support)"
            )
        if local_i % codec.seed_weights:
            raise ValueError(
                f"PRQ {self.prefix}: {codec.quant_algo} FC2 width {local_i} does not "
                f"hold whole seeds ({codec.seed_weights} weights each)"
            )
        h = hidden_size
        for name, shape, dtype in (
            ("w13_weight", (num_experts, w13_rows, codec.seed_bytes(h)), seeds),
            ("w13_weight_scale", (num_experts, w13_rows, h // group), e4m3),
            ("w2_weight", (num_experts, h, codec.seed_bytes(local_i)), seeds),
            ("w2_weight_scale", (num_experts, h, local_i // w2_group), e4m3),
        ):
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(shape, dtype=dtype), requires_grad=False
                ),
            )
            getattr(layer, name).weight_loader = self.weight_loader
            # (expert, projection) pairs the checkpoint supplied: the loader
            # reports the parameter name, not the expert, as loaded.
            getattr(layer, name).prq_loaded = set()
        fc1_shards = tuple(s for s in self.layout.shard_ids if s != "w2")
        for suffix in _OPTIONAL_SCALARS:
            for prefix, shards in (("w13", fc1_shards), ("w2", ("w2",))):
                _register_scalar_buffer(
                    layer,
                    f"{prefix}_{suffix}",
                    (num_experts,),
                    self.prefill_global_loader,
                    shards,
                )
        config = get_current_vllm_config()
        _check_parallel(config)
        if getattr(config, "lora_config", None) is not None:
            # moe_forward is opaque for the MoE-LoRA path; the PRQ entry is not.
            raise ValueError("PRQ routed experts do not support LoRA")
        self.graph_sizes = _graph_sizes(config)
        self.decode_capacity = max(
            _decode_capacity(config), max(self.graph_sizes, default=0)
        )
        self.decode_query = _decode_query(config)
        layer._prq_no_reload = _PrqNoReload()

    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        """Copy one expert projection. FC1 projections (w1, and w3 for gated
        experts) keep this rank's I rows in their row block; w2 (down) keeps this
        rank's K range (whole seeds and scale groups; seeds are uint8 bytes, and
        a rank's byte range holds whole seeds)."""
        if shard_id not in self.layout.shard_ids:
            raise ValueError(
                f"PRQ {self.layout.nonlinearity} experts have no {shard_id} projection"
            )
        if not 0 <= expert_id < param.shape[0]:
            raise ValueError(f"invalid PRQ expert index: {expert_id}")
        rank, tp = self.moe.tp_rank, self.moe.moe_parallel_config.tp_size
        destination = param.data[expert_id]
        if shard_id != "w2":
            # FC1 row blocks in layout order (up, then gate, for gated experts).
            rows = destination.shape[0] // self.layout.w13_parts
            block = self.layout.shard_ids.index(shard_id)
            destination = destination[block * rows : (block + 1) * rows]
        rows, cols = destination.shape
        expected = (rows, cols * tp) if shard_id == "w2" else (rows * tp, cols)
        if (
            loaded_weight.dtype != destination.dtype
            or tuple(loaded_weight.shape) != expected
        ):
            raise ValueError(
                f"invalid PRQ tensor {weight_name}: expected {destination.dtype}"
                f"{expected}, got {loaded_weight.dtype}{tuple(loaded_weight.shape)}"
            )
        if shard_id == "w2":
            source = loaded_weight.narrow(1, rank * cols, cols)
        else:
            source = loaded_weight.narrow(0, rank * rows, rows)
        if (
            source.device.type == "cpu"
            and destination.is_cuda
            and current_platform.is_integrated_gpu(destination.device.index)
        ):
            # On GB10 a host-to-GPU copy that first touches memory-mapped
            # checkpoint pages is slow; a host copy first touches them at 2-5
            # GB/s. A large MoE checkpoint loads in 50-54 s this way and in 74 s
            # with copy_weight_ (its page touch); discrete GPUs copy directly.
            source = source.clone()
        destination.copy_(source)
        param.prq_loaded.add((expert_id, shard_id))
        return True if return_success else None

    def prefill_global_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        """One expert projection's W2-s prefill global (float32 scalar). Gated
        experts run one FC1 global: gate and up must carry the same value."""
        if not 0 <= expert_id < param.shape[0]:
            raise ValueError(f"invalid PRQ expert index: {expert_id}")
        _store_scalar(param, loaded_weight, shard_id, expert_id, weight_name)
        return True if return_success else None

    def get_fused_moe_quant_config(self, layer):
        return None

    def _pop_optional_pair(self, layer, suffix: str):
        kind = "input_scale" if suffix == "input_scale" else "prefill_global"
        n13, n2 = f"w13_{suffix}", f"w2_{suffix}"
        v13 = _load_scalar(getattr(layer, n13), f"{self.prefix}.{n13}", kind=kind)
        v2 = _load_scalar(getattr(layer, n2), f"{self.prefix}.{n2}", kind=kind)
        delattr(layer, n13)
        delattr(layer, n2)
        if (v13 is None) != (v2 is None):
            raise ValueError(f"PRQ {self.prefix}: {suffix} for FC1 or FC2 only")
        if v13 is None or v2 is None:
            return None
        if suffix == "weight_scale_2" and bool((v13 == 1).all() and (v2 == 1).all()):
            return None
        return v13, v2

    def _check_coverage(self, layer) -> None:
        """Every expert projection must be loaded once any is: a missing one
        would stay uninitialized memory. (No load at all: a dummy load.)"""
        experts = range(layer.w13_weight.shape[0])
        fc1 = [s for s in self.layout.shard_ids if s != "w2"]
        names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        if not any(getattr(layer, name).prq_loaded for name in names):
            return
        for name in names:
            loaded = getattr(layer, name).prq_loaded
            shards = ["w2"] if name.startswith("w2") else fc1
            missing = {(e, s) for e in experts for s in shards} - loaded
            if missing:
                raise ValueError(
                    f"PRQ {self.prefix}.{name}: the checkpoint has no tensor for "
                    f"(expert, projection) {sorted(missing)[:4]}"
                    + (" ..." if len(missing) > 4 else "")
                )

    def process_weights_after_loading(self, layer):
        if getattr(self, "runtime", None) is not None:
            raise RuntimeError("Weight reloading is not supported for PRQ layers")
        self._check_coverage(layer)
        tactics = bolt.routed_tactics(self, layer)
        prefill_globals = self._pop_optional_pair(layer, "prefill_global")
        input_scales = self._pop_optional_pair(layer, "input_scale")
        weight_scales_2 = self._pop_optional_pair(layer, "weight_scale_2")
        small_group_bank = bolt.small_group_n_major_layer(
            self,
            layer,
            prefill_globals=prefill_globals,
            input_scales=input_scales,
            weight_scales_2=weight_scales_2,
        )
        weight_constraints = bolt.paired_prq1_constraints(
            self,
            layer,
            prefill_globals=prefill_globals,
            input_scales=input_scales,
            weight_scales_2=weight_scales_2,
        ) or bolt.n_major_constraints(
            tactics
            or small_group_bank
            or bolt.n_major_layer(self, layer, calibrated=prefill_globals is not None)
        )
        self.runtime = PrqMoERuntime(
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
            recipe=self.recipe,
            layout=self.layout,
            graph_sizes=self.graph_sizes,
            decode_capacity=self.decode_capacity,
            decode_query=self.decode_query,
            prefill_globals=prefill_globals,
            input_scales=input_scales,
            weight_scales_2=weight_scales_2,
            weight_constraints=weight_constraints,
        )
        config = get_current_vllm_config()
        self.runtime.single_request = config.scheduler_config.max_num_seqs == 1
        self.runtime.ordinary_short_a16 = config.speculative_config is None
        self.runtime.prefill_rows = _prefill_rows(config, self.graph_sizes)
        self.runtime.check_long_prefill(
            self.moe.experts_per_token, self.runtime.prefill_rows
        )
        # The Bolt top-22 decode dispatcher; NemotronH MoE layers call it.
        self.bolt_decode = bolt.decode_dispatch(
            self.runtime, self.prefix, tactics, self.moe.experts_per_token
        )
        # Small-group A4 defaults to the generic staged reader. The opt-in
        # G32 endpoints borrow the exact same bank. G16 keeps its own policy.
        self.runtime.routed_prefill = (
            make_retained_g32_prefill(self.runtime, self.prefix, input_scales)
            if small_group_bank and not self.runtime.calibrated_retained_g16
            else make_routed_prefill(self.runtime, prefill_globals, input_scales)
        )
        prepared = self.runtime.experts._impl.representation_for("nvfp4")
        # The prepared representation owns (or aliases) the storage; replace the
        # loader parameters with it.
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            delattr(layer, name)
        for name in ("w13", "w2", "w13_scale", "w2_scale"):
            layer.register_buffer(f"prq2_{name}", getattr(prepared, name))
        # vLLM's b12x warm-up (after the profile run has sized the shared
        # workspace, before CUDA graph capture) prepares the executions.
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self, layer, token_counts: tuple[int, ...], output_dtype: torch.dtype
    ) -> B12xWarmupUnit:
        """One decode execution per graph size and the short prefill plan, on
        the workspace that the profile run sized (a load-time warm-up would be
        closed and prepared again when the profile run grows it)."""
        runtime = self.runtime
        routed = runtime.routed_prefill
        top_k = self.moe.experts_per_token
        range_active = (
            routed is not None
            and runtime.prefill_rows > 0
            and ordinary_prefill_device(runtime.device)
        )

        def finalize_range_owners():
            from flashinfer.experimental.bolt.preparation._measurement import (
                no_compilation,
            )

            # A later layer can grow the arena during the sizing pass.
            # Ordinary short A16 prepares on the locked final arena first;
            # otherwise rebind without compiling fresh code.
            if runtime.ordinary_short_a16:
                runtime.warmup(top_k)
            with no_compilation():
                runtime.warmup(top_k)

        return B12xWarmupUnit(
            name="PRQ routed experts",
            key=(type(self), id(runtime)),
            compile=lambda: runtime.warmup(top_k),
            finalize=finalize_range_owners if range_active else None,
            validate=(lambda: routed.validate_range_warmup(top_k, runtime.prefill_rows))
            if range_active
            else None,
        )

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        return self.runtime(x, topk_weights, topk_ids)


ROUTED_PROJECTIONS = (
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "w1",
    "w2",
    "w3",
)


def _prq_routed_entries(config, prefix: str) -> list[dict[str, Any]]:
    """Quantized-layer entries belonging to a routed-experts module."""
    entries = [
        info
        for c in config._quantized_layer_prefix_candidates(prefix)
        for key, info in config.quantized_layers.items()
        if key == c or key.startswith(c + ".")
    ]
    if prefix.endswith(".experts"):
        parent = prefix.rsplit(".experts", 1)[0]
        entries += [
            config.quantized_layers[key]
            for c in config._quantized_layer_prefix_candidates(parent)
            for proj in ROUTED_PROJECTIONS
            if (key := f"{c}.{proj}") in config.quantized_layers
        ]
    return entries


def get_prq_quant_method(config, layer, prefix: str, quant_algo: str | None):
    """Resolve a PRQ quant method for a MIXED_PRECISION layer, or None."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase

    if isinstance(layer, RoutedExperts):
        entries = _prq_routed_entries(config, prefix)
        algos = {str(info.get("quant_algo")).upper() for info in entries}
        if not (algos & set(PRQ_QUANT_ALGOS)):
            return None
        if len(algos) > 1:
            raise ValueError(f"Mixed quant_algo within {prefix}: {sorted(algos)}")
        recipes = {prq_recipe(dict(info), prefix) for info in entries}
        if len(recipes) > 1:
            raise ValueError(
                f"Mixed PRQ recipes within {prefix}: {sorted(map(str, recipes))}"
            )
        return ModelOptPrqMoEMethod(
            layer.moe_config, next(iter(recipes)), prefix=prefix
        )
    if quant_algo not in PRQ_QUANT_ALGOS:
        return None
    fields = (
        "quant_algo",
        "group_size",
        "seed_decode_codebook",
        "scale_kind",
    )
    defaults = {"scale_kind": "direct"}
    if quant_algo == "PRQ1":
        defaults["seed_decode_codebook"] = "dual32"
    entry = {f: config._resolve_layer_field(prefix, f, defaults.get(f)) for f in fields}
    recipe = prq_recipe({f: v for f, v in entry.items() if v is not None}, prefix)
    if isinstance(layer, LinearBase):
        return ModelOptPrqLinearMethod(recipe, prefix=prefix)
    raise ValueError(f"{quant_algo} requires a linear or routed experts: {prefix}")


# The loader takes routed expert weights (FusedMoE weight_loader contract).
ModelOptPrqMoEMethod.weight_loader.supports_moe_loading = True  # ty: ignore[missing-attribute]
