# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GB10 packed Q8 latent Up/Down SW32 owners for proven prefill.

One canonical weight is shared by query-keyed owners; startup warms the
qualified rows before serving. Decode and other shapes retain the default Plan.
"""

from contextlib import nullcontext
from dataclasses import replace

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_Q8_PREFILL_ROWS = {
    (1024, 4096): (1024, 2048, 4096, 8192),
    (4096, 1024): (1024, 2048, 4096, 8192),
}
_Q8_LATENT_SHAPES = {".fc1_latent_proj": (1024, 4096), ".fc2_latent_proj": (4096, 1024)}


def _tensor_identity(tensor):
    try:
        version = tensor._version
    except RuntimeError:
        version = None
    return (
        id(tensor),
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        version,
    )


def _weight_identity(weight):
    return (
        id(weight),
        weight.codec,
        weight.seed_layout,
        weight.in_features,
        weight.out_features,
        _tensor_identity(weight.values),
        _tensor_identity(weight.metadata),
    )


class _Q8PrefillOwner:
    def __init__(self, plan, weight, source, *, shared=None, out=None):
        from flashinfer.experimental.bolt.preparation import (
            PreparationSession,
            PreparedCall,
        )

        self.plan, self.weight = plan, weight
        self.joined = shared is not None
        self.provided_out = out is not None
        self.identity = _weight_identity(weight)
        self.closed = self.captured = False
        self.session = PreparationSession(
            device=source.device,
            autotune=False,
            compile_workers=0,
            reclaim_programs=False,
        )

        def primer(state):
            return PreparedCall(
                run=lambda: state.run(
                    source,
                    weight.values,
                    weight.metadata,
                    None,
                    **({"shared_bf16": shared} if self.joined else {}),
                    **({"out": out} if self.provided_out else {}),
                ),
                owners=(weight, state),
            )

        try:
            self.session.prepare(
                (plan.request(name="q8_latent_prefill", prepare_call=primer),)
            )
            self.prepared = plan.prepared
            if self.prepared is None:
                raise RuntimeError("Q8 prefill preparation did not publish an owner")
        except BaseException:
            self.close()
            raise

    def validate(self, weight):
        if (
            self.closed
            or self.session.state == "CLOSED"
            or self.plan.prepared is not self.prepared
            or self.identity != _weight_identity(weight)
        ):
            raise RuntimeError("Q8 prefill owner changed; invalidate graphs and reload")

    def run(self, source, api, *, shared=None, out=None):
        self.validate(self.weight)
        if self.provided_out != (out is not None):
            raise ValueError("Q8 owner and output form must match")
        if self.joined != (shared is not None):
            raise ValueError("Q8 owner role and shared addend must match")
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            self.captured = True
        with self.session.capture() if capturing else nullcontext():
            if self.joined:
                return api.mm_q8_post_bf16_join(
                    source,
                    self.weight,
                    shared,
                    plan=self.plan,
                    **({"out": out} if self.provided_out else {}),
                )
            return api.mm(source, self.weight, plan=self.plan)

    def close(self):
        if not self.closed:
            self.closed = True
            self.session.close()


def close_q8_latent_prefill(layer):
    """Reload/teardown after the caller invalidates dependent graphs."""
    vars(layer).pop("_b12x_q8_output_join_compiled_capable", None)
    vars(layer).pop("_b12x_q8_output_join_registration", None)
    vars(layer).pop("_b12x_q8_output_join_runtime_topology", None)
    owners = vars(layer).pop("_b12x_q8_prefill_owners", {})
    joined = vars(layer).pop("_b12x_q8_output_join_owners", {})
    vars(layer).pop("_b12x_q8_prefill_device", None)
    errors = []
    for owner in (*owners.values(), *joined.values()):
        try:
            owner.close()
        except BaseException as error:
            errors.append(error)
    if errors:
        raise errors[0]


def _q8_latent_shape(layer):
    weight = layer.b12x_block_weight
    if weight.codec != "q8_0":
        return None
    for suffix, shape in _Q8_LATENT_SHAPES.items():
        if getattr(layer, "prefix", "").endswith(suffix):
            return shape if (weight.out_features, weight.in_features) == shape else None
    return None


def _q8_ordinary_prefill_device(device):
    """Q8-qualified ordinary physical40/48; Green is only a benchmark proxy."""
    from .modelopt_prq_prefill import prefill_device_resource

    return prefill_device_resource(device) in ((40, 40, 0), (48, 48, 0))


def q8_latent_prefill_owner(layer, source, api, *, bias=None, warmup=False):
    """Select proven ordinary40/48 Q8 calls; warmup has no serving phase."""
    weight = layer.b12x_block_weight
    shape = _q8_latent_shape(layer)
    if torch.compiler.is_compiling() or shape is None:
        return None
    rows = source.shape[0]
    capacities = _Q8_PREFILL_ROWS[shape]
    capacity = next((n for n in capacities if rows <= n), None)
    if (
        type(rows) is not int
        or rows <= 128
        or capacity is None
        or source.dtype != torch.bfloat16
        or bias is not None
    ):
        return None
    from .modelopt_prq_prefill import pure_prefill_proven

    if not warmup and not pure_prefill_proven(source.shape[0]):
        return None
    if not _q8_ordinary_prefill_device(source.device):
        return None
    from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
        plan_q8_latent_prefill,
    )
    from flashinfer.experimental.bolt.preparation.device import detect_device

    capturing = torch.cuda.is_current_stream_capturing()
    identity = getattr(layer, "_b12x_q8_prefill_device", None)
    if identity is None:
        if capturing:
            raise RuntimeError("Q8 prefill capture requires an exact eager call")
        identity = detect_device(source.device).identity
        layer._b12x_q8_prefill_device = identity
    query = api.query_from_call(source, weight, activation_mode="a16")
    if rows != capacity:
        from .modelopt_prq_prefill import ordinary_prefill_device

        if not ordinary_prefill_device(source.device):
            return None
        query = replace(query, num_tokens=capacity, expected_m=None)
    owners = getattr(layer, "_b12x_q8_prefill_owners", {})
    owner = owners.get(query)
    if owner is not None:
        owner.validate(weight)
        return owner
    plan = plan_q8_latent_prefill(
        query, device_identity=identity, sm_budget=identity.sm_count
    )
    if plan is None:
        return None
    if capturing:
        raise RuntimeError("Q8 prefill capture requires an exact eager call")
    for existing in owners.values():
        existing.validate(weight)
    if len(owners) >= len(_Q8_PREFILL_ROWS[shape]):
        raise RuntimeError("Q8 prefill query set changed; invalidate graphs and reload")
    owner = _Q8PrefillOwner(plan, weight, source)
    logger.info_once("B12X Q8 latent prefill plan, %d rows", source.shape[0])
    if not owners:
        layer._b12x_q8_prefill_owners = owners
    owners[query] = owner
    return owner


def warm_q8_latent_prefill(layer, api, token_counts, output_dtype):
    """Startup-only exact-owner preparation; normal calls retain phase proof."""
    if output_dtype != torch.bfloat16 or _q8_latent_shape(layer) is None:
        return
    weight = layer.b12x_block_weight
    if not _q8_ordinary_prefill_device(weight.values.device):
        return
    capacity = max(token_counts, default=0)
    for rows in _Q8_PREFILL_ROWS[(weight.out_features, weight.in_features)]:
        if rows > capacity:
            continue
        source = torch.zeros(
            (rows, weight.in_features), dtype=output_dtype, device=weight.values.device
        )
        owner = q8_latent_prefill_owner(layer, source, api, warmup=True)
        if owner is not None:
            owner.run(source, api)


# Join queries own a prepared capacity while the launch uses actual rows.
_Q8_OUTPUT_JOIN_CAPABILITY_ROWS = (1024, 2048, 4096, 8192)


def _q8_output_join_capacity(rows):
    if type(rows) is not int or not 129 <= rows <= _Q8_OUTPUT_JOIN_CAPABILITY_ROWS[-1]:
        return None
    return next(
        capacity for capacity in _Q8_OUTPUT_JOIN_CAPABILITY_ROWS if rows <= capacity
    )


def _q8_output_join_device(device):
    from .modelopt_prq_prefill import prefill_device_resource

    return prefill_device_resource(device) == (48, 48, 0)


def _q8_output_join_topology(layer):
    """Cold parallel facts stay live; serving needs no global config context."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.forward_context import get_forward_context, is_forward_context_available

    bound = getattr(layer, "_b12x_q8_output_join_runtime_topology", None)
    if bound is None:
        config = get_current_vllm_config_or_none()
        if config is None:
            return False
        parallel = config.parallel_config
    else:
        parallel, registered = bound
        actual = (
            get_forward_context().no_compile_layers
            if is_forward_context_available()
            else registered
        )
        if actual.get(layer.prefix) is not layer:
            return False
    return (
        getattr(layer, "tp_size", None) == 1
        and parallel.tensor_parallel_size
        == parallel.pipeline_parallel_size
        == parallel.data_parallel_size
        == 1
        and not parallel.enable_expert_parallel
        and not parallel.use_sequence_parallel_moe
    )


def q8_latent_output_join_enabled(layer):
    """Phase-aware marker: existing optimized decode guards must still see False."""
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from .modelopt_prq_prefill import pure_prefill_proven

    if torch.compiler.is_compiling() or not is_forward_context_available():
        return False
    from vllm_bolt36.quant.phase_split import (
        active_mixed_moe_partition,
    )

    proof = active_mixed_moe_partition() or getattr(get_forward_context(), "host_token_partition", None)
    rows = getattr(proof, "logical_rows", None)
    weight = getattr(layer, "b12x_block_weight", None)
    return bool(
        _q8_output_join_capacity(rows) is not None
        and pure_prefill_proven(rows)
        and weight is not None
        and _q8_latent_shape(layer) == (4096, 1024)
        and getattr(layer, "bias", None) is None
        and _q8_output_join_device(weight.values.device)
        and _q8_output_join_topology(layer)
    )


def q8_latent_output_join_owner(
    layer,
    source,
    shared,
    api,
    *,
    bias=None,
    warmup=False,
    out=None,
    prepared_only=False,
    warmup_mask_m=False,
):
    """A separate prepared role shares the canonical Q8 bank, never its own copy."""
    weight = getattr(layer, "b12x_block_weight", None)
    if source.ndim != 2:
        return None
    rows = source.shape[0]
    capacity = _q8_output_join_capacity(rows)
    if (
        torch.compiler.is_compiling()
        or weight is None
        or _q8_latent_shape(layer) != (4096, 1024)
        or not _q8_output_join_topology(layer)
        or capacity is None
        or (warmup and rows != capacity)
        or shared.ndim != 2
        or tuple(source.shape) != (rows, 1024)
        or tuple(shared.shape) != (rows, 4096)
        or source.dtype != torch.bfloat16
        or shared.dtype != torch.bfloat16
        or source.device != shared.device
        or source.device != weight.values.device
        or not source.is_contiguous()
        or not shared.is_contiguous()
        or source.data_ptr() % 16
        or shared.data_ptr() % 16
        or bias is not None
        or getattr(layer, "bias", None) is not None
    ):
        return None
    if out is not None:
        _validate_q8_join_out(layer, source, shared, out)
    from .modelopt_prq_prefill import pure_prefill_proven

    if not warmup and not pure_prefill_proven(rows):
        return None
    if not _q8_output_join_device(source.device):
        return None
    from flashinfer.experimental.bolt.moe.nemotron_h_prefill import (
        plan_q8_latent_output_join,
    )
    from flashinfer.experimental.bolt.preparation.device import detect_device

    capturing = torch.cuda.is_current_stream_capturing()
    identity = getattr(layer, "_b12x_q8_prefill_device", None)
    if identity is None:
        if capturing:
            raise RuntimeError("Q8 joined capture requires an exact eager call")
        identity = detect_device(source.device).identity
        layer._b12x_q8_prefill_device = identity
    query = api.query_from_call(
        source,
        weight,
        activation_mode="a16",
        **({"out": out} if out is not None else {}),
    )
    query = replace(query, num_tokens=capacity, expected_m=None)
    mask_m = warmup_mask_m if warmup else rows % 64 != 0
    owner_key = (query, mask_m)
    owners = getattr(layer, "_b12x_q8_output_join_owners", {})
    owner = owners.get(owner_key)
    if owner is not None:
        owner.validate(weight)
        return owner
    if prepared_only:
        raise RuntimeError("Compiled Q8 join requires a startup-warmed output capacity")
    plan = plan_q8_latent_output_join(
        query,
        device_identity=identity,
        sm_budget=identity.sm_count,
        mask_m=mask_m,
    )
    if plan is None:
        return None
    if capturing:
        raise RuntimeError("Q8 joined capture requires an exact eager call")
    for existing in owners.values():
        existing.validate(weight)
    if len(owners) >= 4 * len(_Q8_OUTPUT_JOIN_CAPABILITY_ROWS):
        raise RuntimeError("Q8 joined query set changed; invalidate graphs and reload")
    owner = _Q8PrefillOwner(plan, weight, source, shared=shared, out=out)
    if not owners:
        layer._b12x_q8_output_join_owners = owners
    owners[owner_key] = owner
    logger.info_once("B12X Q8 latent output join plan, %d-row capacity", capacity)
    return owner


def warm_q8_latent_output_join(layer, api, token_counts, output_dtype):
    """Warm both joined capabilities outside capture; dummy activations are transient."""
    if (
        output_dtype != torch.bfloat16
        or getattr(layer, "b12x_block_weight", None) is None
        or _q8_latent_shape(layer) != (4096, 1024)
        or not _q8_output_join_topology(layer)
    ):
        return
    weight = layer.b12x_block_weight
    if not _q8_output_join_device(weight.values.device):
        return
    logical_limit = min(
        max(token_counts, default=0), _Q8_OUTPUT_JOIN_CAPABILITY_ROWS[-1]
    )
    capacity = _q8_output_join_capacity(logical_limit)
    if capacity is None:
        return
    for rows in _Q8_OUTPUT_JOIN_CAPABILITY_ROWS:
        if rows > capacity:
            continue
        source = torch.zeros(
            (rows, 1024), dtype=output_dtype, device=weight.values.device
        )
        shared = torch.zeros(
            (rows, 4096), dtype=output_dtype, device=weight.values.device
        )
        for mask_m in (False, True):
            owner = q8_latent_output_join_owner(
                layer,
                source,
                shared,
                api,
                warmup=True,
                warmup_mask_m=mask_m,
            )
            if owner is not None:
                owner.run(source, api, shared=shared)
            if getattr(layer, "_b12x_q8_output_join_compiled_capable", False):
                out = torch.empty_like(shared)
                provided = q8_latent_output_join_owner(
                    layer,
                    source,
                    shared,
                    api,
                    warmup=True,
                    out=out,
                    warmup_mask_m=mask_m,
                )
                if provided is not None:
                    provided.run(source, api, shared=shared, out=out)


_Q8_JOIN_SPLITTING_OP = "vllm_bolt36::q8_latent_output_join_out"


def register_q8_latent_output_join(layer):
    """Cold loaded-weight registration, before Dynamo; no owner preparation."""
    from vllm.config import get_current_vllm_config

    weight = getattr(layer, "b12x_block_weight", None)
    if (
        weight is None
        or _q8_latent_shape(layer) != (4096, 1024)
        or getattr(layer, "bias", None) is not None
        or not _q8_output_join_topology(layer)
        or not _q8_output_join_device(weight.values.device)
    ):
        return
    config = get_current_vllm_config()
    compilation = config.compilation_config
    # Match the existing PRQ split-op setup. Never replace None with [] and
    # accidentally suppress the framework's default attention boundaries.
    if compilation.splitting_ops is not None:
        if _Q8_JOIN_SPLITTING_OP not in compilation.splitting_ops:
            compilation.splitting_ops.append(_Q8_JOIN_SPLITTING_OP)
        capable = True
    else:
        capable = getattr(compilation.cudagraph_mode, "name", "NONE") == "NONE"
    context = compilation.static_forward_context
    if context.get(layer.prefix, layer) is not layer:
        raise ValueError("Duplicate Q8 latent output layer prefix")
    context[layer.prefix] = layer
    layer._b12x_q8_output_join_runtime_topology = (config.parallel_config, context)
    layer._b12x_q8_output_join_registration = (id(layer), _weight_identity(weight))
    layer._b12x_q8_output_join_compiled_capable = capable


def _compiled_q8_join_layer(prefix, values, metadata):
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        raise RuntimeError("Compiled Q8 output requires the model forward context")
    layer = get_forward_context().no_compile_layers.get(prefix)
    if (
        layer is None
        or getattr(layer, "_b12x_q8_output_join_compiled_capable", False) is not True
        or not _q8_output_join_topology(layer)
    ):
        raise RuntimeError(
            "Compiled Q8 model role was invalidated or belongs to another model"
        )
    weight = getattr(layer, "b12x_block_weight", None)
    if weight is None or getattr(layer, "_b12x_q8_output_join_registration", None) != (
        id(layer),
        _weight_identity(weight),
    ):
        raise RuntimeError(
            "Compiled Q8 packed bank changed; invalidate graphs and reload"
        )
    # Existing packed tensors are read-only graph inputs, not copied banks or
    # process-local Python ids embedded in persistent compile artifacts.
    for anchor, actual in ((values, weight.values), (metadata, weight.metadata)):
        if (
            anchor.data_ptr() != actual.data_ptr()
            or anchor.device != actual.device
            or anchor.dtype != actual.dtype
            or tuple(anchor.shape) != tuple(actual.shape)
            or tuple(anchor.stride()) != tuple(actual.stride())
        ):
            raise RuntimeError("Compiled Q8 weight anchor belongs to another model")
    return layer


def _validate_q8_join_out(layer, source, shared, out):
    if (
        source.ndim != 2
        or shared.ndim != 2
        or out.ndim != 2
        or source.shape[1] != 1024
        or tuple(shared.shape) != (source.shape[0], 4096)
        or tuple(out.shape) != tuple(shared.shape)
        or any(
            t.dtype != torch.bfloat16
            or t.device != source.device
            or not t.is_contiguous()
            or t.data_ptr() % 16
            for t in (source, shared, out)
        )
    ):
        raise ValueError(
            "Q8 joined output must be aligned contiguous BF16 with exact geometry"
        )
    weight = layer.b12x_block_weight
    if any(
        torch._C._overlaps(out, tensor)
        for tensor in (source, shared, weight.values, weight.metadata)
    ):
        raise ValueError("Q8 joined output must not alias any read-only operand")


def _run_compiled_q8_join(source, shared, out, values, metadata, prefix):
    from vllm_bolt36.quant.warmup import get_b12x_blockscaled

    layer = _compiled_q8_join_layer(prefix, values, metadata)
    _validate_q8_join_out(layer, source, shared, out)
    owner = None
    # If a backend accidentally captures this dispatcher despite splitting,
    # never freeze pure-prefill join selection into a phase-agnostic graph.
    if (
        not torch.cuda.is_current_stream_capturing()
        and _q8_output_join_capacity(source.shape[0]) is not None
        and q8_latent_output_join_enabled(layer)
    ):
        api = get_b12x_blockscaled()
        if api is not None:
            owner = q8_latent_output_join_owner(
                layer,
                source,
                shared,
                api,
                out=out,
                prepared_only=True,
            )
    if owner is not None:
        owner.run(source, api, shared=shared, out=out)
        return
    api = get_b12x_blockscaled()
    if api is None:
        raise RuntimeError("Compiled packed Q8 backend is unavailable")
    # The base plan is phase-invariant. Do not call Linear.apply here: it can
    # reselect a pure-prefill owner while a backend captures this dispatcher.
    value = api.mm(
        source, layer.b12x_block_weight, plan=layer.b12x_block_plan, bias=layer.bias
    )
    torch.add(shared, value, out=out)


@torch.library.custom_op("vllm_bolt36::q8_latent_output_join_out", mutates_args=("out",))
def _q8_latent_output_join_out(
    source: torch.Tensor,
    shared: torch.Tensor,
    out: torch.Tensor,
    values: torch.Tensor,
    metadata: torch.Tensor,
    prefix: str,
) -> None:
    _run_compiled_q8_join(source, shared, out, values, metadata, prefix)


@_q8_latent_output_join_out.register_fake
def _q8_latent_output_join_out_fake(source, shared, out, values, metadata, prefix):
    return None
