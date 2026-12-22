# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GB10 prepared prefill of original NVFP4 shared-expert projections.

Ordinary 48-SM pure prefill uses the SDK A4 quantizer with unit activation
scale for Up (N5376/K4096) and Down (N4096/K5376) at core prefill rows.
Middle Down consumes the unchanged plain BF16 postactivation boundary; its
transformed ReLU2 selector retains its separately qualified endpoint scope.
Canonical B/SFB/weight scale are borrowed unchanged; only a four-byte unit
scalar and one per-device A4 activation packet arena are retained, never
expanded weights. The cold HF flag _b12x_native_shared_prefill_a4=False keeps
the A16 recipe. Model reload invalidates graphs before teardown.
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import prod
from weakref import ref

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def _tensor_identity(value):
    try:
        version = value._version
    except RuntimeError:  # Immutable inference tensors have no version counter.
        version = None
    return (
        id(value),
        value.data_ptr(),
        tuple(value.shape),
        tuple(value.stride()),
        value.dtype,
        value.device,
        version,
    )


def _weight_identity(weight):
    return (
        id(weight),
        weight.global_scale_kind,
        *(
            _tensor_identity(getattr(weight, name))
            for name in ("values", "scale_mma", "global_scale")
        ),
    )


# One A4 activation packet arena per device, borrowed by every native shared
# A4 owner (Up, Down and ReLU2 Down). All shared-expert calls
# run in order on one stream (main, or the single aux stream joined by events
# each layer), and a packet is dead once its mm returns. Warm-up grows the arena
# to the largest owner; growth after a graph captured it would leave a stale
# pointer in that graph, so it is refused. The arena and its captured flag live
# for the process (reload keeps them).
_A4_ARENAS: dict = {}  # device -> [arena, captured]


def _a4_arena(device, nbytes):
    capturing = torch.cuda.is_current_stream_capturing()
    entry = _A4_ARENAS.get(device)
    if entry is None or entry[0].numel() < nbytes:
        if capturing or (entry is not None and entry[1]):
            raise RuntimeError(
                "native shared A4 arena must reach its size before graph capture"
            )
        entry = _A4_ARENAS[device] = [
            torch.empty(nbytes, dtype=torch.uint8, device=device),
            False,
        ]
    entry[1] = entry[1] or capturing
    return entry[0]


class _SharedPrefillOwner:
    def __init__(
        self, plan, weight, source, *, activation_scale=None, workspace_owner=None
    ):
        from flashinfer.experimental.bolt.preparation import PreparationSession, PreparedCall

        self.plan, self.weight = plan, weight
        self.identity = _weight_identity(weight)
        self.activation_scale = activation_scale
        self.workspace_owner = workspace_owner
        self.required = 0  # A4 packet bytes, set by preparation
        self.closed = False
        if workspace_owner is not None:
            workspace_owner.validate(weight, activation_scale=activation_scale)
            self.workspace_owner_identity = (
                id(workspace_owner),
                id(workspace_owner.plan),
                id(workspace_owner.plan.prepared),
            )
        self.activation_identity = (
            None if activation_scale is None else _tensor_identity(activation_scale)
        )
        self.captured = False
        self.session = PreparationSession(
            device=source.device, autotune=False, compile_workers=0
        )

        # The eager primer borrows the current source only for preparation.
        # Neither the published owners nor this object retain source/output.
        def primer(state):
            options = (
                {}
                if activation_scale is None
                else {"activation_scale": activation_scale}
            )
            if activation_scale is not None:
                self.required = state.required_workspace
                options["workspace"] = _a4_arena(source.device, self.required)
            if activation_scale is not None and plan.query.output_mode == "provided":
                # Cold primer only: do not retain source/output in call.owners.
                options["out"] = torch.empty(
                    (source.shape[0], weight.out_features),
                    dtype=source.dtype,
                    device=source.device,
                )
            return PreparedCall(
                run=lambda: state.run(
                    source,
                    weight.values,
                    weight.scale_mma,
                    weight.global_scale,
                    **options,
                ),
                owners=(weight, state)
                + (() if activation_scale is None else (activation_scale,)),
            )

        try:
            self.session.prepare(
                (plan.request(name="native_shared_prefill", prepare_call=primer),)
            )
        except BaseException:
            self.session.close()
            raise

    def validate(self, weight, *, activation_scale=None):
        if self.closed:
            raise RuntimeError(
                "native shared owner closed; invalidate dependent graphs"
            )
        if self.identity != _weight_identity(weight):
            raise RuntimeError(
                "native shared weights changed; reload and invalidate graphs"
            )
        if activation_scale is not self.activation_scale or (
            activation_scale is not None
            and self.activation_identity != _tensor_identity(activation_scale)
        ):
            raise RuntimeError("native shared activation multiplier changed; reload")
        if self.workspace_owner is not None:
            parent = self.workspace_owner
            if (
                id(parent),
                id(parent.plan),
                id(parent.plan.prepared),
            ) != self.workspace_owner_identity:
                raise RuntimeError(
                    "native ReLU2 packet owner changed; invalidate graphs"
                )
            parent.validate(weight, activation_scale=activation_scale)

    def run(self, source, api):
        self.validate(self.weight, activation_scale=self.activation_scale)
        workspace = (
            None
            if self.activation_scale is None
            else _a4_arena(source.device, self.required)
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            self.captured = True
        with self.session.capture() if capturing else nullcontext():
            if (
                self.activation_scale is not None
                and self.plan.query.output_mode == "provided"
            ):
                from vllm.model_executor.layers.quantization.utils import (
                    prq_caller_outputs,
                )

                output = prq_caller_outputs.shared_output(self.weight, source)
                if output is None:
                    output = torch.empty(
                        (*source.shape[:-1], self.weight.out_features),
                        dtype=source.dtype,
                        device=source.device,
                    )
                return api.mm(
                    source,
                    self.weight,
                    out=output,
                    plan=self.plan,
                    workspace=workspace,
                    activation_global_scale=self.activation_scale,
                    required_mode="quantized",
                )
            if self.activation_scale is not None:
                return api.mm(
                    source,
                    self.weight,
                    plan=self.plan,
                    workspace=workspace,
                    activation_global_scale=self.activation_scale,
                    required_mode="quantized",
                )
            return api.mm(source, self.weight, plan=self.plan, required_mode="a16")

    def close(self):
        self.closed = True
        self.session.close()


def close_shared_prefill(layer):
    """Explicit model reload/teardown boundary; caller invalidates graphs first."""
    vars(layer).pop("_b12x_shared_packet_pairs", None)
    owners = vars(layer).pop("_b12x_shared_prefill_owners", {})
    for owner in reversed(tuple(owners.values())):
        owner.close()
    vars(layer).pop("_b12x_shared_prefill_device", None)
    vars(layer).pop("_b12x_shared_prefill_activation_scale", None)
    vars(layer).pop("_b12x_shared_relu2_activation", None)


def _relu2_static_eligible(layer, source):
    weight = getattr(layer, "b12x_nvfp4_packed_weight", None)
    return (
        not torch.compiler.is_compiling()
        and getattr(layer, "_prq_relu2_down_prefill", False) is True
        and getattr(layer, "tp_size", None) == 1
        and getattr(layer, "bias", None) is None
        and getattr(layer, "b12x_native_shared_prefill_a4", True) is True
        and getattr(layer, "b12x_nvfp4_a16_max_tokens", None) is None
        and ".shared_experts." in getattr(layer, "prefix", "")
        and layer.prefix.endswith(".down_proj")
        and weight is not None
        and (weight.out_features, weight.in_features, weight.padded_in_features)
        == (4096, 5376, 5376)
        and weight.global_scale_kind == "multiplier"
        and source.ndim >= 2
        and source.shape[-1] == 5376
        and source.numel() // 5376 in (1024, 8192)
        and source.numel() // 5376 <= layer.b12x_nvfp4_plan_query.num_tokens
        and source.dtype == torch.bfloat16
        and source.device == weight.values.device
        and source.is_contiguous()
        and source.data_ptr() % 16 == 0
    )


# FlashInfer applies the BF16 boundary before the existing unit-A4 quantizer.
# CUDA maps NaN to zero, while torch.relu propagates NaN.
_RELU2_TRANSFORMS = ("relu2_cuda_then_bf16_v1", "relu2_native_then_bf16_v1")


def select_shared_relu2_input_transform(layer, source, act_fn):
    if not _relu2_static_eligible(layer, source):
        return None
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        ordinary_prefill_device,
        pure_prefill_proven,
    )

    rows = source.numel() // 5376
    if not pure_prefill_proven(rows) or not ordinary_prefill_device(source.device):
        return None
    return _shared_relu2_transform(layer, act_fn)


def _shared_relu2_transform(layer, act_fn):
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    if type(act_fn) is not ReLUSquaredActivation:
        return None
    current = act_fn._forward_method
    previous = getattr(layer, "_b12x_shared_relu2_activation", None)
    if previous is not None:
        if previous[0] is not act_fn or previous[1] is not current:
            raise RuntimeError(
                "native ReLU2 activation dispatch changed; invalidate graphs"
            )
        return previous[2]
    # CustomOp.dispatch_forward may compile forward_native when Inductor
    # disables the CUDA custom op. Only accept the actual Dynamo wrapper
    # around this activation's bound method. functools.wraps also copies
    # Dynamo attributes, but its wrapper has a different object identity.
    target = current
    if getattr(current, "_torchdynamo_wrapper_id", None) == id(current):
        target = getattr(current, "_torchdynamo_orig_callable", None)
    if getattr(target, "__self__", None) is not act_fn:
        return None
    function = getattr(target, "__func__", None)
    if function is ReLUSquaredActivation.forward_cuda:
        transform = "relu2_cuda_then_bf16_v1"
    elif function is ReLUSquaredActivation.forward_native:
        transform = "relu2_native_then_bf16_v1"
    else:
        return None
    layer._b12x_shared_relu2_activation = (act_fn, current, transform)
    return transform


def apply_shared_relu2(layer, source, api, *, input_transform):
    previous = getattr(layer, "_b12x_shared_relu2_activation", None)
    if (
        type(input_transform) is not str
        or input_transform not in _RELU2_TRANSFORMS
        or previous is None
        or select_shared_relu2_input_transform(layer, source, previous[0])
        != input_transform
    ):
        raise ValueError("native ReLU2 execution requires its exact current selector")
    flat = source.reshape(-1, source.shape[-1])
    # This internal resolve is followed immediately by run(), which validates
    # both the child and its borrowed parent before any execution/write.
    owner = shared_prefill_owner(
        layer, flat, api, input_transform=input_transform, _validate_on_lookup=False
    )
    if owner is None:
        raise RuntimeError("selected native ReLU2 role became unavailable")
    return owner.run(flat, api).view(*source.shape[:-1], 4096)


def _native_shared_prefill_rows(layer, weight):
    if (
        getattr(layer, "b12x_native_shared_prefill_a4", True) is True
        and (weight.out_features, weight.in_features)
        in ((5376, 4096), (4096, 5376))
    ):
        return (1024, 2048, 4096, 8192)
    return (1024, 8192)


def shared_prefill_owner(
    layer,
    source,
    api,
    *,
    warmup=False,
    input_transform="identity",
    _validate_on_lookup=True,
    _live_capacity=None,
):
    """Return a normal prepared owner for an eligible native prefill call
    (`warmup`: the declared warm-up call, which has no phase proof)."""
    if type(_validate_on_lookup) is not bool:
        raise TypeError("internal lookup validation option must be bool")
    if type(input_transform) is not str or input_transform not in (
        "identity",
        *_RELU2_TRANSFORMS,
    ):
        raise ValueError("unsupported native shared input transform")
    transformed = input_transform != "identity"
    if transformed and not _relu2_static_eligible(layer, source):
        return None
    if torch.compiler.is_compiling():
        return None
    weight = layer.b12x_nvfp4_packed_weight
    rows = source.shape[0]
    anchors = _native_shared_prefill_rows(layer, weight)
    a4 = getattr(layer, "b12x_native_shared_prefill_a4", True)
    if _live_capacity is not None and (
        not warmup or type(_live_capacity) is not int or _live_capacity != rows or rows not in anchors
    ):
        raise ValueError("native Shared live capacity warmup requires an exact core span")
    if _live_capacity is None and rows not in anchors:
        if a4 is not True or transformed or type(rows) is not int or rows <= 128:
            return None
        _live_capacity = next((n for n in anchors if rows < n), None)
        if _live_capacity is None:
            return None
    if _live_capacity is not None and (a4 is not True or transformed):
        return None
    if (
        ".shared_experts." not in getattr(layer, "prefix", "")
        or weight.global_scale_kind != "multiplier"
        or (weight.out_features, weight.in_features) not in ((5376, 4096), (4096, 5376))
        or weight.padded_in_features != weight.in_features
    ):
        return None
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import (
        ordinary_prefill_device,
        pure_prefill_proven,
    )

    if not warmup and not pure_prefill_proven(source.shape[0]):
        return None
    if not ordinary_prefill_device(source.device):
        return None
    from flashinfer.experimental.bolt.moe.nemotron_h_prefill import plan_native_shared_prefill
    from flashinfer.experimental.bolt.preparation.device import detect_device

    capturing = torch.cuda.is_current_stream_capturing()
    identity = getattr(layer, "_b12x_shared_prefill_device", None)
    if identity is None:
        if capturing:
            raise RuntimeError("native shared prefill requires eager preparation")
        identity = detect_device(source.device).identity
        layer._b12x_shared_prefill_device = identity
    activation_scale = None
    if a4:
        activation_scale = getattr(layer, "_b12x_shared_prefill_activation_scale", None)
        if activation_scale is None:
            if capturing:
                raise RuntimeError("native shared prefill requires eager preparation")
            activation_scale = torch.ones(1, dtype=torch.float32, device=source.device)
            layer._b12x_shared_prefill_activation_scale = activation_scale
        query = api.query_from_call(
            source,
            weight,
            activation_mode="quantized",
            activation_global_scale=activation_scale,
            # Admit the qualified Down raster before owner lookup/preparation.
            # Qualified8K Up also needs exact M before raster selection. Other
            # Up rows retain their capacity Plan; resource/phase guards above
            # apply equally to eager calls and the declared startup warm-up.
            **(
                {"expected_m": source.shape[0]}
                if (weight.out_features, weight.in_features) == (4096, 5376)
                or (
                    (weight.out_features, weight.in_features) == (5376, 4096)
                    and source.shape[0] == 8192
                )
                else {}
            ),
        )
        if (weight.out_features, weight.in_features) == (4096, 5376) or (
            (weight.out_features, weight.in_features) == (5376, 4096)
            and source.shape[0] == 8192
        ):
            query = replace(query, output_mode="provided")
        query = replace(query, workspace_form="provided")
        if _live_capacity is not None:
            query = replace(
                query, num_tokens=_live_capacity, expected_m=None,
                output_mode="provided" if (weight.out_features, weight.in_features) == (4096, 5376) else "functional",
            )
    else:
        query = api.query_from_call(source, weight, activation_mode="a16")
    workspace_owner = None
    if transformed:
        # The ordinary owner is prepared first; both borrow the device arena.
        workspace_owner = shared_prefill_owner(
            layer,
            source,
            api,
            warmup=warmup,
            _validate_on_lookup=_validate_on_lookup,
        )
        if workspace_owner is None:
            return None
        query = replace(query, workspace_nbytes=workspace_owner.required)
    key = (query, input_transform) if transformed else query
    owners = getattr(layer, "_b12x_shared_prefill_owners", None)
    if owners is not None and key in owners:
        owner = owners[key]
        if _validate_on_lookup:
            owner.validate(weight, activation_scale=activation_scale)
        elif (
            owner.weight is not weight or owner.activation_scale is not activation_scale
        ):
            raise RuntimeError(
                "native shared cached weight/activation owner changed; reload"
            )
        if transformed and owner.workspace_owner is not workspace_owner:
            raise RuntimeError(
                "native ReLU2 cache borrowed a foreign normal packet owner"
            )
        return owner
    if capturing:
        raise RuntimeError("native shared prefill capture requires an exact eager call")
    plan = (
        api.plan(
            query, **({"_input_transform": input_transform} if transformed else {})
        )
        if a4
        else plan_native_shared_prefill(query, device_identity=identity)
    )
    if plan is None:
        return None
    owner = (
        _SharedPrefillOwner(
            plan,
            weight,
            source,
            activation_scale=activation_scale,
            workspace_owner=workspace_owner,
        )
        if a4
        else _SharedPrefillOwner(plan, weight, source)
    )
    logger.info_once(
        "B12X native shared prefill plan for %dx%d, %d rows, %s activations",
        weight.out_features,
        weight.in_features,
        source.shape[0],
        "A4" if a4 else "A16",
    )
    if owners is None:
        owners = layer._b12x_shared_prefill_owners = {}
    owners[key] = owner
    return owner


def warm_shared_prefill(layer, api, capacity):
    """Prepare and run the eligible native shared owners within
    `capacity` before serving, so that a first prefill does not prepare them."""
    if ".shared_experts." not in getattr(layer, "prefix", ""):
        return
    weight = layer.b12x_nvfp4_packed_weight
    for rows in _native_shared_prefill_rows(layer, weight):
        if rows > capacity:
            continue
        source = torch.zeros(
            (rows, weight.in_features),
            dtype=torch.bfloat16,
            device=weight.values.device,
        )
        owner = shared_prefill_owner(layer, source, api, warmup=True)
        if owner is not None:
            owner.run(source, api)
        if getattr(layer, "b12x_native_shared_prefill_a4", True) is True:
            live = shared_prefill_owner(layer, source, api, warmup=True, _live_capacity=rows)
            if live is not None and live is not owner:
                live.run(source, api)
        if _relu2_static_eligible(layer, source):
            # Startup sees the projection without the parent MLP's act_fn.
            # Both programs use the same per-device activation arena.
            for transform in _RELU2_TRANSFORMS:
                transformed = shared_prefill_owner(
                    layer, source, api, warmup=True, input_transform=transform
                )
                if transformed is not None:
                    transformed.run(source, api)


def bind_native_shared_packet(layer, up_proj):
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.quantization.modelopt_prq import (
        ModelOptPrqLinearMethod, PRQ2, PRQ3,
    )

    up_method = getattr(up_proj, "quant_method", None)
    if (
        not getattr(layer, "prefix", "").endswith(".shared_experts.down_proj")
        or type(up_method) is not ModelOptPrqLinearMethod
        or (up_method.codec, up_method.group_size) not in ((PRQ3, 128), (PRQ3, 16), (PRQ2, 16))
        or (up_method.codec == PRQ2 and (
            getattr(up_proj, "input_size", None), getattr(up_proj, "output_size", None),
            getattr(layer, "input_size", None), getattr(layer, "output_size", None),
        ) != (4096, 5376, 5376, 4096))
        or not up_method.prefix.endswith(".shared_experts.up_proj")
        or getattr(layer, "tp_size", None) != 1 or getattr(up_proj, "tp_size", None) != 1
        or getattr(layer, "bias", None) is not None or getattr(up_proj, "bias", None) is not None
        or not getattr(layer, "_prq_relu2_down_prefill", False)
        or get_current_vllm_config().parallel_config.use_ubatching
    ):
        return False
    layer._b12x_shared_packet_up_proj = ref(up_proj)
    return True


@dataclass(frozen=True)
class _NativeDownSharedPacket:
    up: object
    up_plan: object
    up_weight: object
    up_scale: torch.Tensor
    down: _SharedPrefillOwner
    packet: object

    def worker_specs(self):
        up, _, logical = self.packet.workspace_specs
        return up, logical

    def current(self, layer, up, rows):
        down = self.down
        plain = rows in (2048, 4096)
        key = down.plan.query if plain else (down.plan.query, _RELU2_TRANSFORMS[0])
        return (
            up is self.up and up.plans[False] is self.up_plan
            and up.packed is self.up_weight and up.activation_scale is self.up_scale
            and self.up_plan.prepared is not None and not self.up_plan.prepared.closed
            and self.up_plan.prepared.state.resolve_rows(rows) is self.packet.up
            and down is layer._b12x_shared_prefill_owners.get(key)
            and (down.workspace_owner is None) == plain
            and not down.closed and down.plan.prepared is not None and not down.plan.prepared.closed
            and down.plan.prepared.state is self.packet.down
            and down.weight is layer.b12x_nvfp4_packed_weight
            and down.activation_scale is layer._b12x_shared_prefill_activation_scale
        )

    def run(self, source, out, up_work, logical, capturing, *, norm_up_input=None):
        down = self.down
        down.validate(down.weight, activation_scale=down.activation_scale)
        arena = _A4_ARENAS.get(source.device)
        if arena is None or arena[0].numel() < down.required:
            raise RuntimeError("native Shared packet lost its original Down arena")
        down_work = _a4_arena(source.device, down.required)
        if down_work is not arena[0]:
            raise RuntimeError("native Shared packet arena changed during selection")
        workspace = (up_work, down_work[:down.required], logical)
        with down.session.capture() if capturing else nullcontext():
            output = self.packet.run_native_down(
                source, self.up_weight, down.weight, self.up_scale, down.activation_scale, out, workspace,
                norm_up_input=norm_up_input,
            )
        if capturing:
            down.captured = True
        else:
            self.up._remember_prefill_capture(self.packet.rows, up_work)
        return output


def warm_native_shared_packets(layer, capacity, *, refresh=False):
    binding = getattr(layer, "_b12x_shared_packet_up_proj", None)
    activation = getattr(layer, "_b12x_shared_packet_activation", None)
    if binding is None or activation is None:
        return
    from flashinfer.experimental.bolt.gemm.blockscaled import _preparation
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import ordinary_prefill_device
    from vllm.v1.worker.workspace import current_workspace_manager

    factory = getattr(_preparation, "_prepare_native_down_shared_packet", None)
    if factory is None:
        return
    up_proj, act_fn = binding(), activation()
    if up_proj is None or act_fn is None or _shared_relu2_transform(layer, act_fn) != _RELU2_TRANSFORMS[0]:
        return
    up = getattr(getattr(up_proj, "quant_method", None), "runtime", None)
    owners = getattr(layer, "_b12x_shared_prefill_owners", None)
    if (
        not owners or up is None or not up.shared_prefill_capture
        or up.packed.codec not in ("prq3", "prq3_g16", "prq2_g16")
        or up.packed.prq_sf_domain != "raw_signed" or up.packed.w2s_alpha is not None
        or (up.k, up.outputs) != (4096, 5376) or not up._relu2_stream_ok()
        or not ordinary_prefill_device(up.device)
    ):
        return
    manager = current_workspace_manager()
    if refresh:
        for rows, pair in getattr(layer, "_b12x_shared_packet_pairs", {}).items():
            if not pair.current(layer, up, rows):
                raise RuntimeError("native Shared packet owner changed during warmup")
            pair.down.validate(pair.down.weight, activation_scale=pair.down.activation_scale)
            up_work, _ = manager.get_simultaneous(*pair.worker_specs())
            up._remember_prefill_capture(rows, up_work)
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare the native Shared packet before capture")
    pairs = {}
    for key, down in owners.items():
        query, transform = key if isinstance(key, tuple) else (key, None)
        rows = query.num_tokens
        if rows > min(up.capacity, capacity) or down.weight.values.device != up.device:
            continue
        if up.packed.codec == "prq2_g16" and rows not in (1024, 2048, 4096, 8192):
            continue
        if rows in (2048, 4096):
            if (
                (up.packed.codec == "prq3" and up.capacity != 8192)
                or transform is not None or down.workspace_owner is not None
            ):
                continue
        elif rows not in (1024, 8192) or transform != _RELU2_TRANSFORMS[0] or down.workspace_owner is None:
            continue
        source = torch.zeros((rows, 4096), dtype=torch.bfloat16, device=up.device)
        up._run(source, None, False)
        plan = up.plans[False]
        pair = factory(plan, down.plan, rows)
        if pair is None:
            continue
        selected = _NativeDownSharedPacket(up, plan, up.packed, up.activation_scale, down, pair)
        up_work, logical = manager.get_simultaneous(*selected.worker_specs())
        selected.run(source, source.new_empty((rows, 4096)), up_work, logical, False)
        pairs[rows] = selected
    if pairs:
        layer._b12x_shared_packet_pairs = pairs


def validate_native_shared_packets(layer):
    peer = layer._b12x_shared_packet_up_proj()
    for rows, pair in getattr(layer, "_b12x_shared_packet_pairs", {}).items():
        current = getattr(getattr(peer, "quant_method", None), "runtime", None)
        if not pair.current(layer, current, rows):
            raise RuntimeError("native Shared packet owner became stale after warmup")
        pair.up._prefill_capture_workspace(rows)
        pair.down.validate(pair.down.weight, activation_scale=pair.down.activation_scale)


@dataclass(slots=True)
class _NativeNormUpLease:
    layer: object
    pair: _NativeDownSharedPacket
    manager: object
    slot: int
    base: torch.Tensor
    up_work: torch.Tensor
    logical: torch.Tensor
    input: object

    def workspace(self, layer, pair, source, manager, slot, base):
        if (
            self.input.consumed or self.layer is not layer or self.pair is not pair
            or self.manager is not manager or self.slot != slot or self.base is not base
            or self.input.source_layout(source) != self.input.source_key
            or int(torch.cuda.current_stream(source.device).cuda_stream) != self.input.stream
        ):
            raise RuntimeError("calibrated norm Up lost its exact current native lease")
        return self.up_work, self.logical


_NORM_UP_LEASE = ContextVar("b12x_native_norm_up_lease", default=None)


def prepare_native_norm_up(layer, up_proj, source, act_fn):
    """Reserve only the already prepared Up worker slices, before any fused write."""
    if source.ndim != 2 or source.shape[1] != 4096 or source.shape[0] not in (1024, 2048, 4096, 8192):
        return None
    pair = getattr(layer, "_b12x_shared_packet_pairs", {}).get(source.shape[0])
    if pair is None:
        return None
    codec = pair.up_weight.codec
    if codec == "prq3_g16":
        query = pair.packet.up.query
        rows = source.shape[0]
        if (
            query.recipe != codec or rows not in (1024, 8192) or query.num_tokens != 8192
            or query.expected_m not in (None, rows)
        ):
            return None
    elif codec != "prq2_g16":
        return None
    ready = _native_shared_packet_lease(layer, up_proj, source, act_fn)
    if ready is None:
        return None
    selected, manager, slot, base, up_work, logical, _ = ready
    if selected is not pair:
        return None
    stream = int(torch.cuda.current_stream(source.device).cuda_stream)
    input_packet = pair.packet.prepare_norm_up_input(source, pair.up_weight, pair.up_scale, up_work, stream)
    return _NativeNormUpLease(layer, pair, manager, slot, base, up_work, logical, input_packet)


@contextmanager
def native_norm_up_scope(lease):
    # Only the one opaque model op may publish and consume within this scope.
    if _NORM_UP_LEASE.get() is not None or lease.input.consumed:
        raise RuntimeError("overlapping calibrated norm Shared Up scope")
    scope = _NORM_UP_LEASE.set(lease)
    try:
        yield
        if not lease.input.consumed:
            raise RuntimeError("calibrated norm input reached no native Shared Up consumer")
    finally:
        _NORM_UP_LEASE.reset(scope)


def received_norm_up_packet(layer, source, up_work, ready):
    """Consume a norm packet from the original same-stream worker view."""
    if ready.device.type != "cpu" or ready.dtype != torch.bool or ready.ndim != 0:
        raise ValueError("calibrated norm packet readiness must be a CPU scalar")
    if not bool(ready):
        return nullcontext()
    if source is None or up_work is None:
        raise ValueError("calibrated norm packet is missing its exact source or worker view")
    reference = getattr(layer, "_b12x_calibrated_norm_decoder", None)
    decoder = reference() if reference is not None else None
    if decoder is None or decoder.mixer.experts is not layer:
        raise RuntimeError("calibrated norm packet has no current decoder owner")
    shared = decoder.mixer.shared_experts
    lease = prepare_native_norm_up(shared.down_proj, shared.up_proj, source, shared.act_fn)
    if lease is None:
        # Stock BF16 norm arithmetic is unchanged. The ordinary quantizer
        # can regenerate the input if the prepared owner no longer qualifies.
        return nullcontext()
    if (
        up_work.shape != lease.up_work.shape or up_work.stride() != lease.up_work.stride()
        or up_work.dtype != lease.up_work.dtype or up_work.device != lease.up_work.device
        or up_work.data_ptr() != lease.up_work.data_ptr()
    ):
        raise ValueError("calibrated norm packet differs from the current worker view")
    return native_norm_up_scope(lease)


def _native_shared_packet_lease(layer, up_proj, source, act_fn, *, norm_lease=None):
    if source.ndim != 2 or source.shape[1] != 4096:
        return None
    rows = source.shape[0]
    pair = getattr(layer, "_b12x_shared_packet_pairs", {}).get(rows)
    if pair is None:
        return None
    from flashinfer.experimental.bolt._lib.compile_plan import _RESIDENT_PROGRAMS, program_keys
    from vllm.model_executor.layers.quantization.modelopt_prq import _on_shared_experts_stream
    from vllm.model_executor.layers.quantization.modelopt_prq_prefill import pure_prefill_proven
    from vllm.v1.worker.workspace import (
        _VIEW_ALIGNMENT, current_workspace_manager, is_workspace_manager_initialized,
    )

    if (
        layer._b12x_shared_packet_up_proj() is not up_proj
        or layer._b12x_shared_packet_activation() is not act_fn or not is_workspace_manager_initialized()
        or not pure_prefill_proven(rows) or _on_shared_experts_stream()
        or source.dtype != torch.bfloat16
        or source.device != pair.up.device or not source.is_contiguous() or source.data_ptr() % 16
        or not pair.up._relu2_stream_ok()
        or not pair.current(layer, getattr(getattr(up_proj, "quant_method", None), "runtime", None), rows)
    ):
        return None
    manager = current_workspace_manager()
    slot = manager._get_workspace_id()
    work = manager._current_workspaces[slot]
    retained = manager._retained[slot]
    specs = pair.worker_specs()
    required = sum((prod(shape) * dtype.itemsize + _VIEW_ALIGNMENT - 1) // _VIEW_ALIGNMENT * _VIEW_ALIGNMENT
                   for shape, dtype in specs)
    arena = _A4_ARENAS.get(source.device)
    if (
        work is None or work.numel() < required or (retained is not None and retained[1] < required)
        or arena is None or arena[0].numel() < pair.down.required
    ):
        return None
    if norm_lease is None:
        up_work, logical = manager.get_simultaneous(*specs)
    else:
        up_work, logical = norm_lease.workspace(layer, pair, source, manager, slot, work)
    if manager._current_workspaces[slot] is not work or not manager.owns_current_storage((up_work, logical)):
        raise RuntimeError("native Shared packet worker arena changed")
    if rows in (2048, 4096):
        if (
            _shared_relu2_transform(layer, act_fn) != _RELU2_TRANSFORMS[0]
            or select_shared_relu2_input_transform(layer, logical, act_fn) is not None
        ):
            return None
    elif select_shared_relu2_input_transform(layer, logical, act_fn) != _RELU2_TRANSFORMS[0]:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        key, = program_keys(pair.packet.producer)
        if key not in _RESIDENT_PROGRAMS or not pair.up._prefill_capture_selected(rows):
            return None
        pair.up._prefill_capture_workspace(rows)
    return pair, manager, slot, work, up_work, logical, capturing

def try_native_shared_packet(layer, up_proj, source, act_fn):
    from vllm.model_executor.layers.quantization.utils import prq_caller_outputs

    early = _NORM_UP_LEASE.get()
    if early is not None and early.layer is not layer:
        early = None
    ready = _native_shared_packet_lease(layer, up_proj, source, act_fn, norm_lease=early)
    if ready is None:
        if early is not None:
            raise RuntimeError("calibrated norm Up admission was lost before consumption")
        return None
    pair, _, _, _, up_work, logical, capturing = ready
    output = prq_caller_outputs.shared_output(pair.down.weight, logical)
    if output is None:
        output = source.new_empty((source.shape[0], 4096))
    return pair.run(source, output, up_work, logical, capturing,
                    norm_up_input=early.input if early is not None else None)
