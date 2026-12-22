# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install one model-local mixed A16 decode dispatcher after weight processing."""

import os
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from inspect import signature
from types import MappingProxyType

import torch

from vllm.utils.torch_utils import direct_register_custom_op

from .gate_tactics import Fp32GateDot
from .latent_tactics import LatentTactics
from .measured_bolt_decode_policy import measured_policy
from .measured_m8_bolt_decode_policy import measured_m8_tactic
from .mixed_decode_dispatch import (
    DecodeRoles,
    MixedDecodeDispatch,
    MixedDecodeTactic,
    SharedOrder,
)
from .mixed_decode_full import reserve_routed_workspace


def mixed_decode_enabled() -> bool:
    return os.getenv("VLLM_B12X_BOLT_MIXED_DECODE", "1") == "1"


def _mixed_decode_moe(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    """The MoE block of one decoder layer on its normalized input: the
    dispatcher, else the ordinary mixer.

    Opaque to torch.compile, so the dispatcher runs eagerly (and is captured
    in FULL decode graphs). A declined call runs the mixer, not the PRQ
    `bolt_decode` hook; that hook has tactics only in eager mode (mode 0).
    """
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    output = layer._mixed_bolt_decode(layer, hidden_states)
    if output is None and getattr(layer, "_b12x_prompt_a16", False):
        output = layer._mixed_bolt_decode.run_prompt_a16(layer, hidden_states)
    return layer.mixer(hidden_states) if output is None else output


def _mixed_decode_moe_fake(
    hidden_states: torch.Tensor, layer_name: str
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="nemotron_h_mixed_decode_moe",
    op_func=_mixed_decode_moe,
    mutates_args=[],
    fake_impl=_mixed_decode_moe_fake,
)


def _shared_format(projection):
    runtime = getattr(projection.quant_method, "runtime", None)
    if runtime is not None:
        return runtime.packed.codec
    native = getattr(projection, "b12x_nvfp4_plan_query", None)
    if native is not None:
        return (native.recipe, native.activation_mode)
    weight = getattr(projection, "weight", None)
    return "bf16" if weight is not None and weight.dtype is torch.bfloat16 else None


def _format_key(mixer, runtime):
    weight_plan = runtime.decode_experts.plan
    source = weight_plan.source
    geometry = weight_plan.geometry
    shared = mixer.shared_experts
    return (
        geometry.num_experts,
        geometry.intermediate_size,
        source.prq_codec,
        source.prq2_group_size,
        source.prq2_group_size,  # FC2 group: always the FC1 group
        weight_plan.prepared_format.packing.value,
        _shared_format(shared.up_proj),
        _shared_format(shared.down_proj),
    )


@cache
def _routed_grid_supported() -> bool:
    # The older public wrapper accepts **kwargs too, but its prepared state
    # does not accept this option. Check the actual bind implementation.
    try:
        from flashinfer.experimental.bolt.moe.fused_moe._preparation import (
            _FusedMoeState,
        )
    except ImportError:
        return False
    return "routed_grid_size" in signature(_FusedMoeState.bind).parameters


@cache
def _paired_prq1_m8_supported() -> bool:
    try:
        from flashinfer.experimental.bolt.moe.fused_moe import _preparation
    except ImportError:
        return False
    return bool(getattr(_preparation, "_PRQ1_PAIRED_M8_N16", False))


@cache
def _g32_grid_supported() -> bool:
    if not _routed_grid_supported():
        return False
    try:
        from flashinfer.experimental.bolt.moe._shared.kernels.w4a16._l23_grid import (
            is_g32_grid_request,
        )
    except ImportError:
        return False
    return callable(is_g32_grid_request)


@cache
def _l39_grid_supported() -> bool:
    if (
        not _routed_grid_supported()
        or os.getenv("BOLT_EXPERIMENT_L39_TYPED_GRID64") != "1"
    ):
        return False
    try:
        from flashinfer.experimental.bolt.moe.fused_moe._preparation import (
            _W4A16PrimaryLaunches,
        )
    except ImportError:
        return False
    return hasattr(_W4A16PrimaryLaunches, "packed_l39_grid64")


# Tile overrides measured on loaded paired PRQ1 A16 layers.
_NVFP4_A16 = ("nvfp4", "a16")
_PAIRED_PRQ1_SHARED_UP = {
    (40, 256, 1280, "prq3_g16", "prq2_g16"): (8, 64, 256),
    (40, 256, 1536, _NVFP4_A16, "prq3"): (16, 64, 128),
    (40, 256, 2048, "prq3", "prq3_g16"): (8, 64, 256),
    (40, 256, 2048, "prq2_g16", _NVFP4_A16): (8, 64, 256),
    (40, 256, 2048, _NVFP4_A16, "prq2_g16"): (16, 64, 128),
    (40, 256, 2048, _NVFP4_A16, "prq3"): (16, 64, 128),
    (40, 256, 2048, _NVFP4_A16, _NVFP4_A16): (16, 64, 128),
    (40, 384, 2048, _NVFP4_A16, _NVFP4_A16): (16, 64, 128),
    (48, 256, 1536, _NVFP4_A16, "prq3"): (16, 64, 128),
    (48, 256, 2048, "prq2_g16", _NVFP4_A16): (8, 64, 256),
    (48, 256, 2048, _NVFP4_A16, "prq2_g16"): (16, 128, 256),
    (48, 256, 2048, _NVFP4_A16, "prq3"): (16, 64, 128),
    (48, 256, 2048, _NVFP4_A16, _NVFP4_A16): (16, 64, 128),
    (48, 384, 2048, _NVFP4_A16, _NVFP4_A16): (16, 64, 128),
}


def _paired_prq1_m8_tactic(key, sms, tactic):
    if not _paired_prq1_m8_supported():
        return tactic
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledConfig

    geometry = (sms, key[0], key[1], key[6], key[7])
    tile = _PAIRED_PRQ1_SHARED_UP.get(geometry)
    if tile is None:
        return tactic
    m, n, k = tile
    selected = replace(
        tactic,
        shared_up=BlockscaledConfig(
            mode="a16",
            tile_m=m,
            tile_n=n,
            tile_k=k,
            split_k=1,
        ),
    )
    if geometry in (
        (40, 256, 2048, _NVFP4_A16, "prq2_g16"),
        (40, 256, 2048, _NVFP4_A16, "prq3"),
        (40, 256, 1536, _NVFP4_A16, "prq3"),
    ):
        selected = replace(selected, early_prq1_pack=True, serial_latent_down=True)
    if geometry in (
        (40, 256, 1280, "prq3_g16", "prq2_g16"),
        (40, 256, 2048, "prq2_g16", _NVFP4_A16),
        (40, 256, 2048, "prq3", "prq3_g16"),
    ):
        # Preserve both FP32 K2048 halves on the remaining trained formats
        # in one CTA, avoiding its scratch planes and reduction launch.
        selected = replace(selected, serial_latent_down=True)
    if (
        geometry == (40, 256, 2048, "prq3", "prq3_g16")
        and key[2:5] == ("p1", 128, 128)
        and os.environ.get("BOLT_EXPERIMENT_PRQ1_WHOLE_FC1") == "1"
    ):
        selected = replace(selected, prq1_whole_fc1=True)
    if geometry == (40, 256, 2048, _NVFP4_A16, _NVFP4_A16):
        # L59 at eight rows won at 116 CTAs on trained routes with 133–136 live experts.
        # Qualify/select these two exact changes as one measured L59 tactic:
        # neither independent constituent established the combined timing win.
        selected = replace(
            selected,
            routed_grid_size=116,
            shared_up_bf16_relu2=True,
            serial_latent_down=True,
        )
        if (
            key[2:5] == ("p1", 128, 128)
            and selected.compact_latent
            and not selected.early_prq1_pack
            and selected.full_programmatic is None
            and os.environ.get("BOLT_EXPERIMENT_PRQ1_L59_WHOLE_BOTH") == "1"
        ):
            selected = replace(selected, prq1_whole_fc1=True, prq1_whole_fc2=True)
    if geometry == (40, 256, 2048, "prq2_g16", _NVFP4_A16):
        # The fused epilogue keeps the gained Routed contribution in FP32
        # through the Shared add. It won both trained L5 setup orders.
        selected = replace(selected, fused_latent_up=True)
    if (
        sms in (40, 48)
        and geometry[1:] == (256, 2048, "prq2_g16", _NVFP4_A16)
        and key[2:5] == ("p1", 128, 128)
        and selected.compact_latent
        and selected.fused_latent_up
        and selected.serial_latent_down == (sms == 40)
        and not selected.early_prq1_pack
        and selected.full_programmatic is None
        and selected.routed_grid_size is None
        and os.environ.get("BOLT_EXPERIMENT_PRQ1_L5_WHOLE_FC1") == "1"
    ):
        selected = replace(
            selected, prq1_whole_fc1=True, routed_grid_size=119 if sms == 40 else None
        )
    if (
        geometry == (40, 384, 2048, _NVFP4_A16, _NVFP4_A16)
        and os.environ.get("BOLT_EXPERIMENT_PRQ1_FUSED_ROUTE_PACK") == "1"
    ):
        from flashinfer.experimental.bolt.moe._shared.kernels.w4a16 import route_pack

        if hasattr(route_pack, "_pack_topk_routes_fused_prq1"):
            selected = replace(
                selected,
                topk_before_latent=True,
                serial_latent_down=True,
                shared_down=BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=64,
                    tile_k=128,
                    split_k=1,
                ),
            )
    return selected


_L3_GROUPED_FORMAT = (
    256,
    1280,
    "p1",
    128,
    128,
    "prq1_compact_paired",
    "prq3_g16",
    "prq2_g16",
)


def _select_l3_grouped(formats, tactics, runtime):
    if formats != _L3_GROUPED_FORMAT or not _routed_grid_supported():
        return
    if not _paired_prq1_m8_supported():
        return
    from flashinfer.experimental.bolt.moe.fused_moe import _preparation

    requested = getattr(_preparation, "_PRQ1_L3_MODEL_GROUPED_SMS", ())
    if not requested:
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return
    for sms in requested:
        tactic = tactics.get((sms, 8))
        if (
            tactic is None
            or tactic.order is not SharedOrder.ALL_AFTER_TOPK
            or not tactic.topk_before_latent
            or not (
                tactic.fp32_gate
                and tactic.separate_latent_stream
                and tactic.compact_latent
                and tactic.fused_latent_up
            )
            or tactic.serial_latent_down != (sms == 40)
            or tactic.full_programmatic is not None
            or tactic.routed_grid_size is not None
            or tactic.shared_down is not None
            or tactic.shared_up_bf16_relu2
            or tactic.shared_up_after_gate
            or tactic.shared_wait_after_gate
            or tactic.early_prq1_pack
            or tactic.latent_up_preload_from_routed_sum
            or tactic.prq1_whole_fc1
            or tactic.prq1_whole_fc2
        ):
            continue
        up = tactic.shared_up
        if sms == 40:
            if up is None or (up.mode, up.tile_m, up.tile_n, up.tile_k, up.split_k) != (
                "a16",
                8,
                64,
                256,
                1,
            ):
                continue
        elif up is not None:
            continue
        tactics[sms, 8] = replace(
            tactic,
            routed_grid_size=3 * sms,
            latent_up_capture_preload=True,
            shared_up_bf16_relu2=sms == 40,
        )


_L72_CAPTURE_FORMAT = (
    384,
    2048,
    "p1",
    128,
    128,
    "prq1_compact_paired",
    _NVFP4_A16,
    _NVFP4_A16,
)
_L5_CAPTURE_FORMAT = (
    256,
    2048,
    "p1",
    128,
    128,
    "prq1_compact_paired",
    "prq2_g16",
    _NVFP4_A16,
)
_CAPTURE_PRELOAD_KEYS = frozenset(
    {
        (
            40,
            (256, 1280, "p1", 128, 128, "prq1_compact_paired", "prq3_g16", "prq2_g16"),
        ),
        (40, _L5_CAPTURE_FORMAT),
        (40, _L72_CAPTURE_FORMAT),
        (
            40,
            (256, 2048, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, _NVFP4_A16),
        ),
        (40, (256, 2048, "p1", 128, 128, "prq1_compact_paired", "prq3", "prq3_g16")),
        (48, (256, 2048, "p1", 128, 128, "prq1_compact_paired", "prq3", "prq3_g16")),
        (
            48,
            (256, 2048, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, _NVFP4_A16),
        ),
        (48, (256, 1536, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, "prq3")),
        (48, _L72_CAPTURE_FORMAT),
    }
)


def _select_capture_preload(formats, tactics):
    l23 = tactics.get((40, 8))
    if (
        formats
        == (448, 2304, "p2", 32, 32, "prq2_compact_n_major", "prq3_g16", _NVFP4_A16)
        and l23 is not None
        and l23.order is SharedOrder.EARLY
        and l23.fp32_gate
        and l23.separate_latent_stream
        and l23.compact_latent
        and l23.fused_latent_up
        and not l23.topk_before_latent
        and not l23.serial_latent_down
        and l23.full_programmatic is None
        and l23.routed_grid_size is None
    ):
        tactics[40, 8] = replace(
            l23,
            latent_up_capture_preload=True,
            latent_up_preload_from_routed_sum=True,
            routed_grid_size=105
            if (
                _g32_grid_supported()
                and not l23.early_prq1_pack
                and not l23.shared_up_after_gate
                and not l23.prq1_whole_fc1
                and not l23.prq1_whole_fc2
            )
            else None,
        )
    for sms in (40, 48):
        tactic = tactics.get((sms, 8))
        l59_green = sms == 40 and formats == (
            256,
            2048,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            _NVFP4_A16,
            _NVFP4_A16,
        )
        l5_green_grid119 = (
            (sms, formats) == (40, _L5_CAPTURE_FORMAT)
            and tactic is not None
            and tactic.prq1_whole_fc1
            and tactic.routed_grid_size == 119
        )
        physical_l5_l65 = (
            sms == 48
            and tactic is not None
            and tactic.prq1_whole_fc1 == (formats == _L5_CAPTURE_FORMAT)
            and not tactic.shared_wait_after_gate
            and not tactic.latent_up_preload_from_routed_sum
            and formats
            in (
                _L5_CAPTURE_FORMAT,
                (256, 2048, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, "prq3"),
            )
        )
        if (
            not (physical_l5_l65 or (sms, formats) in _CAPTURE_PRELOAD_KEYS)
            or tactic is None
            or tactic.order is not SharedOrder.ALL_AFTER_TOPK
            or not tactic.topk_before_latent
            or not tactic.fp32_gate
            or not tactic.separate_latent_stream
            or not tactic.compact_latent
            or not tactic.fused_latent_up
            or tactic.serial_latent_down != (sms == 40)
            or tactic.full_programmatic is not None
            or tactic.routed_grid_size
            != (116 if l59_green else (119 if l5_green_grid119 else None))
            or tactic.early_prq1_pack
            or tactic.shared_up_after_gate
            or tactic.shared_up_bf16_relu2 != l59_green
            or tactic.prq1_whole_fc2 != l59_green
            or (l59_green and not tactic.prq1_whole_fc1)
        ):
            continue
        gate_wait = (sms, formats) == (48, _L72_CAPTURE_FORMAT)
        tactics[sms, 8] = replace(
            tactic,
            latent_up_capture_preload=True,
            shared_wait_after_gate=gate_wait,
        )


_GREEN_FULL_FUSED_TAIL = frozenset(
    {
        (256, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3_g16"),
        (384, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3"),
        (
            256,
            2304,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            "prq2_g16",
        ),
        (
            256,
            2304,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            "prq3_g16",
        ),
    }
)


_L32_GREEN_FULL_TAIL_FORMAT = (
    320,
    2304,
    "p2",
    128,
    128,
    "prq2_compact_n_major",
    _NVFP4_A16,
    "prq3_g16",
)
_L48_L76_GREEN_FULL_TAIL_FORMAT = (
    512,
    2560,
    "p2",
    128,
    128,
    "prq2_compact_n_major",
    _NVFP4_A16,
    "prq3_g16",
)


# On other devices the same 40-SM table key keeps the prior Broad tactic.
_GREEN40_FULL_WIDE_ROWS = {
    (256, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3"): (
        (49, 64, False),
        (65, 79, False),
    ),
    (320, 2048, "p2", 128, 128, "prq2_compact_n_major", _NVFP4_A16, "prq2_g16"): (
        (49, 63, True),
        (64, 64, False),
        (65, 79, True),
    ),
    (320, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3_g16"): (
        (65, 79, True),
    ),
    (384, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3_g16"): (
        (65, 79, False),
        (97, 111, False),
    ),
    (256, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3_g16"): (
        (34, 63, True),
    ),
    (320, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3_g16"): (
        (33, 47, False),
    ),
    (384, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3"): (
        (33, 33, True),
        (34, 48, False),
        (49, 63, True),
    ),
    (448, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", ("nvfp4", "a16")): (
        (49, 63, True),
        (113, 127, False),
    ),
    (
        512,
        2560,
        "p2",
        128,
        128,
        "prq2_compact_n_major",
        ("nvfp4", "a16"),
        ("nvfp4", "a16"),
    ): ((34, 48, True), (49, 63, False)),
    (
        448,
        2560,
        "p2",
        128,
        128,
        "prq2_compact_n_major",
        ("nvfp4", "a16"),
        ("nvfp4", "a16"),
    ): ((65, 79, False),),
}


def _preserve_unqualified_full_wide(key, tactics, runtime):
    prior = _GREEN40_FULL_WIDE_ROWS.get(key)
    if prior is None or runtime.decode_capacity < prior[0][0]:
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) == (12, 1, 48):
        return
    for low, high, separate_latent_stream in prior:
        for rows in range(low, min(high, runtime.decode_capacity) + 1):
            tactics[40, rows] = replace(
                tactics[40, rows],
                order=SharedOrder.EARLY,
                full_programmatic=None,
                separate_latent_stream=separate_latent_stream,
            )


_L21_GRID100_FORMAT = (
    512,
    2304,
    "p2",
    32,
    32,
    "prq2_compact_n_major",
    _NVFP4_A16,
    "prq3",
)


_L39_FORMAT = (256, 2304, "p2", 16, 16, "prq2_compact_n_major", _NVFP4_A16, _NVFP4_A16)
_L39_TACTIC = MixedDecodeTactic(
    fp32_gate=False, compact_latent=False, routed_grid_size=64
)


def _select_l39_grid(formats, tactics, runtime):
    if (
        formats != _L39_FORMAT
        or not _l39_grid_supported()
        or runtime.wide_tiled_a16_tactic != (16, 4)
        or not runtime.small_group_n_major
        or runtime.hidden != 1024
        or runtime.decode_capacity < 97
    ):
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) == (12, 1, 48):
        # _key rounds unconfigured decode widths within the same 128-row
        # packed bucket. The binder independently checks its live capacity.
        for rows in range(97, min(128, runtime.decode_capacity) + 1):
            tactics.setdefault((40, rows), _L39_TACTIC)


def _select_l21_grid(formats, tactics, runtime):
    if formats != _L21_GRID100_FORMAT or not _g32_grid_supported():
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return
    tactic = tactics.get((40, 8))
    if (
        tactic is not None
        and tactic.order is SharedOrder.EARLY
        and tactic.fp32_gate
        and tactic.separate_latent_stream
        and tactic.compact_latent
        and tactic.fused_latent_up
        and not tactic.latent_up_capture_preload
        and not tactic.latent_up_preload_from_routed_sum
        and not tactic.topk_before_latent
        and not tactic.serial_latent_down
        and tactic.full_programmatic is None
        and tactic.routed_grid_size is None
        and not tactic.shared_up_after_gate
        and not tactic.shared_wait_after_gate
        and not tactic.early_prq1_pack
        and not tactic.shared_up_bf16_relu2
        and not tactic.prq1_whole_fc1
        and not tactic.prq1_whole_fc2
        and tactic.shared_up is None
        and tactic.shared_down is None
    ):
        tactics[40, 8] = replace(tactic, routed_grid_size=100)


_L65_PHYSICAL_PRELOAD_FORMAT = (
    256,
    2048,
    "p1",
    128,
    128,
    "prq1_compact_paired",
    _NVFP4_A16,
    "prq3",
)


def _held_l65_physical_preload(formats, tactic, *, both_edges=False):
    if formats != _L65_PHYSICAL_PRELOAD_FORMAT:
        return False
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledConfig

    return tactic == MixedDecodeTactic(
        order=SharedOrder.ALL_AFTER_TOPK,
        separate_latent_stream=True,
        shared_up=BlockscaledConfig(
            mode="a16", tile_m=16, tile_n=64, tile_k=128, split_k=1
        ),
        topk_before_latent=True,
        fused_latent_up=True,
        latent_up_capture_preload=True,
        latent_up_preload_from_both=both_edges,
    )


def _select_l65_physical_both_edge_preload(formats, tactics, runtime):
    tactic = tactics.get((48, 8))
    if _held_l65_physical_preload(formats, tactic):
        props = torch.cuda.get_device_properties(runtime.device)
        if (props.major, props.minor, props.multi_processor_count) == (12, 1, 48):
            tactics[48, 8] = replace(tactic, latent_up_preload_from_both=True)


_GREEN_PRQ1_BOTH_EDGE_FORMATS = frozenset(
    {
        (256, 2048, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, "prq2_g16"),
        (256, 2048, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, "prq3"),
        (256, 1536, "p1", 128, 128, "prq1_compact_paired", _NVFP4_A16, "prq3"),
    }
)


def _select_green_prq1_both_edge_preload(formats, tactics, runtime):
    if formats not in _GREEN_PRQ1_BOTH_EDGE_FORMATS:
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return
    tactic = tactics.get((40, 8))
    if (
        tactic is not None
        and tactic.order is SharedOrder.ALL_AFTER_TOPK
        and tactic.topk_before_latent
        and tactic.separate_latent_stream
        and tactic.fp32_gate
        and tactic.compact_latent
        and tactic.fused_latent_up
        and tactic.serial_latent_down
        and tactic.early_prq1_pack
        and not tactic.latent_up_capture_preload
        and not tactic.latent_up_preload_from_routed_sum
        and tactic.full_programmatic is None
        and tactic.routed_grid_size is None
        and tactic.shared_down is None
        and not tactic.shared_up_bf16_relu2
        and not tactic.shared_up_after_gate
        and not tactic.shared_wait_after_gate
        and not tactic.shared_wait_before_early_pack
        and not tactic.prq1_grouped_early_pack
        and not tactic.prq1_whole_fc1
        and not tactic.prq1_whole_fc2
        and (up := tactic.shared_up) is not None
        and (up.mode, up.tile_m, up.tile_n, up.tile_k, up.split_k)
        == ("a16", 16, 64, 128, 1)
    ):
        tactics[40, 8] = replace(
            tactic, latent_up_capture_preload=True, latent_up_preload_from_both=True
        )


_L70_PHYSICAL_RELU2_FORMAT = (
    256,
    1536,
    "p1",
    128,
    128,
    "prq1_compact_paired",
    _NVFP4_A16,
    "prq3",
)


def _select_l70_physical_relu2(mixer, runtime, formats, tactics):
    if (
        formats != _L70_PHYSICAL_RELU2_FORMAT
        or not _paired_prq1_m8_supported()
        or not _routed_grid_supported()
        or os.getenv("BOLT_EXPERIMENT_L70_PHYSICAL_COMPOSED_HOOK") != "1"
    ):
        return
    from flashinfer.experimental.bolt.moe.fused_moe import _preparation

    from .mixed_decode_dispatch import _held_physical_l70_relu2

    if getattr(_preparation, "L70_PHYSICAL_GROUPED_GRID144_ABI", 0) != 1:
        return

    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return
    tactic = tactics.get((48, 8))
    if tactic is not None and _held_physical_l70_relu2(mixer.shared_experts, tactic, 8):
        tactics[48, 8] = replace(
            tactic, routed_grid_size=144, shared_up_bf16_relu2=True
        )


def _select_l67_green_both(formats, tactics, runtime):
    if formats != (
        256,
        2048,
        "p1",
        128,
        128,
        "prq1_compact_paired",
        "prq3",
        "prq3_g16",
    ):
        return
    current = tactics.get((40, 8))
    if current is None or current.shared_up is None:
        return
    up = current.shared_up
    if (up.mode, up.tile_m, up.tile_n, up.tile_k, up.split_k) != ("a16", 8, 64, 256, 1):
        return
    held = MixedDecodeTactic(
        order=SharedOrder.ALL_AFTER_TOPK,
        separate_latent_stream=True,
        shared_up=up,
        fp32_gate=True,
        compact_latent=True,
        topk_before_latent=True,
        fused_latent_up=True,
        serial_latent_down=True,
        prq1_whole_fc1=True,
        latent_up_capture_preload=True,
    )
    if current != held:
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) == (12, 1, 48):
        tactics[40, 8] = replace(current, latent_up_preload_from_both=True)


_L59_PHYSICAL_RELU2_FORMAT = (
    256,
    2048,
    "p1",
    128,
    128,
    "prq1_compact_paired",
    _NVFP4_A16,
    _NVFP4_A16,
)


def _select_l59_physical_relu2(mixer, runtime, formats, tactics):
    if formats != _L59_PHYSICAL_RELU2_FORMAT or not _paired_prq1_m8_supported():
        return
    from .mixed_decode_dispatch import _held_physical_l59_relu2

    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return
    tactic = tactics.get((48, 8))
    if tactic is not None and _held_physical_l59_relu2(mixer.shared_experts, tactic, 8):
        tactics[48, 8] = replace(
            tactic,
            shared_up_bf16_relu2=True,
            latent_up_wait_for_shared_addend=True,
        )


_TRAINED_SHARED_UP_ROWS = {
    (512, 2304, "p2", 32, 32, "prq2_compact_n_major", ("nvfp4", "a16"), "prq3"): (
        40,
        (24, 32),
    ),
    (256, 2304, "p2", 128, 128, "prq2_compact_n_major", ("nvfp4", "a16"), "prq2_g16"): (
        48,
        (24, 32),
    ),
    (320, 2304, "p2", 128, 128, "prq2_compact_n_major", ("nvfp4", "a16"), "prq3_g16"): (
        48,
        (48,),
    ),
    (
        256,
        2304,
        "p2",
        16,
        16,
        "prq2_compact_n_major",
        ("nvfp4", "a16"),
        ("nvfp4", "a16"),
    ): (48, (24,)),
    (256, 2304, "p2", 128, 128, "prq2_compact_n_major", ("nvfp4", "a16"), "prq3_g16"): (
        48,
        (32,),
    ),
    (
        448,
        2560,
        "p2",
        128,
        128,
        "prq2_compact_n_major",
        ("nvfp4", "a16"),
        ("nvfp4", "a16"),
    ): (48, (24,)),
}


def _select_trained_shared_up(formats, tactics, runtime):
    scope = _TRAINED_SHARED_UP_ROWS.get(formats)
    if scope is None:
        return
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledConfig

    up = BlockscaledConfig(mode="a16", tile_m=16, tile_n=64, tile_k=128, split_k=1)
    sms, widths = scope
    for width in widths:
        key = sms, width
        held = tactics.get(key)
        if (
            held is not None
            and held.shared_up is None
            and not held.shared_up_bf16_relu2
        ):
            tactics[key] = replace(held, shared_up=up)


def loaded_policy(mixer, runtime) -> Mapping[tuple[int, int], MixedDecodeTactic]:
    """Select tactics measured for the loaded weight formats and geometry."""
    formats = key = _format_key(mixer, runtime)
    source = runtime.decode_experts.plan.source
    if (
        not source.prq_static_input
        or source.prq_w2s
        or (source.prq_codec == "p1" and source.p1_codebook != "dual32")
    ):
        return {}
    paired_prq1 = key[5] == "prq1_compact_paired"
    if paired_prq1:
        # Hold the schedule fixed when comparing the two PRQ1 seed banks.
        key = (*key[:5], "prq2_compact", *key[6:])
    tactics = measured_policy(key)
    _preserve_unqualified_full_wide(key, tactics, runtime)
    # Upper G128 Full rows were measured only on physical48 GB10, including Green40.
    # Keep the ordinary carrier above 128 on physical40 and other SM counts.
    if runtime.decode_capacity > 128:
        upper = [cell for cell in tactics if cell[1] > 128]
        if upper:
            props = torch.cuda.get_device_properties(runtime.device)
            if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
                for cell in upper:
                    del tactics[cell]
    for sms in (40, 48):
        measured = measured_m8_tactic(key, sms)
        if measured is not None and (
            measured.routed_grid_size is None or _routed_grid_supported()
        ):
            tactics[sms, 8] = (
                _paired_prq1_m8_tactic(key, sms, measured) if paired_prq1 else measured
            )
    _select_capture_preload(formats, tactics)
    _select_l59_physical_relu2(mixer, runtime, formats, tactics)
    _select_l70_physical_relu2(mixer, runtime, formats, tactics)
    _select_green_prq1_both_edge_preload(formats, tactics, runtime)
    _select_l65_physical_both_edge_preload(formats, tactics, runtime)
    _select_l67_green_both(formats, tactics, runtime)
    _select_l21_grid(formats, tactics, runtime)
    _select_l39_grid(formats, tactics, runtime)
    _select_l3_grouped(formats, tactics, runtime)
    if formats == _L72_CAPTURE_FORMAT:
        selected = tactics.get((40, 8))
        if (
            selected is not None
            and selected.latent_up_capture_preload
            and selected.order is SharedOrder.ALL_AFTER_TOPK
            and selected.topk_before_latent
            and selected.separate_latent_stream
            and selected.serial_latent_down
            and selected.full_programmatic is None
            and selected.routed_grid_size is None
            and not selected.shared_wait_after_gate
            and not selected.prq1_whole_fc1
            and not selected.prq1_whole_fc2
        ):
            grouped = False
            if os.getenv("BOLT_EXPERIMENT_L72_MODEL_GROUPED") == "1":
                props = torch.cuda.get_device_properties(runtime.device)
                grouped = (
                    (props.major, props.minor, props.multi_processor_count)
                    == (12, 1, 48)
                    and selected.fp32_gate
                    and selected.compact_latent
                    and selected.fused_latent_up
                    and not selected.latent_up_preload_from_routed_sum
                    and not selected.shared_up_after_gate
                    and not selected.shared_up_bf16_relu2
                    and (up := selected.shared_up) is not None
                    and selected.shared_down == up
                    and (up.mode, up.tile_m, up.tile_n, up.tile_k, up.split_k)
                    == ("a16", 16, 64, 128, 1)
                )
            tactics[40, 8] = replace(
                selected,
                early_prq1_pack=True,
                shared_wait_before_early_pack=True,
                prq1_grouped_early_pack=grouped,
            )
    if key == (384, 2560, "p2", 128, 128, "prq2_compact_n_major", "bf16", "prq3_g16"):
        tactic = tactics.get((40, 8))
        if (
            tactic is not None
            and tactic.order is SharedOrder.DOWN_AFTER_ROUTED
            and tactic.full_programmatic is True
            and tactic.separate_latent_stream
            and tactic.fp32_gate
            and tactic.compact_latent
            and not tactic.fused_latent_up
            and not tactic.topk_before_latent
            and tactic.routed_grid_size is None
        ):
            tactics[40, 8] = replace(tactic, shared_up_after_gate=True)
    fused_tail = key in _GREEN_FULL_FUSED_TAIL
    if key in (_L32_GREEN_FULL_TAIL_FORMAT, _L48_L76_GREEN_FULL_TAIL_FORMAT):
        # These formats were measured on Green40 within physical48 GB10.
        props = torch.cuda.get_device_properties(runtime.device)
        fused_tail = (props.major, props.minor, props.multi_processor_count) == (
            12,
            1,
            48,
        )
    if fused_tail:
        tactic = tactics.get((40, 8))
        if (
            tactic is not None
            and tactic.order is SharedOrder.DOWN_AFTER_ROUTED
            and tactic.separate_latent_stream
            and tactic.full_programmatic is True
            and tactic.fp32_gate
            and tactic.compact_latent
            and not tactic.fused_latent_up
            and tactic.routed_grid_size is None
            and tactic.shared_down is None
            and not tactic.topk_before_latent
            and not tactic.shared_up_after_gate
            and not tactic.latent_up_capture_preload
        ):
            tactics[40, 8] = replace(tactic, fused_latent_up=True)
    _select_trained_shared_up(formats, tactics, runtime)
    return tactics


def _prepare_roles(layer, hidden, tactic) -> DecodeRoles:
    return DecodeRoles(
        gate=Fp32GateDot(torch, layer.mixer.gate, hidden) if tactic.fp32_gate else None,
        latent=LatentTactics(
            torch,
            layer,
            hidden,
            fused_up=tactic.fused_latent_up,
            serial_down=tactic.serial_latent_down,
        )
        if tactic.compact_latent
        else None,
    )


def _full_reservation_rows(graph_sizes, tactics) -> set[int]:
    full_rows = {
        rows
        for (_, rows), tactic in tactics.items()
        if tactic.full_programmatic is not None
    }
    if not full_rows:
        return set()
    # Full has fixed packed-route tiles and an arena bounded by its token
    # capacity. Size configured graph widths and the largest selected eager
    # width without declaring plans for the intervening widths.
    return full_rows.intersection(graph_sizes) | {max(full_rows)}


_PRQ1_M4_128_INTERVALS = MappingProxyType(
    {
        40: ((4, 7), (9, 128)),
        48: ((4, 7), (9, 128)),
    }
)
_PRQ1_M3_128_INTERVALS = MappingProxyType(
    {
        40: ((3, 7), (9, 128)),
        48: ((3, 7), (9, 128)),
    }
)
_PRQ1_EXACT_ROW_FORMATS = MappingProxyType(
    {
        (
            256,
            2048,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            _NVFP4_A16,
            "prq3",
        ): _PRQ1_M3_128_INTERVALS,
        (
            256,
            1536,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            _NVFP4_A16,
            "prq3",
        ): _PRQ1_M3_128_INTERVALS,
        (
            256,
            1280,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            "prq3_g16",
            "prq2_g16",
        ): _PRQ1_M4_128_INTERVALS,
        _L72_CAPTURE_FORMAT: _PRQ1_M4_128_INTERVALS,
        (
            256,
            2048,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            _NVFP4_A16,
            "prq2_g16",
        ): _PRQ1_M3_128_INTERVALS,
        (
            256,
            2048,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            "prq2_g16",
            _NVFP4_A16,
        ): _PRQ1_M3_128_INTERVALS,
        (
            256,
            2048,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            _NVFP4_A16,
            _NVFP4_A16,
        ): _PRQ1_M3_128_INTERVALS,
        (
            256,
            2048,
            "p1",
            128,
            128,
            "prq1_compact_paired",
            "prq3",
            "prq3_g16",
        ): _PRQ1_M3_128_INTERVALS,
    }
)


_SMALL_GROUP_UPPER_ROWS = {
    (
        320,
        2048,
        "p2",
        32,
        32,
        "prq2_compact_n_major",
        "prq3_g16",
        "prq3",
    ): (
        (16, 4),
        {
            48: (129, 130, 131, 132, 133, 134, 135, 136),
            40: (129, 130, 131, 132, 133, 134, 135, 136),
        },
    ),
    (
        384,
        2304,
        "p2",
        32,
        32,
        "prq2_compact_n_major",
        "prq3",
        "prq3_g16",
    ): (
        (8, 3),
        {
            48: (129, 130, 131, 132, 133, 134, 135, 136),
            40: (129, 130, 131, 132, 133, 134, 135, 136),
        },
    ),
    (
        256,
        2304,
        "p2",
        16,
        16,
        "prq2_compact_n_major",
        ("nvfp4", "a16"),
        ("nvfp4", "a16"),
    ): (
        (16, 4),
        {
            48: (129, 130, 131, 132, 133, 134, 135, 136),
            40: (129, 130, 131, 132, 133, 134, 135, 136),
        },
    ),
    (
        512,
        2304,
        "p2",
        32,
        32,
        "prq2_compact_n_major",
        ("nvfp4", "a16"),
        "prq3",
    ): (
        (8, 2),
        {
            48: (129, 130, 131, 132, 133, 134, 135, 136),
            40: (129, 130, 131, 132, 133, 134, 135, 136),
        },
    ),
    (
        448,
        2304,
        "p2",
        32,
        32,
        "prq2_compact_n_major",
        "prq3_g16",
        ("nvfp4", "a16"),
    ): (
        (8, 2),
        {
            48: (129, 130, 131, 132, 133, 134, 135, 136),
            40: (129, 130, 131, 132, 133, 134, 135, 136),
        },
    ),
}


_GREEN40_G128_PACKED_FORMAT = (
    256,
    2560,
    "p2",
    128,
    128,
    "prq2_compact_n_major",
    "prq3_g16",
    "prq3",
)
# N256/K64 M32 keeps the ordinary outer schedule on the measured Green40 resource.
_GREEN40_G128_PACKED_ROWS = {40: range(90, 129)}


_PRQ1_EXACT_UPPER_CAPS = {
    (256, 2048, "p1", 128, 128, "prq1_compact_paired", ("nvfp4", "a16"), "prq2_g16"): {
        40: 132,
        48: 132,
    },
    (256, 2048, "p1", 128, 128, "prq1_compact_paired", ("nvfp4", "a16"), "prq3"): {
        40: 132
    },
    (256, 2048, "p1", 128, 128, "prq1_compact_paired", "prq3", "prq3_g16"): {48: 132},
    (
        384,
        2048,
        "p1",
        128,
        128,
        "prq1_compact_paired",
        ("nvfp4", "a16"),
        ("nvfp4", "a16"),
    ): {40: 132, 48: 132},
}


def _paired_exact_row_formats(formats, runtime):
    intervals = _PRQ1_EXACT_ROW_FORMATS.get(formats)
    qualified = _PRQ1_EXACT_UPPER_CAPS.get(formats)
    if intervals is None or qualified is None:
        return intervals
    props = torch.cuda.get_device_properties(runtime.device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        return intervals
    try:
        from flashinfer.experimental.bolt.moe._shared.kernels.w4a16 import kernel
    except ImportError:
        return intervals
    capacity = getattr(kernel, "_prq1_exact_n16_capacity", None)
    if capacity is None:
        return intervals
    extended = dict(intervals)
    for sms, cap in qualified.items():
        if all(capacity(*formats[:2], rows) for rows in range(129, cap + 1)):
            ranges = intervals[sms]
            extended[sms] = (*ranges[:-1], (ranges[-1][0], cap))
    return MappingProxyType(extended)


def create_mixed_decode_dispatch(
    layer,
    config,
    *,
    policy: Callable = loaded_policy,
    ordinary_piecewise=False,
) -> MixedDecodeDispatch | None:
    """Create a layer-owned delegate after all original weight owners are ready."""
    if not mixed_decode_enabled() or config is None or config.model_config is None:
        return None
    offload = config.offload_config
    if (
        config.model_config.enable_sleep_mode
        or offload.uva.cpu_offload_gb > 0
        or offload.prefetch.offload_group_size > 0
    ):
        return None
    from vllm.model_executor.layers.quantization.modelopt_prq import PrqMoERuntime

    mixer = layer.mixer
    runtime = getattr(mixer.experts.routed_experts.quant_method, "runtime", None)
    if (
        not isinstance(runtime, PrqMoERuntime)
        or mixer.shared_experts is None
        or runtime.device.type != "cuda"
    ):
        return None
    tactics = {
        (sms, rows): tactic
        for (sms, rows), tactic in policy(mixer, runtime).items()
        if 0 < rows <= runtime.decode_capacity
    }
    if not tactics:
        return None
    if any(tactic.fp32_gate for tactic in tactics.values()):
        gate = mixer.gate
        weight = getattr(gate, "weight", None)
        expert_count = runtime.decode_experts.plan.geometry.num_experts
        if (
            not gate.is_unquantized
            or gate.bias is not None
            or gate.out_dtype is not torch.float32
            or weight is None
            or weight.dtype is not torch.float32
            or weight.device != runtime.device
            or weight.shape != (expert_count, 4096)
            or not weight.is_contiguous()
            or weight.data_ptr() % 16
        ):
            return None
    dispatcher = MixedDecodeDispatch.create(
        layer,
        config,
        lambda sms, rows: tactics.get((sms, rows)),
        prepare_roles=_prepare_roles,
        ordinary_piecewise=ordinary_piecewise,
    )
    # The ordinary PIECEWISE delegate replays the pinned decode owners.
    if dispatcher is not None and not ordinary_piecewise:
        format_key = _format_key(mixer, runtime)
        upper_rows = _SMALL_GROUP_UPPER_ROWS.get(format_key)
        if upper_rows is not None:
            runtime._declare_packed_a16_rows(*upper_rows)
        elif (
            policy is loaded_policy
            and format_key == _GREEN40_G128_PACKED_FORMAT
            and runtime._declare_packed_a16_rows(
                (32, 4, 256, 64), _GREEN40_G128_PACKED_ROWS
            )
        ):
            # Keep the measured mixed fallback available on other contexts.
            def row_policy(sms, rows):
                if sms == 40 and runtime._uses_exact_packed_a16(rows):
                    return None
                return tactics.get((sms, rows))

            dispatcher.row_policy = row_policy
        intervals = _paired_exact_row_formats(format_key, runtime)
        if intervals is not None:
            runtime._declare_paired_exact_rows(intervals)
    if dispatcher is not None:
        # Full accesses the standard Routed arena. Size it here, before
        # even an optional graph-memory-profiling capture can use the arena.
        full_widths = _full_reservation_rows(runtime.graph_sizes, tactics)
        if full_widths:
            reserve_routed_workspace(runtime, full_widths)
    return dispatcher
