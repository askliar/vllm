# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measured Bolt 264 eight-row policies by available GB10 SM count."""

from dataclasses import replace
from functools import cache

from .mixed_decode_dispatch import MixedDecodeTactic, SharedOrder

_TACTICS = (
    (
        MixedDecodeTactic(
            SharedOrder.ALL_AFTER_TOPK,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=False,
            topk_before_latent=True,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        True,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.ALL_AFTER_TOPK,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        False,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.ALL_AFTER_TOPK,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        True,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.ALL_AFTER_TOPK,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=True,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        False,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.ALL_AFTER_TOPK,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=True,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        True,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.EARLY,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        False,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.EARLY,
            separate_latent_stream=True,
            full_programmatic=None,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        True,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.DOWN_AFTER_ROUTED,
            separate_latent_stream=True,
            full_programmatic=False,
            fp32_gate=False,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        False,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.DOWN_AFTER_ROUTED,
            separate_latent_stream=True,
            full_programmatic=True,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        False,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.DOWN_AFTER_ROUTED,
            separate_latent_stream=True,
            full_programmatic=True,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=96,
            shared_up_after_gate=True,
        ),
        True,
    ),
    (
        MixedDecodeTactic(
            SharedOrder.DOWN_AFTER_ROUTED,
            separate_latent_stream=True,
            full_programmatic=True,
            fp32_gate=True,
            fused_latent_up=True,
            topk_before_latent=False,
            routed_grid_size=None,
            shared_up_after_gate=False,
        ),
        True,
    ),
)

_LAYERS = {
    # Trained Green40 Full PDL keeps its Gate and route grid. Index 8 selects
    # the fused Q8 tail. Index 10 pairs it with native single-split NVFP4 Down.
    (40, (256, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3")): 8,
    (
        40,
        (
            320,
            2048,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            "prq2_g16",
        ),
    ): 8,
    (
        40,
        (
            448,
            2304,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            "prq3_g16",
            ("nvfp4", "a16"),
        ),
    ): 10,
    (
        40,
        (
            448,
            2560,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            ("nvfp4", "a16"),
        ),
    ): 10,
    (
        40,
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
    ): 10,
    (40, (256, 1280, "p1", 128, 128, "prq2_compact", "prq3_g16", "prq2_g16")): 3,
    (40, (256, 1536, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), "prq3")): 3,
    (40, (256, 2048, "p1", 128, 128, "prq2_compact", "prq2_g16", ("nvfp4", "a16"))): 0,
    (40, (256, 2048, "p1", 128, 128, "prq2_compact", "prq3", "prq3_g16")): 3,
    (40, (256, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), "prq2_g16")): 3,
    (40, (256, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), "prq3")): 3,
    (
        40,
        (256, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), ("nvfp4", "a16")),
    ): 4,
    (
        40,
        (
            256,
            2304,
            "p2",
            16,
            16,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            ("nvfp4", "a16"),
        ),
    ): 6,
    (
        40,
        (256, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", ("nvfp4", "a16")),
    ): 10,
    (40, (320, 2048, "p2", 32, 32, "prq2_compact_n_major", "prq3_g16", "prq3")): 5,
    (
        40,
        (384, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), ("nvfp4", "a16")),
    ): 2,
    (40, (384, 2304, "p2", 32, 32, "prq2_compact_n_major", "prq3", "prq3_g16")): 5,
    (
        40,
        (384, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", ("nvfp4", "a16")),
    ): 10,
    (
        40,
        (448, 2304, "p2", 32, 32, "prq2_compact_n_major", "prq3_g16", ("nvfp4", "a16")),
    ): 6,
    (
        40,
        (448, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", ("nvfp4", "a16")),
    ): 10,
    (
        40,
        (512, 2304, "p2", 32, 32, "prq2_compact_n_major", ("nvfp4", "a16"), "prq3"),
    ): 5,
    (48, (256, 1280, "p1", 128, 128, "prq2_compact", "prq3_g16", "prq2_g16")): 3,
    (48, (256, 1536, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), "prq3")): 3,
    (48, (256, 2048, "p1", 128, 128, "prq2_compact", "prq2_g16", ("nvfp4", "a16"))): 4,
    (48, (256, 2048, "p1", 128, 128, "prq2_compact", "prq3", "prq3_g16")): 3,
    (48, (256, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), "prq2_g16")): 3,
    (48, (256, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), "prq3")): 3,
    (
        48,
        (256, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), ("nvfp4", "a16")),
    ): 4,
    (48, (256, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3")): 8,
    (48, (256, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3_g16")): 7,
    (48, (256, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3")): 7,
    (
        48,
        (256, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", ("nvfp4", "a16")),
    ): 10,
    (
        48,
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
    ): 8,
    (
        48,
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
    ): 8,
    (
        48,
        (
            256,
            2304,
            "p2",
            16,
            16,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            ("nvfp4", "a16"),
        ),
    ): 4,
    (48, (256, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq2_g16")): 7,
    (48, (256, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3")): 7,
    (
        48,
        (
            320,
            2048,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            "prq2_g16",
        ),
    ): 7,
    (48, (320, 2048, "p2", 32, 32, "prq2_compact_n_major", "prq3_g16", "prq3")): 3,
    (48, (320, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3_g16")): 8,
    (
        48,
        (320, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3_g16"),
    ): 7,
    (
        48,
        (
            320,
            2304,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            "prq3_g16",
        ),
    ): 8,
    (48, (320, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3")): 7,
    (48, (320, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3")): 8,
    (
        48,
        (384, 2048, "p1", 128, 128, "prq2_compact", ("nvfp4", "a16"), ("nvfp4", "a16")),
    ): 4,
    (48, (384, 2048, "p2", 128, 128, "prq2_compact_n_major", "prq3", "prq3")): 1,
    (
        48,
        (384, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", ("nvfp4", "a16")),
    ): 10,
    (48, (384, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3")): 8,
    (48, (384, 2304, "p2", 32, 32, "prq2_compact_n_major", "prq3", "prq3_g16")): 3,
    (48, (384, 2560, "p2", 128, 128, "prq2_compact_n_major", "bf16", "prq3_g16")): 8,
    (
        48,
        (384, 2560, "p2", 128, 128, "prq2_compact_n_major", "prq3_g16", "prq3_g16"),
    ): 8,
    (
        48,
        (448, 2304, "p2", 128, 128, "prq2_compact_n_major", "prq3", ("nvfp4", "a16")),
    ): 10,
    (
        48,
        (
            448,
            2304,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            "prq3_g16",
            ("nvfp4", "a16"),
        ),
    ): 10,
    (
        48,
        (448, 2304, "p2", 32, 32, "prq2_compact_n_major", "prq3_g16", ("nvfp4", "a16")),
    ): 4,
    (
        48,
        (448, 2560, "p2", 128, 128, "prq2_compact_n_major", ("nvfp4", "a16"), "prq3"),
    ): 8,
    (
        48,
        (
            448,
            2560,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            ("nvfp4", "a16"),
        ),
    ): 10,
    (
        48,
        (512, 2304, "p2", 32, 32, "prq2_compact_n_major", ("nvfp4", "a16"), "prq3"),
    ): 1,
    (
        48,
        (
            512,
            2560,
            "p2",
            128,
            128,
            "prq2_compact_n_major",
            ("nvfp4", "a16"),
            "prq3_g16",
        ),
    ): 8,
    (
        48,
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
    ): 9,
}


@cache
def measured_m8_tactic(key, sms=48):
    index = _LAYERS.get((sms, key))
    if index is None:
        return None
    tactic, native_down = _TACTICS[index]
    if native_down:
        from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledConfig

        tactic = replace(
            tactic,
            shared_down=BlockscaledConfig(
                mode="a16", tile_m=16, tile_n=128, tile_k=128, split_k=1
            ),
        )
    return tactic
