# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer ReplaySSM adapter for LiteTree ancestor masks."""

import inspect
from functools import cache

import torch

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from flashinfer.mamba.checkpointing_ssu import checkpointing_ssu


@cache
def flashinfer_replayssm_supports_trees() -> bool:
    """Return True when FlashInfer's ReplaySSM verifies draft trees: it takes
    their ancestor masks (`tree_mask`)."""
    return "tree_mask" in inspect.signature(checkpointing_ssu).parameters


def selective_state_update_replayssm_flashinfer(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    out: torch.Tensor,
    x_cache: torch.Tensor,
    B_cache: torch.Tensor,
    dt_cache: torch.Tensor,
    ring_start: torch.Tensor,
    prev_num_accepted_tokens: torch.Tensor,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    state_batch_indices: torch.Tensor | None = None,
    null_block_id: int = NULL_BLOCK_ID,
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    enable_stochastic_rounding: bool = False,
    stochastic_rounding_philox_rounds: int = 0,
    rand_seed: torch.Tensor | None = None,
    state_scale: torch.Tensor | None = None,
    tree_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run checkpointing SSU with tree ancestry and native vLLM state scales."""
    indices = state_batch_indices
    if indices is not None and indices.dim() > 1:
        indices = indices[:, 0]

    cb_scaled = cumAdt_vec = cb_old = None
    if scratch is not None:
        cb_scaled, cumAdt_vec, cb_old = scratch

    if not enable_stochastic_rounding:
        rand_seed = None
    elif rand_seed is None:
        rand_seed = torch.randint(
            0, 2**32, (1,), device=state.device, dtype=torch.int64
        )
    return checkpointing_ssu(
        state,
        x_cache,
        B_cache,
        dt_cache,
        ring_start,
        prev_num_accepted_tokens,
        x,
        dt,
        A,
        B,
        C,
        out,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=indices,
        pad_slot_id=null_block_id,
        rand_seed=rand_seed,
        philox_rounds=stochastic_rounding_philox_rounds or 10,
        cb_scaled=cb_scaled,
        cumAdt_vec=cumAdt_vec,
        cb_old=cb_old,
        state_scale=state_scale,
        tree_mask=tree_mask,
    )
