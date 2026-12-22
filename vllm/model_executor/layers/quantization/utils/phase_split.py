# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host proof of a step's decode/prefill row partition.

Model Runner V2 publishes a `HostTokenPartition` on the forward context for
unpartitioned steps without scheduled drafts. Layers that select a
prefill-only kernel use it as an exact proof that a call holds no decode rows;
row counts or device scalars alone are not a proof.
"""

from dataclasses import dataclass, replace
from numbers import Integral

import torch


@dataclass(frozen=True)
class HostTokenPartition:
    """Unpadded input-row partition from a non-speculative runner step."""

    logical_rows: int
    decode_rows: int
    physical_rows: int
    decode_query: int
    prompt_only: bool = False

    @property
    def prefill_rows(self) -> int:
        return self.logical_rows - self.decode_rows

    @property
    def padding_rows(self) -> int:
        return self.physical_rows - self.logical_rows


def prompt_only_proven(rows: int) -> bool:
    """Whether real host metadata proves all rows are original prompt tokens."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    partition = get_forward_context().host_token_partition
    return (
        isinstance(partition, HostTokenPartition)
        and type(rows) is int
        and partition.logical_rows == partition.physical_rows == rows
        and partition.prompt_only is True
    )


def host_token_partition(
    scheduled_lengths,
    logical_rows: int,
    physical_rows: int,
    decode_query: int,
) -> HostTokenPartition | None:
    """Validate exact CPU lengths in the same order as the device query starts.

    The producer must exclude speculative/adaptive and partitioned steps. Tensor
    counts are not accepted, so this path cannot read a device scalar to the host.
    """
    if (
        isinstance(scheduled_lengths, torch.Tensor)
        or any(type(n) is not int for n in (logical_rows, physical_rows, decode_query))
        or not 0 < logical_rows <= physical_rows
        or decode_query <= 0
    ):
        return None
    try:
        lengths = tuple(scheduled_lengths)
    except TypeError:
        return None
    if not lengths or any(
        not isinstance(n, Integral) or isinstance(n, bool) or n <= 0 for n in lengths
    ):
        return None
    lengths = tuple(int(n) for n in lengths)
    if sum(lengths) != logical_rows:
        return None
    decode = 0
    prefill_seen = False
    for length in lengths:
        if length <= decode_query:
            if prefill_seen:
                return None
            decode += int(length)
        else:
            prefill_seen = True
    return HostTokenPartition(logical_rows, decode, physical_rows, decode_query)


def _ordinary_short_prompt_only(runner, step, batch) -> bool:
    """Confirm every short query stays within its original prompt span."""
    import numpy as np

    req_ids = tuple(batch.req_ids)
    num_reqs = len(req_ids)
    if (
        not batch.has_prefill
        or num_reqs == 0
        or len(set(req_ids)) != num_reqs
        or num_reqs != batch.num_reqs
        or num_reqs != batch.num_reqs_after_padding
        or batch.fast_prefill is not None
        or batch.pcp is not None
        or batch.num_admitted_draft_tokens is not None
    ):
        return False
    states = runner.req_states
    prompt = states.prompt_len.np
    if type(prompt) is not np.ndarray or prompt.ndim != 1 or prompt.dtype.kind != "i":
        return False
    arrays = (
        batch.num_scheduled_tokens,
        batch.idx_mapping_np,
        batch.num_computed_tokens_np,
        batch.num_computed_prefill_tokens_np,
        batch.prefill_len_np,
        batch.query_start_loc_np,
    )
    if any(
        type(a) is not np.ndarray or a.shape != (count,) or a.dtype.kind != "i"
        for a, count in zip(arrays, (num_reqs,) * 5 + (num_reqs + 1,), strict=True)
    ):
        return False
    flags = (batch.is_prefilling_np, batch.prefill_runs_as_decode_np)
    if any(
        type(a) is not np.ndarray or a.shape != (num_reqs,) or a.dtype.kind != "b"
        for a in flags
    ):
        return False
    if not flags[0].all() or bool(flags[1].all()) != batch.decode_graph_eligible:
        return False
    counts, indices, starts, starts_prefill, limits, offsets = (
        tuple(map(int, a)) for a in arrays
    )
    if len(set(indices)) != num_reqs or starts != starts_prefill:
        return False
    if tuple(step.num_scheduled_tokens) != req_ids and set(
        step.num_scheduled_tokens
    ) != set(req_ids):
        return False
    if (
        tuple(step.num_scheduled_tokens[req] for req in req_ids) != counts
        or step.total_num_scheduled_tokens != batch.num_tokens
        or offsets[0] != 0
        or offsets[-1] != batch.num_tokens
        or tuple(b - a for a, b in zip(offsets[:-1], offsets[1:], strict=True))
        != counts
    ):
        return False
    cached = step.scheduled_cached_reqs
    if len(cached.req_ids) != len(cached.num_computed_tokens):
        return False
    starts_by_req = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    if len(starts_by_req) != len(cached.req_ids):
        return False
    for new in step.scheduled_new_reqs:
        if new.req_id in starts_by_req:
            return False
        starts_by_req[new.req_id] = new.num_computed_tokens
    if set(starts_by_req) != set(req_ids):
        return False
    for pos, (req, count, idx, start, limit) in enumerate(
        zip(req_ids, counts, indices, starts, limits, strict=True)
    ):
        if (
            not 0 <= idx < len(prompt)
            or states.req_id_to_index[req] != idx
            or states.index_to_req_id[idx] != req
            or starts_by_req[req] != start
            or count <= 0
            or start < 0
            or start + count > min(int(prompt[idx]), limit)
            or bool(flags[1][pos]) != (count == 1 and start > 0)
        ):
            return False
    return True


def runner_host_partition(
    runner, scheduler_output, input_batch, num_ubatches: int
) -> HostTokenPartition | None:
    """The partition of a Model Runner V2 step, or None when the step is not a
    plain single-batch step whose CPU lengths prove it. Runners that accept
    multimodal inputs get no proof (serve with --language-model-only for the
    prefill roles): their steps can hold encoder embeddings, which the
    calibrated prefill roles were not measured on."""
    from vllm.v1.attention.backend import max_decode_query_len

    if not (
        (
            runner.speculative_config is None
            or (input_batch.num_reqs == 1 and input_batch.has_prefill)
        )
        and runner.adaptive_verification is None
        and not scheduler_output.scheduled_spec_decode_tokens
        and input_batch.num_draft_tokens == 0
        and input_batch.num_draft_tokens_per_req is None
        and runner.pcp_manager is None
        and runner.dcp_size == runner.dp_size == 1
        and runner.parallel_config.tensor_parallel_size == 1
        and not runner.use_pp
        and num_ubatches == 1
        and input_batch.num_tokens == input_batch.num_tokens_after_padding
        and not runner.supports_mm_inputs
        and not runner.is_encoder_decoder
        and not runner.is_pooling_model
        and runner.decode_query_len == max_decode_query_len(runner.vllm_config)
    ):
        return None
    partition = host_token_partition(
        input_batch.num_scheduled_tokens,
        input_batch.num_tokens,
        input_batch.num_tokens_after_padding,
        runner.decode_query_len,
    )
    if (
        partition is not None
        and runner.speculative_config is None
        and partition.logical_rows < 128
    ):
        try:
            prompt_only = _ordinary_short_prompt_only(
                runner, scheduler_output, input_batch
            )
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            prompt_only = False
        if prompt_only:
            return replace(partition, prompt_only=True)
    return partition
