# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host proof of a step's decode/prefill row partition.

Model Runner V2 publishes a `HostTokenPartition` on the forward context for
unpartitioned steps without scheduled drafts. Layers that select a
prefill-only kernel use it as an exact proof that a call holds no decode rows;
row counts or device scalars alone are not a proof.
"""

from contextlib import contextmanager
from contextvars import ContextVar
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
    ordinary_moe_spans: bool = False
    ordinary_moe_decode_rows: int | None = None
    ordinary_contains_prefill: bool = False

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
    partition = getattr(get_forward_context(), "host_token_partition", None)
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
    runner,
    scheduler_output,
    input_batch,
    num_ubatches: int,
    *,
    allow_token_padding: bool = False,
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
        and (
            input_batch.num_tokens == input_batch.num_tokens_after_padding
            or (allow_token_padding and runner.speculative_config is None)
        )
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
    if partition is None:
        return None
    if runner.speculative_config is None and partition.decode_query == 1:
        partition = replace(
            partition,
            ordinary_contains_prefill=getattr(input_batch, "has_prefill", False)
            is True,
        )
        try:
            live_decode = _ordinary_moe_spans(
                runner, scheduler_output, input_batch, partition
            )
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            live_decode = None
        if live_decode is not None:
            partition = replace(
                partition, ordinary_moe_spans=True, ordinary_moe_decode_rows=live_decode
            )
    if partition.padding_rows:
        return partition if partition.ordinary_moe_spans else None
    if runner.speculative_config is None and partition.logical_rows < 128:
        try:
            prompt_only = _ordinary_short_prompt_only(
                runner, scheduler_output, input_batch
            )
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            prompt_only = False
        if prompt_only:
            return replace(partition, prompt_only=True)
    return partition


@dataclass(frozen=True)
class _MoEStepSlices:
    """MoE-only views of one verified ordinary scheduler step."""

    context: object
    parent: HostTokenPartition
    prefix: HostTokenPartition | None
    suffix: HostTokenPartition


_current_moe_slice: ContextVar[tuple | None] = ContextVar(
    "_current_moe_slice", default=None
)


def _ordinary_moe_slices(rows: int, *, mixed: bool) -> _MoEStepSlices | None:
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if (
        type(rows) is not int
        or not 2 <= rows <= 8192
        or not is_forward_context_available()
    ):
        return None
    context = get_forward_context()
    modes = (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
    if (
        context.cudagraph_runtime_mode not in modes
        or getattr(context, "ubatch_slices", None) is not None
        or _current_moe_slice.get() is not None
    ):
        return None
    proof = getattr(context, "host_token_partition", None)
    if (
        not isinstance(proof, HostTokenPartition)
        or not proof.ordinary_moe_spans
        or proof.physical_rows != rows
        or proof.decode_query != 1
        or proof.prompt_only
        or proof.ordinary_moe_decode_rows is None
    ):
        return None
    decode = proof.ordinary_moe_decode_rows
    prefill = proof.logical_rows - decode
    if prefill <= 0:
        return None
    if proof.padding_rows and not (
        context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        or (
            context.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and context.skip_compiled
        )
    ):
        return None
    if not mixed:
        if not proof.padding_rows or (
            decode and proof.logical_rows > ORDINARY_MOE_SHORT_A16_MAX_ROWS
        ):
            return None
        logical = proof.logical_rows
        return _MoEStepSlices(
            context, proof, None, HostTokenPartition(logical, decode, logical, 1)
        )
    if not decode or proof.logical_rows <= ORDINARY_MOE_SHORT_A16_MAX_ROWS:
        return None
    prefix = HostTokenPartition(decode, decode, decode, 1)
    return _MoEStepSlices(
        context, proof, prefix, HostTokenPartition(prefill, 0, prefill, 1)
    )


def mixed_moe_slices(rows: int) -> _MoEStepSlices | None:
    return _ordinary_moe_slices(rows, mixed=True)


def padded_moe_slices(rows: int) -> _MoEStepSlices | None:
    return _ordinary_moe_slices(rows, mixed=False)


@contextmanager
def mixed_moe_slice(slices: _MoEStepSlices, *, prefill: bool):
    """Activate one exact MoE row span and retain the whole attention context."""
    assert _current_moe_slice.get() is None
    current = _ordinary_moe_slices(
        slices.parent.physical_rows, mixed=slices.prefix is not None
    )
    assert current is not None and current.context is slices.context
    assert current.parent is slices.parent
    assert (current.prefix, current.suffix) == (slices.prefix, slices.suffix)
    proof = slices.suffix if prefill else slices.prefix
    assert proof is not None
    token = _current_moe_slice.set((slices, proof))
    try:
        yield
    finally:
        _current_moe_slice.reset(token)


def active_mixed_moe_partition() -> HostTokenPartition | None:
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    active = _current_moe_slice.get()
    if active is None or not is_forward_context_available():
        return None
    slices, proof = active
    context = get_forward_context()
    if (
        context is slices.context
        and getattr(context, "host_token_partition", None) is slices.parent
        and context.cudagraph_runtime_mode
        in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
    ):
        return proof
    return None


def active_mixed_moe_rows(rows: int) -> HostTokenPartition | None:
    proof = active_mixed_moe_partition()
    return proof if proof is not None and rows == proof.logical_rows else None


def _ordinary_moe_spans(runner, step, batch, partition) -> int | None:
    """Verify live query offsets and the scheduler's per-request phase flags."""
    import numpy as np

    reqs = tuple(batch.req_ids)
    count = len(reqs)
    if (
        not batch.has_prefill
        or count == 0
        or count != len(set(reqs))
        or count != batch.num_reqs
        or count != batch.num_reqs_after_padding
        or batch.fast_prefill is not None
        or batch.pcp is not None
        or batch.num_admitted_draft_tokens is not None
        or step.scheduled_encoder_inputs
        or set(reqs) != set(step.num_scheduled_tokens)
        or step.total_num_scheduled_tokens != partition.logical_rows
    ):
        return None
    counts = batch.num_scheduled_tokens
    starts = batch.query_start_loc_np
    flags = batch.is_prefilling_np, batch.prefill_runs_as_decode_np
    if (
        any(
            type(a) is not np.ndarray or a.shape != (length,) or a.dtype.kind != "i"
            for a, length in ((counts, count), (starts, count + 1))
        )
        or any(
            type(a) is not np.ndarray or a.shape != (count,) or a.dtype.kind != "b"
            for a in flags
        )
        or int(starts[0]) != 0
        or int(starts[-1]) != partition.logical_rows
        or tuple(map(int, counts))
        != tuple(step.num_scheduled_tokens[req] for req in reqs)
        or not np.array_equal(np.diff(starts), counts)
    ):
        return None
    is_prefill, prefill_decode = flags
    one_row = counts == 1
    if np.any(prefill_decode & ~(one_row & is_prefill)):
        return None
    decode_flags = ~is_prefill | prefill_decode
    decode = int(decode_flags.sum())
    if (
        np.any(decode_flags & ~one_row)
        or not decode_flags[:decode].all()
        or decode_flags[decode:].any()
    ):
        return None
    fresh = one_row & is_prefill & ~prefill_decode
    if fresh.any():
        original = (
            _ordinary_short_prompt_only(runner, step, batch)
            if not decode
            else _ordinary_fresh_rows(runner, step, batch, reqs, fresh)
        )
        if not original:
            return None
    if decode == partition.logical_rows:
        return None
    return decode


def _ordinary_fresh_rows(runner, step, batch, reqs, fresh) -> bool:
    """Prove ambiguous first-token requests are original prompts."""
    import numpy as np

    states = runner.req_states
    prompt = states.prompt_len.np
    if type(prompt) is not np.ndarray or prompt.ndim != 1 or prompt.dtype.kind != "i":
        return False
    arrays = (
        batch.idx_mapping_np,
        batch.num_computed_tokens_np,
        batch.num_computed_prefill_tokens_np,
        batch.prefill_len_np,
    )
    if any(
        type(a) is not np.ndarray or a.shape != (len(reqs),) or a.dtype.kind != "i"
        for a in arrays
    ):
        return False
    cached = step.scheduled_cached_reqs
    if len(cached.req_ids) != len(cached.num_computed_tokens):
        return False
    starts = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    if len(starts) != len(cached.req_ids):
        return False
    for new in step.scheduled_new_reqs:
        if new.req_id in starts:
            return False
        starts[new.req_id] = new.num_computed_tokens
    indices, computed, prefill_computed, limits = arrays
    for position in np.flatnonzero(fresh):
        req = reqs[position]
        idx = int(indices[position])
        if (
            not 0 <= idx < len(prompt)
            or states.req_id_to_index[req] != idx
            or states.index_to_req_id[idx] != req
            or int(computed[position]) != 0
            or int(prefill_computed[position]) != 0
            or starts.get(req) != 0
            or min(int(prompt[idx]), int(limits[position])) < 1
        ):
            return False
    return True


_preparing_mixed_decode_rows: ContextVar[tuple[int, int] | None] = ContextVar(
    "_preparing_mixed_decode_rows", default=None
)


@contextmanager
def prepare_mixed_decode_rows(rows: int, query: int):
    """Prepare a declared A16 program without fabricating a scheduler step."""
    from vllm.forward_context import is_forward_context_available

    assert _preparing_mixed_decode_rows.get() is None
    assert (
        not is_forward_context_available()
        and not torch.cuda.is_current_stream_capturing()
    )
    assert type(rows) is int and 1 <= rows < 128 and query == 1
    token = _preparing_mixed_decode_rows.set((rows, query))
    try:
        yield
    finally:
        _preparing_mixed_decode_rows.reset(token)


def preparing_mixed_decode_rows(rows: int, query: int) -> bool:
    return _preparing_mixed_decode_rows.get() == (rows, query)


def ordinary_moe_admitted(config) -> bool:
    """The opt-in raw MoE step: no speculative decoding and an explicit flag."""
    import os

    return (
        config.speculative_config is None
        and config.model_config is not None
        and config.model_config.hf_text_config.model_type == "nemotron_h_puzzle"
        and os.getenv("VLLM_B12X_BOLT_MIXED_DECODE") == "1"
    )


def ordinary_moe_requires_raw_step(config, proof, runtime_mode) -> bool:
    """Use the existing raw-model path only for a verified special step."""
    from vllm.config import CUDAGraphMode

    if (
        runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
        or proof is None
        or (runtime_mode == CUDAGraphMode.NONE and proof.padding_rows)
        or not proof.ordinary_moe_spans
        or not 0 < proof.logical_rows <= proof.physical_rows <= 8192
        or not ordinary_moe_admitted(config)
    ):
        return False
    compilation = config.compilation_config
    if (
        getattr(compilation, "use_breakable_cudagraph", False)
        or compilation.use_inductor_graph_partition
    ):
        return False
    decode = proof.ordinary_moe_decode_rows
    if decode is None:
        return False
    prefill = proof.logical_rows - decode
    if proof.padding_rows and proof.logical_rows <= ORDINARY_MOE_SHORT_A16_MAX_ROWS:
        return prefill > 0
    if decode:
        return (
            1 <= decode <= ORDINARY_MOE_SHORT_A16_MAX_ROWS
            and prefill > ORDINARY_MOE_SHORT_A16_MAX_ROWS
        )
    return proof.padding_rows > 0 and prefill > 0


ORDINARY_MOE_SHORT_A16_MAX_ROWS = 128


def ordinary_moe_short_a16(rows: int) -> bool:
    """Select the initial A16 cutover for verified ordinary prefill work."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if type(rows) is not int or not 1 <= rows <= ORDINARY_MOE_SHORT_A16_MAX_ROWS:
        return False
    if not is_forward_context_available():
        return False
    context = get_forward_context()
    if (
        context.cudagraph_runtime_mode
        not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
        or getattr(context, "ubatch_slices", None) is not None
    ):
        return False
    proof = getattr(context, "host_token_partition", None)
    if (
        not isinstance(proof, HostTokenPartition)
        or not proof.ordinary_contains_prefill
        or proof.decode_query != 1
    ):
        return False
    scoped = _current_moe_slice.get()
    if scoped is None:
        return proof.logical_rows == proof.physical_rows == rows
    slices, active = scoped
    return (
        slices.parent is proof
        and (active is slices.prefix or active is slices.suffix)
        and active_mixed_moe_rows(rows) is active
    )
