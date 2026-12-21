# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host proof of a step's decode/prefill row partition.

Model Runner V2 publishes a `HostTokenPartition` on the forward context for
unpartitioned steps without scheduled drafts. Layers that select a
prefill-only kernel use it as an exact proof that a call holds no decode rows;
row counts or device scalars alone are not a proof.
"""

from dataclasses import dataclass
from numbers import Integral

import torch


@dataclass(frozen=True)
class HostTokenPartition:
    """Unpadded input-row partition from a non-speculative runner step."""

    logical_rows: int
    decode_rows: int
    physical_rows: int
    decode_query: int

    @property
    def prefill_rows(self) -> int:
        return self.logical_rows - self.decode_rows

    @property
    def padding_rows(self) -> int:
        return self.physical_rows - self.logical_rows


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
    return host_token_partition(
        input_batch.num_scheduled_tokens,
        input_batch.num_tokens,
        input_batch.num_tokens_after_padding,
        runner.decode_query_len,
    )
