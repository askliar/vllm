# SPDX-License-Identifier: Apache-2.0
"""Model-local Q8 output join with explicit compiled per-step dispatch."""

import torch
import vllm.forward_context as _context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import (
    modelopt_block_quant_prefill as _support,
)


class Q8LatentOutputLinear(ReplicatedLinear):
    @property
    def accumulates_residual(self):
        if torch.compiler.is_compiling():
            return getattr(self, "_b12x_q8_output_join_compiled_capable", False)
        if not _context.is_forward_context_available():
            return False
        rows = getattr(
            _context.get_forward_context().host_token_partition, "logical_rows", None
        )
        if type(rows) is not int or rows not in _support._Q8_OUTPUT_JOIN_ROWS:
            return False
        return _support.q8_latent_output_join_enabled(self)

    def forward(self, x, residual=None):
        if residual is None:
            return ReplicatedLinear.forward(self, x)
        if torch.compiler.is_compiling():
            # No row-dependent Python branch: vLLM reuses one guardless graph.
            out = x.new_empty((x.shape[0], self.output_size))
            weight = self.b12x_block_weight
            torch.ops.vllm.q8_latent_output_join_out(
                x,
                residual,
                out,
                weight.values,
                weight.metadata,
                self.prefix,
            )
            return (out, None) if self.return_bias else out
        from vllm.utils.b12x import get_b12x_blockscaled

        api = get_b12x_blockscaled()
        owner = None
        if api is not None and x.ndim == residual.ndim == 2:
            owner = _support.q8_latent_output_join_owner(
                self, x, residual, api, bias=self.bias
            )
        if owner is not None:
            output = owner.run(x, api, shared=residual)
            return (output, None) if self.return_bias else output
        ordinary = ReplicatedLinear.forward(self, x)
        if isinstance(ordinary, tuple):
            return (residual + ordinary[0], *ordinary[1:])
        return residual + ordinary
