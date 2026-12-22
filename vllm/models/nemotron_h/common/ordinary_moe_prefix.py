# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident exact A16 prefix graph for the ordinary split layer."""

from dataclasses import dataclass

import torch

from vllm.model_executor.layers.quantization.utils.phase_split import (
    prepare_mixed_decode_rows,
)
from vllm.utils.b12x import B12xWarmupUnit

from .mixed_decode_dispatch import decode_stream_resource
from .ordinary_moe_step import _prefix_entry, _ready, _run_prefix

_RESOURCE = 48, 48, 0


@dataclass
class _ExactPrefixGraph:
    graph: torch.cuda.CUDAGraph
    hidden: torch.Tensor
    residual: torch.Tensor
    outputs: tuple
    entry: object
    execution: object
    streams: tuple

    def matches(self, execution, entry, main, side, latent):
        return (
            self.execution is execution
            and self.entry is entry
            and self.streams == (main, side, latent)
        )

    def replay(self, hidden, residual):
        main = torch.cuda.current_stream(hidden.device)
        if (
            main != self.streams[0]
            or hidden.shape != self.hidden.shape
            or residual.shape != self.residual.shape
        ):
            raise RuntimeError(
                "ordinary A16 replay received a different stream or row extent"
            )
        self.hidden.copy_(hidden)
        self.residual.copy_(residual)
        self.graph.replay()
        hidden.copy_(self.hidden)
        residual.copy_(self.residual)
        hidden_out, carried = self.outputs
        return (
            hidden_out,
            residual if carried.data_ptr() == self.residual.data_ptr() else carried,
        )


class OrdinaryMoEPrefixWarmup:
    def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
        dispatcher = layer._b12x_mixed_prefix_dispatch
        if dispatcher is None or output_dtype != torch.bfloat16:
            return B12xWarmupUnit(
                "ordinary mixed A16 prefix", (type(self), id(layer)), lambda: None
            )
        widths = tuple(
            rows
            for rows in sorted(dispatcher.runtime.graph_sizes)
            if 1 <= rows < 128
            and rows <= dispatcher.runtime.decode_capacity
            and dispatcher.row_policy(_RESOURCE[0], rows) is not None
        )

        def prepare():
            self._run(layer, widths, finalize=False)

        def finalize():
            from flashinfer.experimental.bolt.preparation._measurement import (
                no_compilation,
            )

            with no_compilation():
                self._run(layer, widths, finalize=True)

        return B12xWarmupUnit(
            "ordinary mixed A16 prefix",
            (type(self), id(layer)),
            prepare,
            finalize=finalize if widths else None,
        )

    @staticmethod
    def _run(layer, widths, *, finalize):
        dispatcher = layer._b12x_mixed_prefix_dispatch
        runtime = dispatcher.runtime
        main = torch.cuda.current_stream(runtime.device)
        if decode_stream_resource(main, runtime.device) != _RESOURCE:
            return
        for rows in widths:
            tactic = dispatcher.row_policy(_RESOURCE[0], rows)
            if tactic.full_programmatic is None and (
                rows != 1
                or tactic.early_prq1_pack
                or tactic.prq1_whole_fc1
                or tactic.prq1_whole_fc2
                or tactic.routed_grid_size is not None
            ):
                continue
            streams = dispatcher._stream_pair(
                _RESOURCE, separate_latent=tactic.separate_latent_stream
            )
            if streams is None or any(
                stream == main for stream in streams if stream is not None
            ):
                continue
            side, latent = streams
            hidden = torch.zeros(
                (rows, 4096), device=runtime.device, dtype=torch.bfloat16
            )
            residual = torch.zeros_like(hidden)
            key = _RESOURCE, rows
            execution = dispatcher.executions.get(key)
            with prepare_mixed_decode_rows(rows, runtime.decode_query):
                if execution is None:
                    execution = dispatcher._prepare(layer, hidden, tactic, main, side)
                    if execution is None:
                        continue
                _run_prefix(
                    dispatcher,
                    layer,
                    hidden,
                    residual,
                    execution,
                    main,
                    side,
                    latent,
                    capturing=False,
                )
                ready = _prefix_entry(runtime, execution, rows)
                if not _ready(runtime, ready):
                    continue
                dispatcher.executions[key] = execution
                if not finalize or rows in layer._b12x_mixed_prefix_graphs:
                    continue
                main.synchronize()
                hidden.zero_()
                residual.zero_()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=main):
                    outputs = _run_prefix(
                        dispatcher,
                        layer,
                        hidden,
                        residual,
                        execution,
                        main,
                        side,
                        latent,
                        capturing=True,
                    )
                layer._b12x_mixed_prefix_graphs[rows] = _ExactPrefixGraph(
                    graph,
                    hidden,
                    residual,
                    outputs,
                    ready,
                    execution,
                    (main, side, latent),
                )
