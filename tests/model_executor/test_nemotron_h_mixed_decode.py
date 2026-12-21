# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NemotronH mixed A16 decode hook (VLLM_B12X_BOLT_MIXED_DECODE, on by default)
under torch.compile: the add-RMSNorm stays in the compiled graph, and one opaque
custom op runs the MoE block on its output, through the dispatcher eagerly or,
when the dispatcher declines the call, through the ordinary mixer."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch._dynamo.backends.registry import lookup_backend

from vllm.config import (
    CompilationMode,
    CUDAGraphMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Dispatch:
    """Stands in for MixedDecodeDispatch: declines while compiling, as it does."""

    def __init__(self, accept):
        self.accept = accept
        self.calls = []
        self.inputs = []

    def __call__(self, layer, norm):
        if torch.compiler.is_compiling():
            return None
        self.calls.append(norm.shape[0])
        self.inputs.append(norm.clone())
        return norm * 3 if self.accept else None


class _Mixer(nn.Module):
    # No PRQ bolt_decode on the routed experts: the ordinary body runs the mixer.
    experts = SimpleNamespace(_quant_method=SimpleNamespace())

    def forward(self, x):
        return x * 2


def _layer(monkeypatch, accept):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.nemotron_h.common import model

    monkeypatch.setenv("VLLM_B12X_BOLT_MIXED_DECODE", "1")
    layer = model.NemotronHMoEDecoderLayer.__new__(model.NemotronHMoEDecoderLayer)
    nn.Module.__init__(layer)
    layer.mixer = _Mixer()
    layer.norm = RMSNorm(64, eps=1e-5)
    layer._mixed_bolt_decode = None
    # As __init__ does with the env set (absent before the custom op existed).
    register = getattr(layer, "_register_mixed_decode", None)
    if register is not None:
        register("model.layers.1")
    layer._mixed_bolt_decode = _Dispatch(accept)
    return layer.cuda()


@pytest.mark.parametrize("accept", [True, False])
def test_compiled_layer_runs_dispatcher_eagerly(monkeypatch, accept):
    config = VllmConfig()
    with set_current_vllm_config(config):
        layer = _layer(monkeypatch, accept)
        graphs = []

        def backend(gm, example_inputs):
            graphs.append(gm)
            return lookup_backend("aot_eager")(gm, example_inputs)

        compiled = torch.compile(layer, backend=backend, fullgraph=True)
        torch.manual_seed(0)
        hidden = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        norm, want_res = layer.norm(hidden.clone(), residual.clone())
        want = norm * 3 if accept else norm * 2
        with set_forward_context(None, config):
            out, res = compiled(hidden.clone(), residual.clone())
    # One opaque op, fed by the add-RMSNorm traced into the compiled graph.
    ops = [
        node
        for node in graphs[0].graph.nodes
        if node.op == "call_function" and "nemotron_h_mixed_decode" in str(node.target)
    ]
    assert len(ops) == 1 and ops[0].args[0].op != "placeholder"
    # The op gets the compiled add-RMSNorm output only.
    assert layer._mixed_bolt_decode.calls == [4]
    torch.testing.assert_close(layer._mixed_bolt_decode.inputs[0], norm)
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(res, want_res)


@pytest.mark.parametrize(
    "mode, graphs, admitted",
    [
        (CompilationMode.NONE, CUDAGraphMode.NONE, True),
        (CompilationMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY, True),
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.FULL_AND_PIECEWISE, True),
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.FULL_DECODE_ONLY, True),
        # The token-keyed FULL graph may also replay a prefill step.
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.FULL, False),
        (CompilationMode.NONE, CUDAGraphMode.FULL, False),
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.PIECEWISE, False),
        (CompilationMode.STOCK_TORCH_COMPILE, CUDAGraphMode.NONE, False),
    ],
)
def test_compile_guard(mode, graphs, admitted):
    from vllm.models.nemotron_h.common.mixed_decode_dispatch import compile_admitted

    compilation = SimpleNamespace(mode=mode, cudagraph_mode=graphs)
    assert compile_admitted(compilation) is admitted


def test_first_layer_without_residual_keeps_the_ordinary_body(monkeypatch):
    config = VllmConfig()
    with set_current_vllm_config(config):
        layer = _layer(monkeypatch, True)
        compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
        hidden = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        want = layer.norm(hidden.clone()) * 2
        with set_forward_context(None, config):
            out, res = compiled(hidden.clone(), None)
    assert layer._mixed_bolt_decode.calls == []
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(res, hidden)
