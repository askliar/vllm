# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Actual proposed host functions with explicit CPU allocation/device terminals."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe.router import gate_linear as gate
from vllm.model_executor.layers.fused_moe.router import gate_prefill as support


class TensorMetadata:
    """No numerical GPU claim: standalone metadata and output-lifetime service."""

    serial = 4096

    def __init__(self, shape, dtype, *, pointer=None, device="cuda:0"):
        self.shape, self.dtype, self.device = tuple(shape), dtype, torch.device(device)
        self.ndim, self.requires_grad, self.marker = len(shape), False, 0
        TensorMetadata.serial += 16
        self.pointer = pointer or TensorMetadata.serial
        self.contiguous = True

    def stride(self):
        return (self.shape[1], 1)

    def data_ptr(self):
        return self.pointer

    def is_contiguous(self):
        return self.contiguous

    def is_conj(self):
        return False

    def is_neg(self):
        return False

    def float(self):
        return TensorMetadata(self.shape, torch.float32, device=str(self.device))

    def t(self):
        return TensorMetadata(self.shape[::-1], self.dtype, pointer=self.pointer)


@pytest.fixture
def services(monkeypatch):
    import flashinfer.experimental.bolt.gemm.gate as api

    from vllm.model_executor.layers.fused_moe.router import bf16x3_router_gemm_rocm
    from vllm.model_executor.layers.quantization import modelopt_prq_prefill as policy

    s = NS(
        capture=False,
        proof=True,
        resource=(48, 48, 0),
        compiled=[],
        widths=[],
        runs=[],
        allocated=[],
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: s.capture)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(policy, "pure_prefill_proven", lambda rows: s.proof)
    monkeypatch.setattr(policy, "prefill_device_resource", lambda device: s.resource)
    monkeypatch.setattr(support.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(gate, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(bf16x3_router_gemm_rocm, "platform_supported", lambda: False)
    monkeypatch.setattr(
        gate,
        "current_platform",
        NS(
            is_cuda=lambda: False,
            is_rocm=lambda: False,
            is_device_capability=lambda cc: False,
            is_device_capability_family=lambda cc: False,
        ),
    )

    def base_init(layer, input_size, output_size, **kw):
        torch.nn.Module.__init__(layer)
        layer.weight = TensorMetadata((output_size, input_size), kw["params_dtype"])
        layer.bias = None if not kw["bias"] else object()
        layer.quant_method = (
            gate.UnquantizedLinearMethod() if kw["quant_config"] is None else object()
        )
        layer.return_bias = kw["return_bias"]
        layer.prefix = kw["prefix"]

    monkeypatch.setattr(gate.ReplicatedLinear, "__init__", base_init)
    monkeypatch.setattr(
        gate.ReplicatedLinear, "forward", lambda layer, x: ("fallback", None)
    )

    def compile(device, rows, *, n=256):
        s.compiled.append((device, rows))
        s.widths.append(n)

        def run(x, weight, out):
            s.runs.append((x, weight, out))
            out.marker = x.marker

        return run

    monkeypatch.setattr(api, "compile_prefill", compile)

    def empty(shape, **kw):
        value = TensorMetadata(shape, kw["dtype"], device=str(kw["device"]))
        s.allocated.append(value)
        return value

    monkeypatch.setattr(torch, "empty", empty)
    s.layer = lambda n=256, **kw: gate.GateLinear(
        4096, n, params_dtype=torch.float32, out_dtype=torch.float32, **kw
    )
    s.source = lambda rows=1024: TensorMetadata((rows, 4096), torch.bfloat16)
    return s


@pytest.mark.parametrize("rows", [1024, 8192])
@pytest.mark.parametrize("n", [256, 320, 384, 448, 512])
def test_actual_constructor_dispatch_and_functional_outputs(services, rows, n):
    s = services
    gl = s.layer(n=n)
    x = s.source(rows)
    original_weight = gl.weight
    x.marker = 7
    a, bias = gl(x)
    x2 = s.source(rows)
    x2.marker = 9
    b, _ = gl(x2)
    assert bias is None and a is not b and (a.marker, b.marker) == (7, 9)
    assert gl.weight is original_weight and all(r[1] is original_weight for r in s.runs)
    assert len(s.compiled) == 1 and len(gl._b12x_gate_prefill_programs) == 1
    assert s.widths == [n] and a.shape == (rows, n) and b.shape == (rows, n)
    assert not any(
        isinstance(v, TensorMetadata) for v in gl._b12x_gate_prefill_programs.values()
    )
    gl.return_bias = False
    assert gl(x2).marker == 9


@pytest.mark.parametrize(
    "reason",
    [
        "phase",
        "resource40",
        "green",
        "batch_invariant",
        "rows",
        "quantized",
        "bias",
        "dtype",
        "layout",
        "alignment",
        "grad",
        "optout",
        "compile",
    ],
)
def test_unsupported_returns_before_compile_or_output_allocation(
    services, monkeypatch, reason
):
    s = services
    gl = s.layer()
    x = s.source()
    if reason == "phase":
        s.proof = False
    elif reason == "resource40":
        s.resource = (40, 40, 0)
    elif reason == "green":
        s.resource = (40, 48, 123)
    elif reason == "batch_invariant":
        monkeypatch.setattr(support.envs, "VLLM_BATCH_INVARIANT", True)
    elif reason == "rows":
        x = s.source(8193)
    elif reason == "quantized":
        gl.is_unquantized = False
    elif reason == "bias":
        gl.bias = object()
    elif reason == "dtype":
        x.dtype = torch.float32
    elif reason == "layout":
        x.contiguous = False
    elif reason == "alignment":
        x.pointer += 1
    elif reason == "grad":
        x.requires_grad = True
    elif reason == "optout":
        gl._b12x_fp32_storage_bf16tc_prefill = False
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert support.gate_prefill(gl, x) is None
    assert not s.compiled and not s.allocated


def test_actual_warmup_collector_and_two_signatures(services):
    from vllm.model_executor.warmup.b12x_warmup import _collect_warmup_units

    s = services
    gl = s.layer()
    s.proof = False
    units = list(_collect_warmup_units(gl, (8192,), torch.bfloat16))
    assert len(units) == 1
    units[0].compile()
    assert [r for _, r in s.compiled] == [1024, 2048, 4096, 8192]
    assert not s.allocated and len(gl._b12x_gate_prefill_programs) == 4
    s.proof = s.capture = True
    for rows in (8192, 1024, 8192):
        assert support.gate_prefill(gl, s.source(rows)) is not None
    assert len(s.compiled) == 4
    support.close_gate_prefill(gl)
    assert not hasattr(gl, "_b12x_gate_prefill_programs")


def test_cold_capture_and_replaced_weight_are_rejected_before_jit(services):
    s = services
    gl = s.layer()
    x = s.source()
    s.capture = True
    with pytest.raises(RuntimeError, match="warmup"):
        support.gate_prefill(gl, x)
    assert not s.compiled and not s.allocated
    s.capture = False
    support.gate_prefill(gl, x)
    old = gl.weight
    gl.weight = TensorMetadata(old.shape, old.dtype)
    s.capture = True
    with pytest.raises(RuntimeError, match="weight changed"):
        support.gate_prefill(gl, x)
    assert len(s.compiled) == 1 and len(s.allocated) == 1
    s.capture = False
    support.gate_prefill(gl, x)
    assert len(s.compiled) == 2 and s.runs[-1][1] is gl.weight


def test_deferred_out_dtype_warmup(services):
    s = services
    gl = gate.GateLinear(4096, 256, params_dtype=torch.float32, out_dtype=None)
    unit = gl.b12x_warmup_provider.get_b12x_warmup_unit(gl, (8192,), torch.bfloat16)
    unit.compile()
    assert not s.compiled
    gl.set_out_dtype(torch.float32)
    unit.compile()
    assert len(s.compiled) == 4


def test_opaque_runtime_uses_current_context_alias_and_phase(services, monkeypatch):
    import vllm.forward_context as fc

    s = services
    gl = s.layer(prefix="test.gate")
    x = s.source()
    x.marker = 13
    out = TensorMetadata((1024, 256), torch.float32)
    name = gl._b12x_gate_op_name
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: NS(
            no_compile_layers={"test.gate": gl},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        ),
    )
    assert support._gate_dispatch(x, gl.weight, name, out) is None
    assert out.marker == 13 and len(s.runs) == 1
    fallback = []
    monkeypatch.setattr(torch, "mm", lambda a, w, *, out: fallback.append((a, w, out)))
    s.proof = False
    support._gate_dispatch(x, gl.weight, name, out)
    a, w, written = fallback[-1]
    assert a.dtype == torch.float32 and w.pointer == gl.weight.pointer
    assert written is out
    s.proof = True
    s.resource = (40, 40, 0)
    support._gate_dispatch(x, gl.weight, name, out)
    assert len(fallback) == 2
    stale = TensorMetadata(gl.weight.shape, gl.weight.dtype)
    with pytest.raises(RuntimeError, match="weight changed"):
        support._gate_dispatch(x, stale, name, out)
    assert len(s.runs) == 1


def test_existing_static_context_registration_and_duplicate(services, monkeypatch):
    import vllm.config as config

    s = services
    context = {}
    monkeypatch.setattr(
        config,
        "get_current_vllm_config_or_none",
        lambda: NS(
            compilation_config=NS(static_forward_context=context, splitting_ops=None)
        ),
    )
    gl = s.layer(prefix="unit.gate")
    assert context["unit.gate"] is gl
    with pytest.raises(ValueError, match="Duplicate Gate"):
        s.layer(prefix="unit.gate")


def test_real_dynamic_torchcompile_graph_keeps_opaque_op_and_fake_F32_shape(
    monkeypatch,
):
    """FX-only backend; no Inductor,C++/Triton/CuTe compilation or CUDA.

    SM121 admission is an explicit static metadata service; CPU dispatcher
    executes the actual op's original-FP32 fallback with no forward context.
    """
    import vllm.forward_context as fc

    monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(support.envs, "VLLM_BATCH_INVARIANT", False)
    # Dynamo initializes its device registry even for a CPU-only FX backend.
    # This explicit zero-device service performs no real CUDA enumeration.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    name = "vllm::b12x_gate_fp32_storage_prefill_out"
    library = None
    if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "CPU"):
        library = torch.library.Library("vllm", "IMPL", "CPU")
        library.impl("b12x_gate_fp32_storage_prefill_out", support._gate_dispatch)
    layer = object.__new__(gate.GateLinear)
    torch.nn.Module.__init__(layer)
    layer.weight = torch.nn.Parameter(torch.randn(256, 4096), requires_grad=False)
    layer.bias = None
    layer.out_dtype = torch.float32
    layer.is_unquantized = True
    layer._b12x_gate_compile_sm121 = True
    layer.prefix = "cpu.trace.gate"
    layer.return_bias = False
    layer._b12x_gate_op_name = support._encode_layer_name(layer.prefix)
    graphs = []
    symbolic_inputs = []

    def backend(gm, example_inputs):
        symbolic_inputs.extend(x for x in example_inputs if isinstance(x, torch.SymInt))
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=True)
    for rows in (2, 3, 5):
        x = torch.randn(rows, 4096, dtype=torch.bfloat16)
        actual = compiled(x)
        gold = torch.nn.functional.linear(x.float(), layer.weight)
        assert actual.shape == (rows, 256) and actual.dtype == torch.float32
        assert torch.equal(actual, gold)
    assert len(graphs) == 1
    ops = [
        n
        for n in graphs[0].graph.nodes
        if n.op == "call_function" and "b12x_gate" in str(n.target)
    ]
    assert len(ops) == 1 and "b12x_gate_fp32_storage_prefill_out" in str(ops[0].target)
    assert "data_ptr" not in graphs[0].code and "prefill_proven" not in graphs[0].code
    # Symbolic M survives fake inference, rather than freezing a traced row branch.
    assert symbolic_inputs


@pytest.mark.parametrize("n", [256, 320, 384, 448, 512])
def test_middle_warmup_and_capture_use_four_signatures_same_weight(services, n):
    from vllm.model_executor.warmup.b12x_warmup import _collect_warmup_units

    s = services
    gl = s.layer(n=n)
    original_weight = gl.weight
    s.proof = False
    units = list(_collect_warmup_units(gl, (8192,), torch.bfloat16))
    assert len(units) == 1
    units[0].compile()
    assert [r for _, r in s.compiled] == [1024, 2048, 4096, 8192]
    assert not s.allocated
    s.proof = s.capture = True
    outputs = [support.gate_prefill(gl, s.source(rows)) for rows in (2048, 4096, 2048)]
    assert all(out is not None for out in outputs)
    assert len({id(out) for out in outputs}) == 3
    assert len(s.compiled) == 4 and all(call[1] is original_weight for call in s.runs)
    assert gl.weight is original_weight
    support.close_gate_prefill(gl)
    assert not hasattr(gl, "_b12x_gate_prefill_programs")


@pytest.mark.parametrize("rows", [2048, 4096])
@pytest.mark.parametrize("n", [256, 320, 384, 448, 512])
def test_middle_gate_phase_and_resource_decline_before_allocate(services, rows, n):
    s = services
    gl = s.layer(n=n)
    s.proof = False
    assert support.gate_prefill(gl, s.source(rows)) is None
    s.proof = True
    s.resource = (40, 40, 0)
    assert support.gate_prefill(gl, s.source(rows)) is None
    assert not s.allocated and not s.compiled


@pytest.mark.parametrize("rows", [2048, 4096])
@pytest.mark.parametrize("n", [128, 576])
def test_middle_gate_invalid_width_keeps_existing_fallback(services, rows, n):
    s = services
    gl = s.layer(n=n)
    assert support.gate_prefill(gl, s.source(rows)) is None
    assert not s.allocated and not s.compiled
