# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Query-cache/startup contracts with explicit CPU host/owner services."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.quantization import (
    modelopt_block_quant_prefill as support,
)


@pytest.fixture
def services(monkeypatch):
    import flashinfer.experimental.bolt.preparation.device as device
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledQuery
    from flashinfer.experimental.bolt.preparation.types import DeviceIdentity

    from vllm.model_executor.layers.quantization import modelopt_prq_prefill as policy

    state = NS(
        capture=False,
        proof=True,
        ordinary=True,
        sm_count=48,
        owners=[],
        queries=[],
        detects=0,
    )

    def detect(dev):
        state.detects += 1
        return NS(
            identity=DeviceIdentity(
                "nvidia", (12, 1), state.sm_count, "CPU host metadata"
            )
        )

    monkeypatch.setattr(device, "detect_device", detect)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capture
    )
    monkeypatch.setattr(policy, "pure_prefill_proven", lambda rows: state.proof)
    monkeypatch.setattr(policy, "ordinary_prefill_device", lambda dev: state.ordinary)
    monkeypatch.setattr(
        policy,
        "prefill_device_resource",
        lambda dev: (
            (state.sm_count, state.sm_count, 0) if state.ordinary else (40, 48, 123)
        ),
    )

    class CPUOwner:
        def __init__(self, plan, weight, source):
            self.plan, self.weight = plan, weight
            self.identity = support._weight_identity(weight)
            self.closed = self.runs = 0
            state.owners.append(self)

        def validate(self, weight):
            if self.closed or self.identity != support._weight_identity(weight):
                raise RuntimeError("CPU owner detects changed weight")

        def run(self, source, api):
            self.validate(self.weight)
            self.runs += 1

        def close(self):
            self.closed += 1

    monkeypatch.setattr(support, "_Q8PrefillOwner", CPUOwner)

    def query(source, weight, **kw):
        state.queries.append(source.shape[0])
        assert kw == {"activation_mode": "a16"}
        return BlockscaledQuery(
            recipe="q8_0",
            num_tokens=source.shape[0],
            in_features=weight.in_features,
            padded_in_features=weight.in_features,
            out_features=weight.out_features,
            activation_mode="a16",
            global_scale_kind="none",
        )

    state.api = NS(query_from_call=query)

    def source(rows, k):
        return NS(shape=(rows, k), dtype=torch.bfloat16, device=torch.device("cpu"))

    state.source = source
    monkeypatch.setattr(support.torch, "zeros", lambda shape, **kw: source(*shape))

    def layer(up=False):
        n, k = (4096, 1024) if up else (1024, 4096)
        # Tiny descriptor storage is ONLY a metadata service; no weight math.
        w = NS(
            codec="q8_0",
            seed_layout="block_major",
            in_features=k,
            out_features=n,
            values=torch.empty(1, dtype=torch.uint8),
            metadata=torch.empty(1, dtype=torch.uint8),
        )
        return NS(
            prefix="model.mixer." + ("fc2_latent_proj" if up else "fc1_latent_proj"),
            b12x_block_weight=w,
        )

    state.layer = layer
    return state


@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("sm_count", [40, 48])
def test_q8_startup_prepares_all_supported_rows_then_capture_reuses(
    services, up, sm_count
):
    s = services
    layer = s.layer(up)
    s.sm_count = sm_count
    s.proof = False  # Genuine startup has no serving HostTokenPartition.
    support.warm_q8_latent_prefill(layer, s.api, (8192,), torch.bfloat16)
    expected_rows = (1024, 2048, 4096, 8192)
    assert len(s.owners) == len(expected_rows)
    assert all(o.runs == 1 for o in s.owners)
    assert len({id(o.weight) for o in s.owners}) == 1
    assert len(layer._b12x_q8_prefill_owners) == len(expected_rows)
    s.proof = s.capture = True
    for rows in (*expected_rows, *reversed(expected_rows)):
        o = support.q8_latent_prefill_owner(
            layer, s.source(rows, layer.b12x_block_weight.in_features), s.api
        )
        assert o in s.owners
    assert len(s.owners) == len(expected_rows) and s.detects == 1
    support.close_q8_latent_prefill(layer)
    assert all(o.closed == 1 for o in s.owners)
    assert not hasattr(layer, "_b12x_q8_prefill_owners")


@pytest.mark.parametrize(
    "reason",
    ["mixed", "green", "other_row", "other_prefix", "wrong_orientation", "bias"],
)
def test_q8_normal_declines_without_preparation(services, reason):
    s = services
    layer = s.layer()
    rows = 1024
    bias = None
    if reason == "mixed":
        s.proof = False
    elif reason == "green":
        s.ordinary = False
    elif reason == "other_row":
        rows = 8193
    elif reason == "other_prefix":
        layer.prefix = "model.other"
    elif reason == "wrong_orientation":
        layer.prefix = "model.fc2_latent_proj"
    elif reason == "bias":
        bias = torch.ones(1)
    assert (
        support.q8_latent_prefill_owner(layer, s.source(rows, 4096), s.api, bias=bias)
        is None
    )
    assert not s.owners


@pytest.mark.parametrize(
    "resource,expected",
    [
        ((40, 40, 0), True),
        ((48, 48, 0), True),
        ((40, 48, 123), False),
        ((40, 40, 123), False),
        ((48, 40, 0), False),
        (None, False),
    ],
)
def test_q8_ordinary_resource_is_projection_local(
    services, monkeypatch, resource, expected
):
    from vllm.model_executor.layers.quantization import modelopt_prq_prefill as policy

    monkeypatch.setattr(policy, "prefill_device_resource", lambda dev: resource)
    assert support._q8_ordinary_prefill_device(torch.device("cpu")) is expected


def test_q8_cached_mutation_and_cold_capture_fail_closed(services):
    s = services
    layer = s.layer()
    s.capture = True
    with pytest.raises(RuntimeError):
        support.q8_latent_prefill_owner(layer, s.source(1024, 4096), s.api)
    s.capture = False
    support.q8_latent_prefill_owner(layer, s.source(1024, 4096), s.api)
    layer.b12x_block_weight.values.add_(1)
    with pytest.raises(RuntimeError):
        support.q8_latent_prefill_owner(layer, s.source(8192, 4096), s.api)
    assert len(s.owners) == 1


def test_q8_query_cache_is_bounded_without_evicting_live_owners(services, monkeypatch):
    from dataclasses import replace

    from flashinfer.experimental.bolt.preparation.types import FrozenMapping

    s = services
    layer = s.layer()
    for rows in (1024, 2048, 4096, 8192):
        support.q8_latent_prefill_owner(layer, s.source(rows, 4096), s.api)
    query = s.api.query_from_call
    monkeypatch.setattr(
        s.api,
        "query_from_call",
        lambda *a, **kw: replace(
            query(*a, **kw), codegen=FrozenMapping({"split_k_atomic": True})
        ),
    )
    with pytest.raises(RuntimeError, match="query set changed"):
        support.q8_latent_prefill_owner(layer, s.source(1024, 4096), s.api)
    assert len(s.owners) == len(layer._b12x_q8_prefill_owners) == 4
    assert not any(o.closed for o in s.owners)


def test_q8_teardown_attempts_every_cached_owner(services, monkeypatch):
    s = services
    layer = s.layer()
    support.warm_q8_latent_prefill(layer, s.api, (8192,), torch.bfloat16)

    def failing_close():
        s.owners[0].closed += 1
        raise RuntimeError("CPU close failure")

    monkeypatch.setattr(s.owners[0], "close", failing_close)
    with pytest.raises(RuntimeError, match="CPU close failure"):
        support.close_q8_latent_prefill(layer)
    assert all(o.closed == 1 for o in s.owners)
    assert not hasattr(layer, "_b12x_q8_prefill_owners")


@pytest.fixture
def real_join_layer(monkeypatch):
    """Real model layer; replace only external parallel/platform services."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import utils
    from vllm.models.nemotron_h.common.latent_output_join import Q8LatentOutputLinear
    from vllm.platforms.interface import UnspecifiedPlatform

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(utils, "current_platform", UnspecifiedPlatform())

    def build(k=8, n=16, **kwargs):
        layer = Q8LatentOutputLinear(
            k,
            n,
            params_dtype=torch.float32,
            disable_tp=True,
            prefix="model.layers.21.mixer.fc2_latent_proj",
            **kwargs,
        )
        with torch.no_grad():
            layer.weight.copy_(torch.arange(n * k).reshape(n, k) / (n * k))
            if layer.bias is not None:
                layer.bias.copy_(torch.arange(n) / n)
        return layer

    return build


@pytest.mark.parametrize("return_bias", [False, True])
@pytest.mark.parametrize("skip_bias_add", [False, True])
def test_output_join_preserves_real_linear_fallback(
    real_join_layer, monkeypatch, return_bias, skip_bias_add
):
    """Residual-None and unqualified joined calls preserve linear/tuple semantics."""
    import torch.nn.functional as functional
    from vllm.utils import b12x

    monkeypatch.setattr(b12x, "get_b12x_blockscaled", lambda: None)
    layer = real_join_layer(return_bias=return_bias, skip_bias_add=skip_bias_add)
    x = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 24
    residual = torch.full((3, 16), 0.25)
    expected = functional.linear(x, layer.weight, None if skip_bias_add else layer.bias)
    ordinary = layer(x)
    joined = layer(x, residual=residual)
    if return_bias:
        assert torch.equal(ordinary[0], expected)
        assert torch.equal(joined[0], residual + expected)
        assert ordinary[1] is joined[1] is (layer.bias if skip_bias_add else None)
    else:
        assert torch.equal(ordinary, expected)
        assert torch.equal(joined, residual + expected)
    assert layer.prefix == "model.layers.21.mixer.fc2_latent_proj"
    assert set(layer.state_dict()) == {"weight", "bias"}
    assert not layer.accumulates_residual


@pytest.fixture
def real_q8_join_layer(real_join_layer, monkeypatch):
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockQuantLinearWeight
    from vllm.model_executor.layers.quantization import modelopt_prq_prefill as policy

    layer = real_join_layer(1024, 4096, bias=False)
    layer.b12x_block_weight = BlockQuantLinearWeight(
        torch.empty((4096, 1024), dtype=torch.uint8),
        torch.empty((32, 4096, 2), dtype=torch.uint8),
        1024,
        4096,
        codec="q8_0",
    )
    # The resource service is metadata-only; no CUDA operation is allowed here.
    monkeypatch.setattr(policy, "prefill_device_resource", lambda device: (48, 48, 0))
    return layer


@pytest.mark.parametrize(
    "logical,decode,physical,full,expected",
    [
        (8192, 0, 8192, False, True),
        (1024, 0, 1024, False, True),
        (2048, 0, 2048, False, True),
        (4096, 0, 4096, False, True),
        (2048, 8, 2048, False, False),
        (4096, 0, 4096, True, False),
        (2047, 0, 2048, False, False),
        (1536, 0, 1536, False, False),
        (8, 8, 8, False, False),
        (8192, 8, 8192, False, False),
        (8191, 0, 8192, False, False),
        (8192, 0, 8192, True, False),
    ],
)
def test_output_join_marker_tracks_actual_host_partition(
    real_q8_join_layer, logical, decode, physical, full, expected
):
    """Decode/mixed/padding/FULL never acquire the residual-consuming marker."""
    from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.quantization.utils.phase_split import (
        HostTokenPartition,
    )

    layer = real_q8_join_layer
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        host_token_partition=HostTokenPartition(logical, decode, physical, 1),
        cudagraph_runtime_mode=CUDAGraphMode.FULL if full else CUDAGraphMode.NONE,
    )
    assert not layer.accumulates_residual
    with set_current_vllm_config(VllmConfig()), override_forward_context(context):
        assert layer.accumulates_residual is expected
    assert not layer.accumulates_residual


@pytest.mark.parametrize(
    "field",
    [
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "enable_expert_parallel",
        "use_sequence_parallel_moe",
    ],
)
def test_output_join_rejects_unqualified_topology(real_q8_join_layer, field):
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    if field == "use_sequence_parallel_moe":
        config.parallel_config.all2all_backend = "allgather_reducescatter"
        config.parallel_config.enable_expert_parallel = True
        config.parallel_config.tensor_parallel_size = 2
        config.parallel_config.data_parallel_size = 2
        assert config.parallel_config.use_sequence_parallel_moe
    else:
        setattr(
            config.parallel_config, field, True if field.startswith("enable") else 2
        )
    with set_current_vllm_config(config):
        assert not support._q8_output_join_topology(real_q8_join_layer)


def test_output_join_cold_capture_fails_before_preparation(
    real_q8_join_layer, monkeypatch
):
    """An eligible cold capture cannot accidentally compile or allocate an owner."""
    from vllm.config import VllmConfig, set_current_vllm_config

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    source = torch.empty((8192, 1024), dtype=torch.bfloat16)
    shared = torch.empty((8192, 4096), dtype=torch.bfloat16)
    with set_current_vllm_config(VllmConfig()):
        with pytest.raises(RuntimeError, match="requires an exact eager call"):
            support.q8_latent_output_join_owner(
                real_q8_join_layer, source, shared, None, warmup=True
            )
    assert "_b12x_q8_output_join_owners" not in vars(real_q8_join_layer)


# Provided output and guardless dynamic graph contracts. These CPU tests
# use explicit external metadata services; they do not launch GPU work.
from dataclasses import replace
from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledQuery
from flashinfer.experimental.bolt.moe.nemotron_h_prefill import plan_q8_latent_output_join
from flashinfer.experimental.bolt.preparation.types import DeviceIdentity
from vllm.config import VllmConfig, CUDAGraphMode, set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.quantization.utils.phase_split import HostTokenPartition

DEVICE = DeviceIdentity("nvidia", (12, 1), 48, "CPU metadata service")


@pytest.mark.parametrize("rows", [1024, 2048, 4096, 8192])
def test_provided_join_has_distinct_output_descriptor(rows):
    q = BlockscaledQuery(
        recipe="q8_0",
        num_tokens=rows,
        in_features=1024,
        padded_in_features=1024,
        out_features=4096,
        activation_mode="a16",
        global_scale_kind="none",
    )
    a = plan_q8_latent_output_join(q, device_identity=DEVICE)
    b = plan_q8_latent_output_join(
        replace(q, output_mode="provided"), device_identity=DEVICE
    )
    assert (
        a is not None
        and b is not None
        and a.query != b.query
        and a.invocation == b.invocation
    )
    assert a.query.output_mode == "functional" and b.query.output_mode == "provided"


def test_provided_fake_mutates_only_out():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from flashinfer.experimental.bolt.gemm.blockscaled._ops import _out_q8_post_bf16_join as op

    with FakeTensorMode():
        x = torch.empty((8192, 1024), dtype=torch.bfloat16)
        v = torch.empty((4096, 1024), dtype=torch.uint8)
        s = torch.empty((32, 4096, 2), dtype=torch.uint8)
        shared = torch.empty((8192, 4096), dtype=torch.bfloat16)
        out = torch.empty_like(shared)
        assert op(x, v, s, shared, out, None, 0) is None
    assert [
        a.name
        for a in op._opoverload._schema.arguments
        if a.alias_info is not None and a.alias_info.is_write
    ] == ["out"]


def context(c, rows=2, decode=0, mode=CUDAGraphMode.NONE):
    return ForwardContext(
        no_compile_layers=c.compilation_config.static_forward_context,
        attn_metadata={},
        slot_mapping={},
        host_token_partition=HostTokenPartition(rows, decode, rows, 1),
        cudagraph_runtime_mode=mode,
    )


def register(layer, c):
    with set_current_vllm_config(c):
        support.register_q8_latent_output_join(layer)
    assert layer._b12x_q8_output_join_compiled_capable
    return layer.b12x_block_weight


def test_model_identity_and_close(real_q8_join_layer):
    c = VllmConfig()
    bank = register(real_q8_join_layer, c)
    with override_forward_context(context(c)):
        assert (
            support._compiled_q8_join_layer(
                real_q8_join_layer.prefix, bank.values, bank.metadata
            )
            is real_q8_join_layer
        )
        with pytest.raises(RuntimeError, match="another model"):
            support._compiled_q8_join_layer(
                real_q8_join_layer.prefix, bank.values.clone(), bank.metadata
            )
        support.close_q8_latent_prefill(real_q8_join_layer)
        with pytest.raises(RuntimeError, match="invalidated"):
            support._compiled_q8_join_layer(
                real_q8_join_layer.prefix, bank.values, bank.metadata
            )


def test_duplicate_prefix_rejected(real_q8_join_layer, real_join_layer):
    c = VllmConfig()
    register(real_q8_join_layer, c)
    other = real_join_layer(1024, 4096, bias=False)
    other.b12x_block_weight = real_q8_join_layer.b12x_block_weight
    with set_current_vllm_config(c), pytest.raises(ValueError, match="Duplicate"):
        support.register_q8_latent_output_join(other)


@pytest.mark.parametrize("alias", ["source", "shared"])
def test_out_alias_rejected(real_q8_join_layer, alias):
    x = torch.empty((2, 1024), dtype=torch.bfloat16)
    shared = torch.empty((2, 4096), dtype=torch.bfloat16)
    if alias == "shared":
        out = shared
    else:
        storage = torch.empty(8192, dtype=torch.bfloat16)
        x = storage[:2048].view(2, 1024)
        out = storage.view(2, 4096)
    with pytest.raises(ValueError, match="alias"):
        support._validate_q8_join_out(real_q8_join_layer, x, shared, out)


def test_phase_not_memoized_after_global_config_exits(real_q8_join_layer):
    from vllm.config import get_current_vllm_config_or_none

    c = VllmConfig()
    register(real_q8_join_layer, c)
    assert get_current_vllm_config_or_none() is None
    for decode, mode, want in [
        (0, CUDAGraphMode.NONE, True),
        (8, CUDAGraphMode.NONE, False),
        (0, CUDAGraphMode.FULL, False),
        (0, CUDAGraphMode.NONE, True),
    ]:
        with override_forward_context(context(c, 8192, decode, mode)):
            assert support.q8_latent_output_join_enabled(real_q8_join_layer) is want


def test_no_split_with_capture_declines(real_q8_join_layer):
    c = VllmConfig()
    c.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    c.compilation_config.splitting_ops = None
    with set_current_vllm_config(c):
        support.register_q8_latent_output_join(real_q8_join_layer)
    assert not real_q8_join_layer._b12x_q8_output_join_compiled_capable


def test_cold_capture_never_prepares(real_q8_join_layer, monkeypatch):
    c = VllmConfig()
    register(real_q8_join_layer, c)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = torch.empty((8192, 1024), dtype=torch.bfloat16)
    shared = torch.empty((8192, 4096), dtype=torch.bfloat16)
    out = torch.empty_like(shared)
    with set_current_vllm_config(c), pytest.raises(RuntimeError, match="exact eager"):
        support.q8_latent_output_join_owner(
            real_q8_join_layer,
            x,
            shared,
            None,
            warmup=True,
            out=out,
            prepared_only=True,
        )
    assert "_b12x_q8_output_join_owners" not in vars(real_q8_join_layer)


@pytest.mark.parametrize("order", [(1024, 8192, 1024), (8192, 1024, 8192)])
def test_real_fullgraph_and_backend_created_before_registration(
    real_q8_join_layer, monkeypatch, order
):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.compilation.backends import VllmBackend, split_graph
    from vllm.compilation.partition_rules import (
        should_split,
        inductor_partition_rule_context,
    )

    # Dynamo enumerates interfaces even for CPU/Fake. This explicit external CPU
    # service reports zero CUDA devices; Driver/JIT/init guards remain denied.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    c = VllmConfig()
    c.compilation_config.backend = "eager"
    c.compilation_config.splitting_ops = []
    c.compilation_config.use_inductor_graph_partition = False
    backend = VllmBackend(c, use_aot_compile=False)
    register(real_q8_join_layer, c)
    assert backend.compilation_config is c.compilation_config
    assert support._Q8_JOIN_SPLITTING_OP in backend.compilation_config.splitting_ops
    graphs = []

    def capture(gm, args, **kwargs):
        graphs.append(gm)
        return gm.forward

    class Tail(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x, shared):
            if self.layer.accumulates_residual:
                out = self.layer(x, residual=shared)
            else:
                out = self.layer(x)
                out = (shared + out[0], out[1])
            return out[0]

    compiled = torch.compile(
        Tail(real_q8_join_layer),
        backend=capture,
        fullgraph=True,
        dynamic=True,
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    with FakeTensorMode(allow_non_fake_inputs=True):
        for rows in order:
            x = torch.empty((rows, 1024), dtype=torch.bfloat16)
            shared = torch.empty((rows, 4096), dtype=torch.bfloat16)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(shared, 0)
            out = compiled(x, shared)
            assert out.shape == shared.shape and out.dtype == torch.bfloat16
    assert len(graphs) == 1
    assert (
        sum(
            n.op == "call_function" and "q8_latent_output_join_out" in str(n.target)
            for n in graphs[0].graph.nodes
        )
        == 1
    )
    (call,) = [
        n
        for n in graphs[0].graph.nodes
        if n.op == "call_function" and "q8_latent_output_join_out" in str(n.target)
    ]
    assert len(call.args) == 6 and call.args[-1] == real_q8_join_layer.prefix
    assert all(isinstance(arg, torch.fx.Node) for arg in call.args[:-1])
    split, parts = split_graph(graphs[0], backend.compilation_config.splitting_ops)
    assert sum(item.is_splitting_graph for item in parts) == 1
    with inductor_partition_rule_context(backend.compilation_config.splitting_ops):
        assert (
            support._Q8_JOIN_SPLITTING_OP
            in torch._inductor.config.custom_should_partition_ops
        )


def test_unsplit_capture_uses_phase_invariant_base_plan(
    real_q8_join_layer, monkeypatch
):
    from flashinfer.experimental.bolt.gemm import blockscaled
    from vllm.utils import b12x

    c = VllmConfig()
    bank = register(real_q8_join_layer, c)
    q = BlockscaledQuery(
        recipe="q8_0",
        num_tokens=8192,
        in_features=1024,
        padded_in_features=1024,
        out_features=4096,
        activation_mode="a16",
    )
    base = blockscaled.plan(q)
    real_q8_join_layer.b12x_block_plan = base
    calls = []

    class CPUBackend:
        def mm(self, source, weight, *, plan, bias):
            assert weight is bank and plan is base and bias is None
            calls.append(plan)
            return torch.zeros((source.shape[0], 4096), dtype=source.dtype)

    monkeypatch.setattr(b12x, "get_b12x_blockscaled", lambda: CPUBackend())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = torch.ones((8192, 1024), dtype=torch.bfloat16)
    shared = torch.ones((8192, 4096), dtype=torch.bfloat16)
    out = torch.empty_like(shared)
    with override_forward_context(context(c, 8192)):
        support._run_compiled_q8_join(
            x, shared, out, bank.values, bank.metadata, real_q8_join_layer.prefix
        )
    assert calls == [base] and torch.equal(out, shared)
    assert "_b12x_q8_output_join_owners" not in vars(real_q8_join_layer)


def test_same_prefix_other_model_anchor_is_rejected(
    real_q8_join_layer, real_join_layer
):
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockQuantLinearWeight

    a = VllmConfig()
    bank = register(real_q8_join_layer, a)
    other = real_join_layer(1024, 4096, bias=False)
    other.b12x_block_weight = BlockQuantLinearWeight(
        bank.values.clone(), bank.metadata.clone(), 1024, 4096, codec="q8_0"
    )
    b = VllmConfig()
    other_bank = register(other, b)
    with override_forward_context(context(b)):
        with pytest.raises(RuntimeError, match="another model"):
            support._compiled_q8_join_layer(other.prefix, bank.values, bank.metadata)
        assert (
            support._compiled_q8_join_layer(
                other.prefix, other_bank.values, other_bank.metadata
            )
            is other
        )


def test_registered_bank_mutation_fails_closed(real_q8_join_layer):
    c = VllmConfig()
    bank = register(real_q8_join_layer, c)
    bank.values.zero_()
    with (
        override_forward_context(context(c)),
        pytest.raises(RuntimeError, match="bank changed"),
    ):
        support._compiled_q8_join_layer(
            real_q8_join_layer.prefix, bank.values, bank.metadata
        )


def test_missing_warmed_provided_role_cannot_prepare(real_q8_join_layer, monkeypatch):
    from flashinfer.experimental.bolt.gemm import blockscaled
    from flashinfer.experimental.bolt.preparation import device
    from flashinfer.experimental.bolt.preparation.device import DetectedDevice

    c = VllmConfig()
    register(real_q8_join_layer, c)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(device, "detect_device", lambda dev: DetectedDevice(0, DEVICE))
    x = torch.empty((8192, 1024), dtype=torch.bfloat16)
    shared = torch.empty((8192, 4096), dtype=torch.bfloat16)
    out = torch.empty_like(shared)
    with (
        override_forward_context(context(c, 8192)),
        pytest.raises(RuntimeError, match="startup-warmed"),
    ):
        support.q8_latent_output_join_owner(
            real_q8_join_layer, x, shared, blockscaled, out=out, prepared_only=True
        )
    assert "_b12x_q8_output_join_owners" not in vars(real_q8_join_layer)


def test_q8_split_one_owns_no_workspace():
    from flashinfer.experimental.bolt.gemm.blockscaled import _preparation as prep

    for rows in (1024, 2048, 4096, 8192):
        q = BlockscaledQuery(
            recipe="q8_0",
            num_tokens=rows,
            in_features=1024,
            padded_in_features=1024,
            out_features=4096,
            activation_mode="a16",
        )
        for mode in ("functional", "provided"):
            plan = plan_q8_latent_output_join(
                replace(q, output_mode=mode), device_identity=DEVICE
            )
            assert prep._workspace_bytes(plan.query, plan.override) == 0
            assert prep._owned_bytes(plan.query, plan.override) == 0


@pytest.mark.parametrize("capacity", [1024, 2048, 4096, 8192])
def test_selected_rows_provided_warm_at_both_capacities(
    real_q8_join_layer, monkeypatch, capacity
):
    from types import SimpleNamespace

    c = VllmConfig()
    register(real_q8_join_layer, c)
    seen = []

    def owner(layer, source, shared, api, **kw):
        assert kw["warmup"]
        out = kw.get("out")
        seen.append((source.shape[0], kw["warmup_mask_m"], out is not None))
        return SimpleNamespace(run=lambda *a, **k: None)

    monkeypatch.setattr(support, "q8_latent_output_join_owner", owner)
    support.warm_q8_latent_output_join(
        real_q8_join_layer, None, (capacity,), torch.bfloat16
    )
    expected = [
        (r, mask_m, provided)
        for r in (1024, 2048, 4096, 8192)
        if r <= capacity
        for mask_m in (False, True)
        for provided in (False, True)
    ]
    assert seen == expected
    for rows in (1024, 2048, 4096, 8192):
        with override_forward_context(context(c, rows)):
            assert support.q8_latent_output_join_enabled(real_q8_join_layer)


@pytest.mark.parametrize("sm_count", [40, 48])
def test_q8_input_regime_load_hook_and_existing_warm_provider(
    services, monkeypatch, sm_count
):
    from flashinfer.experimental.bolt.moe import nemotron_h_prefill
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledQuery
    from vllm.model_executor.layers.quantization import modelopt_block_quant as dense
    from vllm.model_executor import utils

    s = services
    s.sm_count = sm_count
    layer = s.layer()
    layer.weight = torch.empty(1, dtype=torch.uint8)
    layer.bias = None
    packed = layer.b12x_block_weight
    query = BlockscaledQuery(
        recipe="q8_0",
        num_tokens=8192,
        in_features=4096,
        padded_in_features=4096,
        out_features=1024,
        activation_mode="a16",
    )
    generic = NS(handle=11, token_counts=(1, 8, 8192))
    selected = NS(handle=12, token_counts=(1, 8, 1024, 8191, 8192))
    config = NS(
        scheduler_config=NS(max_num_batched_tokens=8192, max_num_scheduled_tokens=None),
        compilation_config=NS(cudagraph_capture_sizes=[1, 8]),
    )
    calls = []

    def factory(actual, **kw):
        assert actual is query and kw["exact_m"] == (1, 8)
        assert kw["device_identity"].sm_count == sm_count
        calls.append("factory")
        return selected

    monkeypatch.setattr(
        nemotron_h_prefill, "plan_q8_latent_input_regimes", factory, raising=False
    )
    monkeypatch.setattr(dense, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        dense, "get_b12x_blockscaled", lambda: NS(pack_weight=lambda *a, **k: packed)
    )
    monkeypatch.setattr(
        dense, "plan_b12x_blockscaled", lambda *a, **k: (query, generic)
    )
    monkeypatch.setattr(
        dense, "register_q8_latent_output_join", lambda obj: calls.append("register")
    )
    monkeypatch.setattr(
        utils, "replace_parameter", lambda obj, name, value: setattr(obj, name, value)
    )
    method = object.__new__(dense.ModelOptBlockQuantLinearMethod)
    method.codec, method.is_embedding = "q8_0", False
    method.process_weights_after_loading(layer)
    assert layer.b12x_block_plan is selected
    assert layer.b12x_block_weight is packed and layer.b12x_warmup_provider is method
    assert calls == ["factory", "register"] and s.detects == 1
    warm = []
    monkeypatch.setattr(method, "apply", lambda obj, x: warm.append(x.shape[0]))
    monkeypatch.setattr(
        dense,
        "warm_q8_latent_prefill",
        lambda obj, api, rows, dtype: warm.append(("ordinary", rows)),
    )
    monkeypatch.setattr(
        dense,
        "warm_q8_latent_output_join",
        lambda obj, api, rows, dtype: warm.append(("joined", rows)),
    )
    unit = method.get_b12x_warmup_unit(layer, (1, 8), torch.bfloat16)
    unit.compile()
    assert warm[:5] == [1, 8, 1024, 8191, 8192]
    assert warm[5:] == [
        ("ordinary", selected.token_counts),
        ("joined", selected.token_counts),
    ]
    assert calls == ["factory", "register"]  # No replanning in the warm provider.


@pytest.mark.parametrize(
    "case",
    [
        "old_api",
        "declined",
        "green",
        "sm_other",
        "fc2",
        "other_prefix",
        "bias",
        "codec",
        "shape",
        "capacity",
    ],
)
def test_q8_input_regime_load_declines_preserve_original_plan(
    services, monkeypatch, case
):
    from dataclasses import replace
    from flashinfer.experimental.bolt.moe import nemotron_h_prefill
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledQuery
    from vllm.model_executor.layers.quantization import modelopt_block_quant as dense

    s = services
    layer = s.layer()
    layer.bias = None
    query = BlockscaledQuery(
        recipe="q8_0",
        num_tokens=8192,
        in_features=4096,
        padded_in_features=4096,
        out_features=1024,
        activation_mode="a16",
    )
    config = NS(
        scheduler_config=NS(max_num_batched_tokens=8192, max_num_scheduled_tokens=None),
        compilation_config=NS(cudagraph_capture_sizes=[1, 8]),
    )
    original = object()
    calls = []

    def factory(*args, **kwargs):
        calls.append(kwargs)
        return None if case == "declined" else object()

    monkeypatch.setattr(
        nemotron_h_prefill, "plan_q8_latent_input_regimes", factory, raising=False
    )
    if case == "old_api":
        monkeypatch.delattr(nemotron_h_prefill, "plan_q8_latent_input_regimes")
    if case == "green":
        s.ordinary = False
    if case == "sm_other":
        s.sm_count = 32
    if case == "fc2":
        layer.prefix = "model.mixer.fc2_latent_proj"
    if case == "other_prefix":
        layer.prefix = "model.mixer.other"
    if case == "bias":
        layer.bias = torch.empty(1)
    if case == "codec":
        query = replace(query, recipe="nvfp4")
    if case == "shape":
        query = replace(query, out_features=4096)
    if case == "capacity":
        query = replace(query, num_tokens=512)
    assert (
        dense._q8_latent_input_regime_plan(layer, query, original, config) is original
    )
    assert len(calls) == (case == "declined")
    assert s.detects == (case == "declined")


@pytest.mark.parametrize("capacity", [1024, 8192, 16384])
@pytest.mark.parametrize("sm_count", [40, 48])
def test_q8_input_regime_actual_fi_vllm_planner_seam(services, capacity, sm_count):
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockscaledQuery, plan_regimes
    from flashinfer.experimental.bolt.moe import nemotron_h_prefill
    from vllm.model_executor.layers.quantization import modelopt_block_quant as dense

    if not hasattr(nemotron_h_prefill, "plan_q8_latent_input_regimes"):
        pytest.skip("optional FI planner is absent in this older installation")
    s = services
    s.sm_count = sm_count
    layer = s.layer()
    query = BlockscaledQuery(
        recipe="q8_0",
        num_tokens=capacity,
        in_features=4096,
        padded_in_features=4096,
        out_features=1024,
        activation_mode="a16",
    )
    config = NS(
        scheduler_config=NS(
            max_num_batched_tokens=capacity, max_num_scheduled_tokens=None
        ),
        compilation_config=NS(cudagraph_capture_sizes=[1, 8]),
    )
    generic = plan_regimes(query, exact_m=(1, 8))
    actual = dense._q8_latent_input_regime_plan(layer, query, generic, config)
    assert s.detects == 1
    # Since FI 1343980a7 the planner also serves physical40 and 2K/4K rows.
    assert actual is not generic
    resolved = actual._assemble(actual.variants, None)
    for rows in (0, 1, 8, 43, 1023, 1024, 2048, 4096, capacity - 1, capacity):
        if rows > capacity:
            continue
        child = resolved.resolve_rows(rows)
        selected = rows in (1024, 2048, 4096, 8192)
        assert bool(child.invocation) == selected
        if selected:
            assert child.query.expected_m == child.query.num_tokens == rows
        if selected and sm_count == 48 and rows in (1024, 8192):
            assert child.override.split_k == 1 and child.override.tile_m == 64
            assert child.invocation["q8_b_smem_layout"] == "sw32_v1"
            assert child.invocation["private_q8_math_warps_v258"] == (1, 8, 1)
        else:
            assert child.query.num_tokens >= rows
    assert actual.variants[1] is not None and actual.variants[8] is not None
