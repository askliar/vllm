# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real native query/Plan contracts; explicit CPU preparation/body services."""

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels.linear.nvfp4 import b12x as consumer
from vllm.model_executor.kernels.linear.nvfp4 import b12x_prefill as support


def relu2_layer_source(services, rows):
    layer, source = layer_source(services, n=4096, k=5376, rows=rows)
    layer.prefix = "model.layers.39.mixer.shared_experts.down_proj"
    layer.tp_size, layer.bias = 1, None
    layer.b12x_native_shared_prefill_a4 = True
    layer._prq_relu2_down_prefill = True
    return layer, source


def cuda_relu2_activation():
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    act = object.__new__(ReLUSquaredActivation)
    torch.nn.Module.__init__(act)
    act._forward_method = act.forward_cuda
    return act


def _lookup_validation_owners(services):
    _, api, _, _ = services
    layer, source = relu2_layer_source(services, 1024)
    support.warm_shared_prefill(layer, api, 1024)
    transform = support.select_shared_relu2_input_transform(
        layer, source, cuda_relu2_activation()
    )
    owners = tuple(layer._b12x_shared_prefill_owners.values())
    plain = next(o for o in owners if o.workspace_owner is None)
    fused = next(o for o in owners if o.workspace_owner is plain)
    return layer, source, transform, plain, fused


def _lookup_validation_mutation(layer, plain, fused, mutation):
    if mutation == "weight":
        layer.b12x_nvfp4_packed_weight.values.add_(1)
    elif mutation == "activation":
        fused.activation_scale.add_(1)
    elif mutation == "weight_owner":
        from copy import copy

        layer.b12x_nvfp4_packed_weight = copy(layer.b12x_nvfp4_packed_weight)
        assert layer.b12x_nvfp4_packed_weight is not fused.weight
    elif mutation == "activation_owner":
        layer._b12x_shared_prefill_activation_scale = fused.activation_scale.clone()
    elif mutation == "child_closed":
        fused.closed = True
    elif mutation == "parent_closed":
        plain.closed = True
    elif mutation == "parent_prepared":
        object.__setattr__(
            plain.plan,
            "_prepared",
            NS(
                state=plain.plan.prepared.state,
                selection=plain.plan.prepared.selection,
                closed=False,
            ),
        )
    else:
        raise AssertionError(mutation)


@pytest.mark.parametrize(
    "mutation",
    [
        "weight",
        "activation",
        "weight_owner",
        "activation_owner",
        "child_closed",
        "parent_closed",
        "parent_prepared",
    ],
)
def test_lookup_validation_default_keeps_mutation_failures(services, mutation):
    state, api, _, _ = services
    layer, source, transform, plain, fused = _lookup_validation_owners(services)
    before = len(state.body_calls)
    _lookup_validation_mutation(layer, plain, fused, mutation)
    try:
        with pytest.raises(RuntimeError):
            support.shared_prefill_owner(layer, source, api, input_transform=transform)
        assert len(state.body_calls) == before
    finally:
        support.close_shared_prefill(layer)


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize(
    "mutation",
    [
        "weight",
        "activation",
        "weight_owner",
        "activation_owner",
        "child_closed",
        "parent_closed",
        "parent_prepared",
    ],
)
def test_lookup_validation_internal_run_rejects_before_mm(
    services, mutation, capturing
):
    state, api, _, _ = services
    layer, source, transform, plain, fused = _lookup_validation_owners(services)
    before = len(state.body_calls)
    _lookup_validation_mutation(layer, plain, fused, mutation)
    state.capturing = capturing
    try:
        with pytest.raises(RuntimeError):
            support.apply_shared_relu2(layer, source, api, input_transform=transform)
        assert len(state.body_calls) == before
    finally:
        state.capturing = False
        support.close_shared_prefill(layer)


def test_lookup_validation_internal_checks_each_execution_and_preserves_default(
    services, monkeypatch
):
    state, api, _, _ = services
    layer, source, transform, plain, fused = _lookup_validation_owners(services)
    calls = []
    original = support._SharedPrefillOwner.validate

    def validate(owner, *args, **kwargs):
        calls.append(owner)
        return original(owner, *args, **kwargs)

    monkeypatch.setattr(support._SharedPrefillOwner, "validate", validate)
    try:
        assert (
            support.shared_prefill_owner(layer, source, api, input_transform=transform)
            is fused
        )
        assert calls == [plain, fused, plain]  # Existing default lookup contract.
        for _ in range(2):
            calls.clear()
            before = len(state.body_calls)
            support.apply_shared_relu2(layer, source, api, input_transform=transform)
            assert calls == [fused, plain]  # Both validated anew before each mm.
            assert len(state.body_calls) == before + 1
        calls.clear()
        owner = support.shared_prefill_owner(layer, source, api)
        owner.run(source, api)
        assert calls == [plain, plain]  # Unfused path is unchanged.
    finally:
        support.close_shared_prefill(layer)


@pytest.mark.parametrize("value", [0, 1, None, "false"])
def test_lookup_validation_option_is_internal_exact_bool(services, value):
    _, api, _, _ = services
    layer, source = relu2_layer_source(services, 1024)
    with pytest.raises(TypeError, match="must be bool"):
        support.shared_prefill_owner(layer, source, api, _validate_on_lookup=value)


@pytest.mark.parametrize("rows", [1024, 8192])
def test_relu2_warm_capture_borrows_one_normal_packet(services, monkeypatch, rows):
    state, api, _, _ = services
    layer, source = relu2_layer_source(services, rows)
    act = cuda_relu2_activation()
    support.warm_shared_prefill(layer, api, rows)
    owners = layer._b12x_shared_prefill_owners
    plain = [
        o
        for k, o in owners.items()
        if not isinstance(k, tuple) and o.plan.query.num_tokens == rows
    ][0]
    fused = [
        o
        for k, o in owners.items()
        if isinstance(k, tuple) and o.plan.query.num_tokens == rows
    ][0]
    assert fused.workspace_owner is plain
    assert fused.plan.query.workspace_nbytes == plain.required > 0
    assert plain.plan.prepared.state.workspace is None
    assert fused.plan.prepared.state.workspace is None
    assert fused.plan.query.expected_m == plain.plan.query.expected_m == rows
    assert fused.plan.query.output_mode == plain.plan.query.output_mode == "provided"
    count = len(state.sessions)
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    assert (
        kernel.select_relu2_input_transform(layer, source, act)
        == "relu2_cuda_then_bf16_v1"
    )
    # Hot identity proof avoids inspect on both selector and execution calls.
    import inspect

    monkeypatch.setattr(
        inspect,
        "unwrap",
        lambda value: (_ for _ in ()).throw(AssertionError("hot unwrap")),
    )
    import vllm.model_executor.layers.quantization.utils.prq_caller_outputs as caller

    out = torch.empty((rows, 4096), dtype=torch.bfloat16)
    monkeypatch.setattr(caller, "shared_output", lambda weight, operand: out)
    state.capturing = True
    value = kernel.apply_with_input_transform(
        layer, source, input_transform="relu2_cuda_then_bf16_v1"
    )
    assert value.data_ptr() == out.data_ptr() and len(state.sessions) == count
    assert state.body_calls[-1][0].data_ptr() == source.data_ptr()
    assert state.body_calls[-1][2]["workspace"] is support._A4_ARENAS[source.device][0]
    assert state.body_calls[-1][2]["out"] is out
    support.close_shared_prefill(layer)
    assert all(s.closed == 1 for s in state.sessions)
    with pytest.raises(RuntimeError, match="closed"):
        fused.validate(
            layer.b12x_nvfp4_packed_weight, activation_scale=fused.activation_scale
        )


@pytest.mark.parametrize(
    "reason",
    ["TP", "bias", "Up", "phase", "A16", "disabled", "mixed", "green", "compile", "2K"],
)
def test_relu2_selector_declines_before_skip_or_prepare(services, monkeypatch, reason):
    state, _, _, _ = services
    layer, source = relu2_layer_source(services, 2048 if reason == "2K" else 1024)
    if reason == "TP":
        layer.tp_size = 2
    elif reason == "bias":
        layer.bias = torch.ones(1)
    elif reason == "Up":
        layer.prefix = layer.prefix.replace("down_proj", "up_proj")
    elif reason == "phase":
        layer.b12x_nvfp4_a16_max_tokens = 8
    elif reason == "A16":
        layer.b12x_native_shared_prefill_a4 = False
    elif reason == "disabled":
        layer._prq_relu2_down_prefill = False
    elif reason == "mixed":
        state.proof = False
    elif reason == "green":
        state.resource = (40, 48, 7)
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert (
        support.select_shared_relu2_input_transform(
            layer, source, cuda_relu2_activation()
        )
        is None
    )
    assert not state.sessions and not state.body_calls


def test_relu2_activation_identity_and_batched_flattening(services):
    state, api, _, _ = services
    layer, source = relu2_layer_source(services, 1024)
    support.warm_shared_prefill(layer, api, 1024)
    act = cuda_relu2_activation()
    transform = support.select_shared_relu2_input_transform(
        layer, source.view(2, 512, 5376), act
    )
    assert transform == "relu2_cuda_then_bf16_v1"
    output = support.apply_shared_relu2(
        layer, source.view(2, 512, 5376), api, input_transform=transform
    )
    assert output.shape == (2, 512, 4096)
    other = cuda_relu2_activation()
    with pytest.raises(RuntimeError, match="dispatch changed"):
        support.select_shared_relu2_input_transform(layer, source, other)
    act._forward_method = act.forward_native
    with pytest.raises(RuntimeError, match="dispatch changed"):
        support.apply_shared_relu2(layer, source, api, input_transform=transform)


def test_modelopt_plain_nvfp4_forwards_existing_mlp_selector_only():
    from vllm.model_executor.layers.quantization import modelopt

    method = object.__new__(modelopt.ModelOptLinearMethod)
    method.spec = NS(weight=modelopt.kNvfp4Static, activation=None)
    method.fmt = modelopt.FormatScheme()
    layer, source, act, output, calls = object(), object(), object(), object(), []
    method.kernel = NS(
        select_relu2_input_transform=lambda *args: calls.append(args) or "selected",
        apply_with_input_transform=lambda *args, **kw: calls.append((args, kw))
        or output,
    )
    assert method.select_relu2_input_transform(layer, source, act) == "selected"
    assert calls[-1] == (layer, source, act)
    assert (
        method.apply_with_input_transform(layer, source, input_transform="selected")
        is output
    )
    assert calls[-1] == ((layer, source), {"input_transform": "selected"})
    method.fmt = object()
    assert method.select_relu2_input_transform(layer, source, act) is None
    with pytest.raises(ValueError, match="format changed"):
        method.apply_with_input_transform(layer, source, input_transform="selected")


@pytest.fixture
def services(monkeypatch):
    import flashinfer.experimental.bolt.preparation as preparation
    import flashinfer.experimental.bolt.preparation.device as device
    from flashinfer.experimental.bolt.gemm import blockscaled as api
    from flashinfer.experimental.bolt.gemm.blockscaled._a16 import NVFP4LinearWeight
    from flashinfer.experimental.bolt.preparation.types import DeviceIdentity

    import vllm.model_executor.layers.quantization.modelopt_prq_prefill as policy

    state = NS(
        capturing=False,
        proof=True,
        resource=(48, 48, 0),
        body_calls=[],
        sessions=[],
        plans=[],
        requests=[],
        primed_refs=[],
        primed_output_refs=[],
        phase_rows=[],
        actual_phase_proof=policy.pure_prefill_proven,
    )
    identity = DeviceIdentity(
        vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="gb10"
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    monkeypatch.setattr(support, "_A4_ARENAS", {})

    def phase_proof(rows):
        state.phase_rows.append(rows)
        return state.proof

    monkeypatch.setattr(policy, "pure_prefill_proven", phase_proof)
    monkeypatch.setattr(
        policy, "ordinary_prefill_device", lambda dev: state.resource == (48, 48, 0)
    )
    monkeypatch.setattr(device, "detect_device", lambda dev: NS(identity=identity))

    class CPUSession:
        def __init__(self, **kwargs):
            self.closed = 0
            self.owners = []
            state.sessions.append(self)

        def prepare(self, requests):
            # Request/Plan are actual FI scalar types. Compilation and kernels
            # are deliberately not executed; only the callback/lifetime seam.
            for request in requests:
                state.requests.append((request.name, type(request.plan).__name__))
                plan = request.plan
                configured = plan.contract.configure(
                    plan.query, device=identity, override=plan.override, search=False
                )
                if plan.query.activation_mode == "a16":
                    assert plan.invocation["private_a16_n_fast_v185"] is True
                    assert plan.invocation["private_a16_warp_retile_v184"] is True
                    assert (
                        configured.default.tile_m,
                        configured.default.tile_n,
                        configured.default.tile_k,
                        configured.default.split_k,
                    ) == (32, 128, 64, 1)
                else:
                    assert plan.query.activation_mode == "quantized"
                    assert plan.query.activation_scale_available
                    assert configured.default.mode == "quantized"

                from flashinfer.experimental.bolt.gemm.blockscaled._preparation import _workspace_bytes

                quantized = plan.query.activation_mode == "quantized"
                needed = (
                    _workspace_bytes(plan.query, configured.default) if quantized else 0
                )

                def run(
                    source,
                    *args,
                    _mode=plan.query.activation_mode,
                    _query=plan.query,
                    _needed=needed,
                    **kwargs,
                ):
                    state.primed_refs.append(weakref.ref(source))
                    if _mode == "quantized":
                        arena = kwargs.pop("workspace")
                        assert arena is support._A4_ARENAS[source.device][0]
                        assert arena.numel() >= _needed > 0
                        scale = kwargs["activation_scale"]
                        assert scale.dtype == torch.float32 and torch.equal(
                            scale, torch.ones(1)
                        )
                        if _query.output_mode == "provided":
                            output = kwargs["out"]
                            assert (
                                tuple(output.shape)
                                == (source.shape[0], _query.out_features)
                                and output.dtype == source.dtype
                            )
                            state.primed_output_refs.append(weakref.ref(output))
                    else:
                        assert not kwargs

                workspace = (
                    torch.empty(needed, dtype=torch.uint8)
                    if quantized and plan.query.workspace_form == "owned"
                    else None
                )
                cpu_state = NS(run=run, workspace=workspace, required_workspace=needed)
                call = request.prepare_call(cpu_state)
                call.invoke()
                self.owners.extend(call.owners)
                object.__setattr__(
                    plan,
                    "_prepared",
                    NS(
                        state=cpu_state,
                        closed=False,
                        selection=NS(config=configured.default),
                    ),
                )
                state.plans.append(plan)

        def capture(self):
            return nullcontext()

        def close(self):
            self.closed += 1

    monkeypatch.setattr(preparation, "PreparationSession", CPUSession)

    def mm(source, weight, **kwargs):
        state.body_calls.append((source, weight, kwargs))
        output = kwargs.get("out")
        if output is not None:
            return output.fill_(1)
        return torch.ones((source.shape[0], weight.out_features), dtype=torch.bfloat16)

    monkeypatch.setattr(api, "mm", mm)
    monkeypatch.setattr(consumer, "_import_b12x_blockscaled", lambda: api)
    return state, api, NVFP4LinearWeight, identity


def layer_source(services, n=5376, k=4096, rows=8192):
    _, _, Weight, _ = services
    packed = Weight(
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((1,), dtype=torch.uint8),
        torch.ones(1),
        "multiplier",
        k,
        n,
    )
    layer = NS(
        prefix="model.layers.1.mixer.shared_experts.up_proj",
        b12x_nvfp4_packed_weight=packed,
        b12x_nvfp4_plan=NS(),
        b12x_nvfp4_plan_query=NS(num_tokens=16384),
        b12x_nvfp4_a16_max_tokens=None,  # no phase cutoff (vllm#68472)
        b12x_native_shared_prefill_a4=False,  # exercise the unchanged A16 opt-out
        weight=torch.empty((n, k // 2), dtype=torch.uint8),
    )
    source = torch.empty((rows, k), dtype=torch.bfloat16)
    return layer, source


@pytest.mark.parametrize("n,k", [(5376, 4096), (4096, 5376)])
@pytest.mark.parametrize("rows", [1024, 8192])
def test_actual_query_plan_current_flags_and_normal_consumer(
    services, monkeypatch, n, k, rows
):
    state, api, _, _ = services
    layer, source = layer_source(services, n, k, rows)
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    bias = torch.ones(n, dtype=torch.bfloat16)
    output = kernel.apply_weights(layer, source.view(1, rows, k), bias)
    assert output.shape == (1, rows, n) and torch.all(output == 2)
    owner = next(iter(layer._b12x_shared_prefill_owners.values()))
    assert owner.weight is layer.b12x_nvfp4_packed_weight
    assert owner.plan.query.num_tokens == rows and state.phase_rows == [rows]
    assert state.body_calls[-1][2]["plan"] is owner.plan
    assert state.body_calls[-1][2]["required_mode"] == "a16"
    assert len(state.sessions) == 1 and state.requests == [
        ("native_shared_prefill", "Plan")
    ]
    state.capturing = True
    kernel.apply_weights(layer, source)
    assert owner.captured and len(state.sessions) == 1
    support.close_shared_prefill(layer)
    assert state.sessions[0].closed == 1


@pytest.mark.parametrize("rows", [1024, 8192])
@pytest.mark.parametrize("reason", ["2K", "4K", "shape", "mixed", "green", "no_proof"])
def test_unqualified_calls_use_unchanged_default_mm(services, reason, rows):
    state, api, _, _ = services
    layer, source = layer_source(
        services,
        rows={"2K": 2048, "4K": 4096}.get(reason, rows),
        n=4096 if reason == "shape" else 5376,
    )
    if reason in ("mixed", "no_proof"):
        state.proof = False
    if reason == "green":
        state.resource = (40, 48, 123)
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    kernel.apply_weights(layer, source)
    assert not state.sessions
    assert state.body_calls[-1][2] == {
        "plan": layer.b12x_nvfp4_plan,
        "required_mode": "a16",
        "bias": None,
    }


@pytest.mark.parametrize("cold_identity", [True, False])
@pytest.mark.parametrize("rows", [1024, 8192])
def test_capture_miss_has_no_preparation_or_body(services, cold_identity, rows):
    state, api, _, identity = services
    layer, source = layer_source(services, rows=rows)
    if not cold_identity:
        layer._b12x_shared_prefill_device = identity
    state.capturing = True
    with pytest.raises(RuntimeError, match="eager"):
        support.shared_prefill_owner(layer, source, api)
    assert not state.sessions and not state.body_calls


@pytest.mark.parametrize("rows", [1024, 8192])
def test_original_weight_mutation_denied_before_body(services, rows):
    state, api, _, _ = services
    layer, source = layer_source(services, rows=rows)
    support.shared_prefill_owner(layer, source, api)
    layer.b12x_nvfp4_packed_weight.global_scale.add_(1)
    with pytest.raises(RuntimeError, match="weights changed"):
        support.shared_prefill_owner(layer, source, api)
    assert not state.body_calls
    assert state.sessions[0].closed == 0


@pytest.mark.parametrize("rows", [1024, 8192])
def test_primer_does_not_retain_large_source_or_output(services, rows):
    state, api, _, _ = services
    layer, source = layer_source(services, rows=rows)
    source_ref = weakref.ref(source)
    owner = support.shared_prefill_owner(layer, source, api)
    assert state.primed_refs[0]() is source
    del source
    gc.collect()
    assert source_ref() is None
    assert owner.session.owners[0] is layer.b12x_nvfp4_packed_weight
    assert not any(isinstance(value, torch.Tensor) for value in vars(owner).values())


@pytest.mark.parametrize("rows", [1024, 8192])
def test_real_host_partition_and_exact_warmed_capture_key(services, monkeypatch, rows):
    import vllm.forward_context as forward_context
    import vllm.model_executor.layers.quantization.modelopt_prq_prefill as policy
    from vllm.config import CUDAGraphMode
    from vllm.model_executor.layers.quantization.utils.phase_split import (
        host_token_partition,
    )

    state, api, _, _ = services
    proof = host_token_partition([rows // 2, rows // 2], rows, rows, 1)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: NS(
            host_token_partition=proof, cudagraph_runtime_mode=CUDAGraphMode.NONE
        ),
    )
    monkeypatch.setattr(policy, "pure_prefill_proven", state.actual_phase_proof)
    layer, source = layer_source(services, rows=rows)
    owner = support.shared_prefill_owner(layer, source, api)
    assert owner is not None and owner.plan.query.num_tokens == rows
    state.capturing = True
    assert support.shared_prefill_owner(layer, source, api) is owner
    other_rows = 8192 if rows == 1024 else 1024
    # A proof for this invocation cannot authorize a different row count.
    assert not state.actual_phase_proof(other_rows)
    proof = host_token_partition([other_rows], other_rows, other_rows, 1)
    other = torch.empty((other_rows, source.shape[1]), dtype=source.dtype)
    with pytest.raises(RuntimeError, match="exact eager"):
        support.shared_prefill_owner(layer, other, api)
    assert len(state.sessions) == 1 and not state.body_calls


@pytest.mark.parametrize("capacity", [4096, 8192])
def test_warmup_prepares_the_declared_owners_without_a_phase_proof(services, capacity):
    state, api, _, _ = services
    layer, _ = layer_source(services)
    state.proof = False
    support.warm_shared_prefill(layer, api, capacity)
    rows = [1024] + ([8192] if capacity >= 8192 else [])
    owners = layer._b12x_shared_prefill_owners
    assert sorted(o.plan.query.num_tokens for o in owners.values()) == rows
    assert len(state.sessions) == len(rows) and len(state.body_calls) == len(rows)
    assert not state.phase_rows
    # A proven serving call reuses the warmed owner.
    state.proof = True
    source = torch.empty((1024, 4096), dtype=torch.bfloat16)
    assert support.shared_prefill_owner(layer, source, api) in owners.values()
    assert len(state.sessions) == len(rows)


@pytest.mark.parametrize("n,k", [(5376, 4096), (4096, 5376)])
@pytest.mark.parametrize("rows", [1024, 8192])
def test_native_shared_a4_default_real_plan_unit_and_any_batch(services, n, k, rows):
    state, api, _, _ = services
    layer, source = layer_source(services, n, k, rows)
    del layer.b12x_native_shared_prefill_a4  # genuine default selection, no opt-in
    weight = layer.b12x_nvfp4_packed_weight
    before = tuple(
        getattr(weight, name) for name in ("values", "scale_mma", "global_scale")
    )
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    bias = torch.ones(n, dtype=torch.bfloat16)
    output = kernel.apply_weights(layer, source.view(2, rows // 2, k), bias)
    assert output.shape == (2, rows // 2, n) and torch.all(output == 2)
    owner = next(iter(layer._b12x_shared_prefill_owners.values()))
    assert owner.plan.query.activation_mode == "quantized"
    assert owner.activation_scale is layer._b12x_shared_prefill_activation_scale
    assert torch.equal(owner.activation_scale, torch.ones(1))
    assert owner.activation_scale.numel() * owner.activation_scale.element_size() == 4
    assert all(
        getattr(weight, name) is prior
        for name, prior in zip(("values", "scale_mma", "global_scale"), before)
    )
    assert state.body_calls[-1][2]["required_mode"] == "quantized"
    assert state.body_calls[-1][2]["activation_global_scale"] is owner.activation_scale
    state.capturing = True
    kernel.apply_weights(layer, source)
    assert len(state.sessions) == 1 and owner.captured
    support.close_shared_prefill(layer)
    assert state.sessions[0].closed == 1
    assert not hasattr(layer, "_b12x_shared_prefill_activation_scale")


def test_native_shared_a4_startup_warm_then_capture_has_no_prepare(services):
    state, api, _, _ = services
    layer, _ = layer_source(services)
    del layer.b12x_native_shared_prefill_a4
    state.proof = False
    support.warm_shared_prefill(layer, api, 8192)
    # Four exact owners plus the Up 8K live-capacity owner.
    assert len(state.sessions) == 5 and not state.phase_rows
    assert all(
        o.plan.query.activation_mode == "quantized"
        for o in layer._b12x_shared_prefill_owners.values()
    )
    state.proof = True
    state.capturing = True
    for rows in (1024, 2048, 4096, 8192):
        source = torch.empty((rows, 4096), dtype=torch.bfloat16)
        owner = support.shared_prefill_owner(layer, source, api)
        owner.run(source, api)
    assert len(state.sessions) == 5


def test_native_shared_a4_multiplier_mutation_declines_before_body(services):
    state, api, _, _ = services
    layer, source = layer_source(services)
    del layer.b12x_native_shared_prefill_a4
    owner = support.shared_prefill_owner(layer, source, api)
    owner.activation_scale.add_(1)
    with pytest.raises(RuntimeError, match="multiplier changed"):
        owner.run(source, api)
    assert not state.body_calls


@pytest.mark.parametrize("reason", ["rows", "mixed", "green", "shape", "nonshared"])
def test_native_shared_a4_default_preserves_unqualified_a16(services, reason):
    state, api, _, _ = services
    layer, source = layer_source(
        services,
        rows=8193 if reason == "rows" else 8192,
        n=4096 if reason == "shape" else 5376,
    )
    del layer.b12x_native_shared_prefill_a4
    if reason == "mixed":
        state.proof = False
    elif reason == "green":
        state.resource = (40, 48, 123)
    elif reason == "nonshared":
        layer.prefix = "model.layers.1.mixer.other_proj"
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    kernel.apply_weights(layer, source)
    assert not state.sessions
    assert state.body_calls[-1][2]["required_mode"] == "a16"
    assert not hasattr(layer, "_b12x_shared_prefill_activation_scale")


@pytest.mark.parametrize("configured", ["absent", "nomodel", True, False, 1])
def test_native_shared_a4_policy_is_cold_default_with_strict_optout(
    services, monkeypatch, configured
):
    state, api, _, _ = services
    layer, _ = layer_source(services)
    weight = layer.b12x_nvfp4_packed_weight
    hf = (
        NS()
        if configured == "absent"
        else NS(_b12x_native_shared_prefill_a4=configured)
    )
    model = None if configured == "nomodel" else NS(hf_config=hf)
    monkeypatch.setattr(
        consumer,
        "get_current_vllm_config",
        lambda: NS(model_config=model),
        raising=False,
    )
    # Explicit CPU tensor-preparation terminals: no native swizzle/packing.
    monkeypatch.setattr(
        consumer.B12xNvFp4LinearKernel, "process_weights_after_loading", lambda *a: None
    )
    monkeypatch.setattr(api, "pack_weight", lambda *a, **kw: weight)
    monkeypatch.setattr(
        consumer, "reuse_packed_weight_storage", lambda old, new: new, raising=False
    )
    layer.weight_scale, layer.weight_global_scale = (
        weight.scale_mma,
        weight.global_scale,
    )
    layer.b12x_nvfp4_plan_query = NS(
        recipe="nvfp4",
        in_features=weight.in_features,
        padded_in_features=weight.padded_in_features,
        out_features=weight.out_features,
        activation_mode="a16",
        activation_scale_available=False,
        global_scale_kind=weight.global_scale_kind,
        num_tokens=16384,
    )
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    kernel.config = None
    if type(configured) is int:
        with pytest.raises(ValueError, match="must be a bool"):
            kernel.process_weights_after_loading(layer)
    else:
        kernel.process_weights_after_loading(layer)
        assert layer.b12x_native_shared_prefill_a4 is (configured is not False)


def _exact_m_native(n, k, rows):
    # Down at every row count; Up only at 8192 rows (raster8 Up).
    return (n, k) == (4096, 5376) or ((n, k) == (5376, 4096) and rows == 8192)


@pytest.mark.parametrize("rows", [1024, 8192])
@pytest.mark.parametrize("n,k", [(5376, 4096), (4096, 5376)])
@pytest.mark.parametrize("a4", [False, True])
def test_native_down_exact_m_only_after_existing_guards(services, rows, n, k, a4):
    state, api, _, _ = services
    layer, source = layer_source(services, n, k, rows)
    layer.b12x_native_shared_prefill_a4 = a4
    owner = support.shared_prefill_owner(layer, source, api)
    assert owner.plan.query.expected_m == (
        rows if a4 and _exact_m_native(n, k, rows) else None
    )
    assert owner.plan.query.output_mode == (
        "provided" if a4 and _exact_m_native(n, k, rows) else "functional"
    )
    assert owner.weight is layer.b12x_nvfp4_packed_weight
    state.capturing = True
    assert support.shared_prefill_owner(layer, source, api) is owner
    owner.run(source, api)
    assert len(state.sessions) == 1
    assert state.body_calls[-1][2]["plan"] is owner.plan
    support.close_shared_prefill(layer)


def test_native_down_exact_m_warmup_separates_rows_and_reuses_in_capture(services):
    state, api, _, _ = services
    layer, _ = layer_source(services, 4096, 5376)
    del layer.b12x_native_shared_prefill_a4
    state.proof = False
    support.warm_shared_prefill(layer, api, 8192)
    owners = layer._b12x_shared_prefill_owners
    # Exact-M owners plus one live-capacity owner per row.
    exact = sorted(q.expected_m for q in owners if q.expected_m is not None)
    live = sorted(q.num_tokens for q in owners if q.expected_m is None)
    assert exact == live == [1024, 2048, 4096, 8192]
    assert len(state.sessions) == 8 and not state.phase_rows
    state.proof = True
    state.capturing = True
    for rows in (1024, 2048, 4096, 8192):
        source = torch.empty((rows, 5376), dtype=torch.bfloat16)
        owner = support.shared_prefill_owner(layer, source, api)
        assert owner.plan.query.expected_m == rows
        owner.run(source, api)
    assert len(state.sessions) == 8
    support.close_shared_prefill(layer)


def test_native_down_provided_plan_primer_and_functional_fallback(services):
    state, api, _, _ = services
    layer, source = layer_source(services, 4096, 5376, 1024)
    del layer.b12x_native_shared_prefill_a4
    owner = support.shared_prefill_owner(layer, source, api)
    assert owner.plan.query.output_mode == "provided"
    assert owner.plan.query.expected_m == 1024
    gc.collect()
    assert len(state.primed_output_refs) == 1
    assert state.primed_output_refs[0]() is None
    first = owner.run(source, api)
    second = owner.run(source, api)
    assert first.data_ptr() != second.data_ptr()
    assert state.body_calls[-1][2]["out"] is second
    assert tuple(second.shape) == (1024, 4096)
    support.close_shared_prefill(layer)


@pytest.mark.parametrize("capture", [False, True])
def test_native_down_exact_caller_destination(services, capture):
    from vllm.model_executor.layers.quantization.utils import (
        prq_caller_outputs as outputs,
    )

    state, api, _, _ = services
    layer, source = layer_source(services, 4096, 5376, 1024)
    del layer.b12x_native_shared_prefill_a4
    owner = support.shared_prefill_owner(layer, source, api)
    runtime = NS(calibrated_retained_g16=True, routed_prefill=object(), hidden=1024)
    runner = NS(
        routed_experts=NS(quant_method=NS(runtime=runtime)),
        moe_config=NS(
            moe_parallel_config=NS(
                tp_size=1, pcp_size=1, dp_size=1, ep_size=1, sp_size=1
            )
        ),
        shared_experts=NS(
            on_main_stream=True, enable_dbo=False, _layer=NS(down_proj=layer)
        ),
        do_naive_dispatch_combine=False,
    )
    hidden = torch.empty((1024, 1024), dtype=torch.bfloat16)
    routed = torch.empty_like(hidden)
    shared = torch.empty((1024, 4096), dtype=torch.bfloat16)
    logits = torch.empty((1024, 256))
    state.capturing = capture
    with outputs.caller_outputs(runner, hidden, logits, None, None, routed, shared):
        assert owner.run(source, api) is shared
        assert state.body_calls[-1][2]["out"] is shared
        assert state.body_calls[-1][2]["plan"] is owner.plan
    assert outputs.shared_output(layer.b12x_nvfp4_packed_weight, source) is None
    assert len(state.sessions) == 1
    support.close_shared_prefill(layer)


def test_native_shared_a4_owners_borrow_one_device_arena(services):
    """Up/Down core rows plus transformed ReLU2 endpoints share one arena."""
    state, api, _, _ = services
    up, _ = layer_source(services, n=5376, k=4096)
    down, source = relu2_layer_source(services, 8192)
    del up.b12x_native_shared_prefill_a4
    support.warm_shared_prefill(up, api, 8192)
    support.warm_shared_prefill(down, api, 8192)
    owners = [
        *up._b12x_shared_prefill_owners.values(),
        *down._b12x_shared_prefill_owners.values(),
    ]
    # 12 exact owners plus 5 live-capacity owners: four Down rows and Up 8K.
    # Up 1K/2K/4K live queries equal their exact queries and reuse the owner.
    assert len(owners) == 17
    arena = support._A4_ARENAS[source.device][0]
    assert arena.numel() == max(o.required for o in owners) > 0
    assert all(o.plan.prepared.state.workspace is None for o in owners)
    assert all(o.plan.query.workspace_form == "provided" for o in owners)
    state.capturing = True
    for owner in owners:
        q = owner.plan.query
        rows = torch.zeros((q.num_tokens, q.in_features), dtype=torch.bfloat16)
        owner.run(rows, api)
        assert state.body_calls[-1][2]["workspace"] is arena
    # A larger packet after capture would strand the captured pointer.
    before = len(state.body_calls)
    state.capturing = False
    owners[0].required = arena.numel() + 4
    with pytest.raises(RuntimeError, match="before graph capture"):
        owners[0].run(torch.zeros((8192, 4096), dtype=torch.bfloat16), api)
    assert len(state.body_calls) == before
    support.close_shared_prefill(up)
    support.close_shared_prefill(down)


def test_native_shared_a4_lazy_owner_cannot_grow_captured_arena(services):
    """A larger owner prepared after a capture is refused, not given a new arena."""
    state, api, _, _ = services
    layer, _ = layer_source(services, n=5376, k=4096)
    del layer.b12x_native_shared_prefill_a4  # default A4
    support.warm_shared_prefill(layer, api, 1024)
    small = torch.zeros((1024, 4096), dtype=torch.bfloat16)
    state.capturing = True
    support.shared_prefill_owner(layer, small, api).run(small, api)
    state.capturing = False
    arena = support._A4_ARENAS[small.device][0]
    with pytest.raises(RuntimeError, match="before graph capture"):
        support.warm_shared_prefill(layer, api, 8192)
    assert state.sessions[-1].closed == 1
    assert len(layer._b12x_shared_prefill_owners) == 1
    assert support._A4_ARENAS[small.device][0] is arena
    support.close_shared_prefill(layer)


@pytest.mark.parametrize("rows", [1024, 8192])
@pytest.mark.parametrize("compiled", [False, True])
def test_native_relu2_matches_default_activation_and_shares_packet(
    services, monkeypatch, rows, compiled
):
    state, api, _, _ = services
    layer, source = relu2_layer_source(services, rows)
    act = cuda_relu2_activation()
    act._forward_method = (
        torch.compile(act.forward_native, backend="eager", dynamic=True)
        if compiled
        else act.forward_native
    )
    support.warm_shared_prefill(layer, api, rows)
    transform = support.select_shared_relu2_input_transform(layer, source, act)
    assert transform == "relu2_native_then_bf16_v1"
    owners = layer._b12x_shared_prefill_owners
    children = {
        key[1]: owner
        for key, owner in owners.items()
        if isinstance(key, tuple) and key[0].num_tokens == rows
    }
    native = children[transform]
    cuda = children["relu2_cuda_then_bf16_v1"]
    assert native.plan.invocation["native_relu2_bf16_v1"] == transform
    assert native.workspace_owner is cuda.workspace_owner
    arena = support._A4_ARENAS[source.device][0]
    assert (
        arena.numel()
        >= native.required
        == cuda.required
        == native.workspace_owner.required
        > 0
    )
    assert (
        native.plan.query.workspace_nbytes
        == cuda.plan.query.workspace_nbytes
        == native.required
    )
    assert native.workspace_owner.plan.prepared.state.workspace is None
    assert native.weight is cuda.weight is layer.b12x_nvfp4_packed_weight
    assert (
        native.plan.prepared.state.workspace
        is cuda.plan.prepared.state.workspace
        is None
    )

    import vllm.model_executor.layers.quantization.utils.prq_caller_outputs as caller

    out = torch.empty((rows, 4096), dtype=source.dtype)
    monkeypatch.setattr(caller, "shared_output", lambda weight, operand: out)
    count = len(state.sessions)
    state.capturing = True
    try:
        result = support.apply_shared_relu2(
            layer, source, api, input_transform=transform
        )
        assert result.data_ptr() == out.data_ptr()
        assert state.body_calls[-1][2]["plan"] is native.plan
        assert state.body_calls[-1][2]["workspace"] is arena
        assert support._A4_ARENAS[source.device][1]
        assert len(state.sessions) == count
        with pytest.raises(ValueError, match="exact current selector"):
            support.apply_shared_relu2(
                layer, source, api, input_transform="relu2_cuda_then_bf16_v1"
            )
        act._forward_method = act.forward_cuda
        with pytest.raises(RuntimeError, match="dispatch changed"):
            support.apply_shared_relu2(layer, source, api, input_transform=transform)
    finally:
        state.capturing = False
        support.close_shared_prefill(layer)
    assert all(session.closed == 1 for session in state.sessions)
    assert support._A4_ARENAS[source.device][0] is arena
    assert support._A4_ARENAS[source.device][1]


def test_native_relu2_rejects_unrecognized_activation_wrappers(services):
    import functools

    layer, source = relu2_layer_source(services, 1024)
    act = cuda_relu2_activation()
    compiled = torch.compile(act.forward_native, backend="eager", dynamic=True)

    @functools.wraps(compiled)
    def different(x):
        return x

    for fn in (different, cuda_relu2_activation().forward_native, lambda x: x):
        act._forward_method = fn
        assert support.select_shared_relu2_input_transform(layer, source, act) is None
    assert not hasattr(layer, "_b12x_shared_relu2_activation")


@pytest.mark.parametrize("rows", [2048, 4096])
def test_native_up_middle_default_real_plan_unit_arena_and_capture(services, rows):
    from flashinfer.experimental.bolt.gemm.blockscaled import _preparation, _tuning
    from flashinfer.experimental.bolt.preparation.device import DetectedDevice

    state, api, _, identity = services
    layer, source = layer_source(services, rows=rows)
    del layer.b12x_native_shared_prefill_a4
    weight = layer.b12x_nvfp4_packed_weight
    aliases = tuple(getattr(weight, k) for k in ("values", "scale_mma", "global_scale"))
    owner = support.shared_prefill_owner(layer, source, api)
    query = owner.plan.query
    assert query.num_tokens == rows and query.expected_m is None
    assert query.activation_mode == "quantized" and query.activation_scale_available
    assert query.global_scale_kind == "multiplier"
    assert query.workspace_form == "provided" and query.output_mode == "functional"
    config = _tuning._default_config(query, identity)
    lowering = _preparation._dense_lowering(query, config, DetectedDevice(0, identity))
    assert lowering.native_fp4_up_raster == 0 and lowering.output_provided
    assert owner.weight is weight and owner.plan.prepared.state.workspace is None
    assert all(
        getattr(weight, k) is v
        for k, v in zip(("values", "scale_mma", "global_scale"), aliases)
    )
    assert owner.activation_scale.dtype == torch.float32
    assert torch.equal(owner.activation_scale, torch.ones(1))
    arena = support._A4_ARENAS[source.device][0]
    assert owner.required == rows * 2304 + 256 and arena.numel() == owner.required
    state.capturing = True
    assert support.shared_prefill_owner(layer, source, api) is owner
    owner.run(source, api)
    assert owner.captured and len(state.sessions) == 1
    assert state.body_calls[-1][2]["workspace"] is arena
    assert state.body_calls[-1][2]["activation_global_scale"] is owner.activation_scale
    support.close_shared_prefill(layer)
    assert state.sessions[0].closed == 1


@pytest.mark.parametrize("capacity", [1023, 1024, 2047, 2048, 4095, 4096, 8192])
def test_native_up_declared_middle_startup_is_capacity_limited(services, capacity):
    state, api, _, _ = services
    layer, _ = layer_source(services)
    del layer.b12x_native_shared_prefill_a4
    state.proof = False
    support.warm_shared_prefill(layer, api, capacity)
    expected = [m for m in (1024, 2048, 4096, 8192) if m <= capacity]
    # Up 8K adds a live-capacity owner; 1K/2K/4K live queries are the exact ones.
    owned = expected + [8192] * (capacity >= 8192)
    owners = getattr(layer, "_b12x_shared_prefill_owners", {})
    assert sorted(o.plan.query.num_tokens for o in owners.values()) == owned
    assert len(state.sessions) == len(owned) and not state.phase_rows
    if not expected:
        assert not support._A4_ARENAS
        return
    arena = support._A4_ARENAS[torch.device("cpu")][0]
    assert arena.numel() == max(o.required for o in owners.values())
    state.proof = True
    state.capturing = True
    for rows in expected:
        source = torch.empty((rows, 4096), dtype=torch.bfloat16)
        owner = support.shared_prefill_owner(layer, source, api)
        owner.run(source, api)
        assert state.body_calls[-1][2]["workspace"] is arena
    assert len(state.sessions) == len(owned)
    support.close_shared_prefill(layer)
    assert all(s.closed == 1 for s in state.sessions)


@pytest.mark.parametrize("rows", [2048, 4096])
@pytest.mark.parametrize(
    "reason", ["optout", "other_shape", "mixed", "green", "nonshared"]
)
def test_native_up_middle_retains_existing_declines(services, rows, reason):
    state, api, _, _ = services
    n, k = (4096, 5504) if reason == "other_shape" else (5376, 4096)
    layer, source = layer_source(services, n, k, rows)
    if reason != "optout":
        del layer.b12x_native_shared_prefill_a4
    if reason == "mixed":
        state.proof = False
    elif reason == "green":
        state.resource = (40, 48, 123)
    elif reason == "nonshared":
        layer.prefix = "model.layers.1.mixer.other_proj"
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    kernel.apply_weights(layer, source)
    assert not state.sessions
    assert state.body_calls[-1][2] == {
        "plan": layer.b12x_nvfp4_plan,
        "required_mode": "a16",
        "bias": None,
    }
    assert not hasattr(layer, "_b12x_shared_prefill_activation_scale")


@pytest.mark.parametrize("rows", [2048, 4096])
def test_native_up_middle_real_host_proof_and_exact_capture_key(
    services, monkeypatch, rows
):
    import vllm.forward_context as forward_context
    from vllm.config import CUDAGraphMode
    import vllm.model_executor.layers.quantization.modelopt_prq_prefill as policy
    from vllm.model_executor.layers.quantization.utils.phase_split import (
        host_token_partition,
    )

    state, api, _, _ = services
    proof = host_token_partition([rows // 2, rows // 2], rows, rows, 1)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: NS(
            host_token_partition=proof, cudagraph_runtime_mode=CUDAGraphMode.NONE
        ),
    )
    monkeypatch.setattr(policy, "pure_prefill_proven", state.actual_phase_proof)
    layer, source = layer_source(services, rows=rows)
    del layer.b12x_native_shared_prefill_a4
    state.capturing = True
    with pytest.raises(RuntimeError, match="eager"):
        support.shared_prefill_owner(layer, source, api)
    assert not state.sessions and not state.body_calls
    state.capturing = False
    owner = support.shared_prefill_owner(layer, source, api)
    state.capturing = True
    assert support.shared_prefill_owner(layer, source, api) is owner
    other = 4096 if rows == 2048 else 2048
    proof = host_token_partition([other], other, other, 1)
    with pytest.raises(RuntimeError, match="exact eager"):
        support.shared_prefill_owner(
            layer, torch.empty((other, 4096), dtype=torch.bfloat16), api
        )
    assert len(state.sessions) == 1 and not state.body_calls
    support.close_shared_prefill(layer)


@pytest.mark.parametrize("rows", [2048, 4096])
def test_native_down_middle_plain_BF16_actual_plan_capture_and_weight_aliases(
    services, rows
):
    state, api, _, _ = services
    layer, source = layer_source(services, 4096, 5376, rows)
    del layer.b12x_native_shared_prefill_a4
    weight = layer.b12x_nvfp4_packed_weight
    original = tuple(
        getattr(weight, k) for k in ("values", "scale_mma", "global_scale")
    )
    owner = support.shared_prefill_owner(layer, source, api)
    query = owner.plan.query
    assert query.num_tokens == query.expected_m == rows
    assert query.activation_mode == "quantized" and query.activation_scale_available
    assert query.output_mode == query.workspace_form == "provided"
    assert query.global_scale_kind == "multiplier" and owner.workspace_owner is None
    assert owner.plan.prepared.state.workspace is None
    assert torch.equal(owner.activation_scale, torch.ones(1))
    assert all(
        getattr(weight, k) is v
        for k, v in zip(("values", "scale_mma", "global_scale"), original)
    )
    assert not support._relu2_static_eligible(layer, source)
    arena = support._A4_ARENAS[source.device][0]
    assert arena.numel() >= owner.required > 0
    kernel = object.__new__(consumer.B12xNvFp4W4A16LinearKernel)
    count = len(state.sessions)
    state.capturing = True
    first = kernel.apply_weights(layer, source)
    assert state.body_calls[-1][0].data_ptr() == source.data_ptr()
    assert state.body_calls[-1][1] is weight
    assert state.body_calls[-1][2]["out"].data_ptr() == first.data_ptr()
    assert first.shape == (rows, 4096) and first.dtype == torch.bfloat16
    assert state.body_calls[-1][2]["workspace"] is arena
    assert state.body_calls[-1][2]["activation_global_scale"] is owner.activation_scale
    assert owner.captured and len(state.sessions) == count
    support.close_shared_prefill(layer)
    assert all(session.closed == 1 for session in state.sessions)


def test_prq2_g16_native_shared_packet_warms_only_selected_live_rows(monkeypatch):
    def check(scope, codec, capacity, selected_rows):
        from flashinfer.experimental.bolt.gemm.blockscaled import _preparation
        from vllm.model_executor.layers.quantization import modelopt_prq_prefill
        from vllm.v1.worker import workspace

        device = torch.device("cpu")
        transform = support._RELU2_TRANSFORMS[0]
        calls = []
        down = NS(
            weight=NS(values=NS(device=device)), plan=object(), workspace_owner=object()
        )
        plain = NS(weight=down.weight, plan=object(), workspace_owner=None)
        plan = object()
        up = NS(
            capacity=capacity,
            device=device,
            k=4096,
            outputs=5376,
            shared_prefill_capture=True,
            packed=NS(codec=codec, prq_sf_domain="raw_signed", w2s_alpha=None),
            activation_scale=object(),
            plans={False: plan},
            _relu2_stream_ok=lambda: True,
            _run=lambda source, out, capture: calls.append(("plain", source.shape[0])),
        )
        up_proj = NS(quant_method=NS(runtime=up))
        act = object()
        owners = [
            ((NS(num_tokens=width), transform), down)
            if width in (1024, 8192)
            else (NS(num_tokens=width), plain)
            for width in (1024, 1536, 2048, 4096, 8192)
        ]
        layer = NS(
            _b12x_shared_packet_up_proj=lambda: up_proj,
            _b12x_shared_packet_activation=lambda: act,
            _b12x_shared_prefill_owners=NS(items=lambda: owners),
        )

        def factory(up_plan, down_plan, rows):
            expected = plain if rows in (2048, 4096) else down
            assert up_plan is plan and down_plan is expected.plan
            calls.append(("packet", rows))
            return NS(workspace_specs=(object(), object(), object()), rows=rows)

        scope.setattr(_preparation, "_prepare_native_down_shared_packet", factory)
        scope.setattr(
            modelopt_prq_prefill,
            "ordinary_prefill_device",
            lambda actual: actual == device,
        )
        scope.setattr(
            support,
            "_shared_relu2_transform",
            lambda actual, value: transform if value is act else None,
        )
        scope.setattr(
            workspace,
            "current_workspace_manager",
            lambda: NS(get_simultaneous=lambda *_: (None, None)),
        )
        scope.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        scope.setattr(
            support._NativeDownSharedPacket,
            "run",
            lambda self, source, *args: calls.append(("warm", source.shape[0])),
        )
        support.warm_native_shared_packets(layer, 8192)
        assert tuple(layer._b12x_shared_packet_pairs) == selected_rows
        assert calls == [
            (step, rows)
            for rows in selected_rows
            for step in ("plain", "packet", "warm")
        ]
        for rows in sorted({1536, 2048, 4096} - set(selected_rows)):
            value = torch.empty((rows, 4096), dtype=torch.bfloat16, device="meta")
            assert support.try_native_shared_packet(layer, up_proj, value, act) is None

    for codec, capacity, selected_rows in (
        ("prq2_g16", 8192, (1024, 2048, 4096, 8192)),
        ("prq3", 8192, (1024, 2048, 4096, 8192)),
        ("prq3", 4096, (1024,)),
        ("prq3_g16", 4096, (1024, 2048, 4096)),
    ):
        with monkeypatch.context() as scope:
            check(scope, codec, capacity, selected_rows)


@pytest.mark.parametrize(
    "codec,group,outputs,enable,expected",
    [
        ("PRQ2", 16, 5376, True, True),
        ("PRQ2", 16, 4096, True, False),
        ("PRQ2", 128, 5376, True, False),
        ("PRQ2", 16, 5376, False, False),
        ("PRQ3", 16, 5376, True, True),
        ("PRQ3", 128, 5376, True, True),
    ],
)
def test_bind_native_shared_packet_keeps_exact_prq2_pair(
    monkeypatch, codec, group, outputs, enable, expected
):
    from vllm import config
    from vllm.model_executor.layers.quantization import modelopt_prq

    method = object.__new__(modelopt_prq.ModelOptPrqLinearMethod)
    method.codec, method.group_size = getattr(modelopt_prq, codec), group
    method.prefix = "model.layers.5.mixer.shared_experts.up_proj"
    shared_up = torch.nn.Module()
    shared_up.quant_method = method
    shared_up.tp_size, shared_up.bias = 1, None
    shared_up.input_size, shared_up.output_size = 4096, outputs
    shared_down = NS(
        prefix="model.layers.5.mixer.shared_experts.down_proj",
        tp_size=1,
        bias=None,
        input_size=5376,
        output_size=4096,
        _prq_relu2_down_prefill=enable,
    )
    monkeypatch.setattr(
        config,
        "get_current_vllm_config",
        lambda: NS(parallel_config=NS(use_ubatching=False)),
    )
    assert support.bind_native_shared_packet(shared_down, shared_up) is expected
    if expected:
        assert shared_down._b12x_shared_packet_up_proj() is shared_up
    else:
        assert not hasattr(shared_down, "_b12x_shared_packet_up_proj")
