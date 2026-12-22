# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real scoped/output methods with explicit CPU leaf execution services."""

from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.quantization import modelopt_prq as prq
from vllm.model_executor.layers.quantization import modelopt_prq_prefill as policy
from vllm.model_executor.layers.quantization.utils import prq_caller_outputs as outputs


@pytest.fixture
def call(monkeypatch):
    x = torch.empty((1024, 1024), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    logits = torch.empty((1024, 256))
    runtime = NS(calibrated_retained_g16=True, routed_prefill=object(), hidden=1024)
    runner = NS(
        routed_experts=NS(quant_method=NS(runtime=runtime)),
        moe_config=NS(
            moe_parallel_config=NS(
                tp_size=1, pcp_size=1, dp_size=1, ep_size=1, sp_size=1
            )
        ),
        shared_experts=NS(on_main_stream=True, enable_dbo=False),
        do_naive_dispatch_combine=False,
    )
    monkeypatch.setattr(policy, "pure_prefill_proven", lambda rows: rows == 1024)
    return NS(x=x, out=out, logits=logits, runtime=runtime, runner=runner)


def scope(call):
    return outputs.caller_outputs(
        call.runner, call.x, call.logits, None, None, call.out, None
    )


def test_nested_scope_exception_and_foreign_runtime(call):
    with scope(call):
        assert outputs.routed_output(call.runtime, call.x) is call.out
        assert outputs.routed_output(object(), call.x) is None
        assert outputs.routed_output(call.runtime, call.x.clone()) is None
        call.runner.do_naive_dispatch_combine = True
        with pytest.raises(ValueError), scope(call):
            assert outputs.routed_output(call.runtime, call.x) is None
            raise ValueError("body")
        assert outputs.routed_output(call.runtime, call.x) is call.out
    assert outputs.routed_output(call.runtime, call.x) is None


@pytest.mark.parametrize("reason", ["mixed", "parallel", "async", "dbo", "alias"])
def test_unsupported_calls_keep_functional_destination(call, monkeypatch, reason):
    if reason == "mixed":
        monkeypatch.setattr(policy, "pure_prefill_proven", lambda rows: False)
    elif reason == "parallel":
        call.runner.moe_config.moe_parallel_config.ep_size = 2
    elif reason == "async":
        call.runner.shared_experts.on_main_stream = False
    elif reason == "dbo":
        call.runner.shared_experts.enable_dbo = True
    else:
        call.out = call.x.view_as(call.x)
    with scope(call):
        assert outputs.routed_output(call.runtime, call.x) is None


def test_destination_storage_change_rejected(call):
    with scope(call):
        call.out.set_(torch.empty_like(call.out))
        with pytest.raises(RuntimeError, match="storage/descriptor"):
            outputs.routed_output(call.runtime, call.x)
    assert outputs.routed_output(call.runtime, call.x) is None


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("eligible", [False, True])
def test_real_outer_and_retained_methods_preserve_single_forward_and_out(
    call, monkeypatch, capture, eligible
):
    events, copies = [], []
    call.runtime._scratch_current = lambda scratch, **kwargs: True
    scratch = object()

    def leaf_run(x, ids, weights, *, out):
        events.append(("run", out))
        return out.fill_(7)

    owner = NS(closed=False, run=leaf_run)
    entry = (owner, scratch)
    retained = NS(
        runtime=call.runtime,
        _retained_executions={1024: entry},
        _retained_numerical_recipe=lambda rows: None,
        _retained_key=lambda rows, numerical_recipe: rows,
        _prepare_retained=lambda rows, **kw: entry,
        _validate_retained_entry=lambda e, rows, **kw: events.append(("validate", e)),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    monkeypatch.setattr(prq, "get_layer_from_name", lambda name: call.runner)
    monkeypatch.setattr(prq, "_resolve_layer_name", lambda name: name)
    original_copy = torch.Tensor.copy_

    def copy(destination, source, *args, **kwargs):
        copies.append(destination)
        return original_copy(destination, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    if not eligible:
        call.runner.do_naive_dispatch_combine = True

    def forward(x, logits, shared, ids):
        events.append(("forward", x))
        return policy.PrqRoutedPrefill._run_retained(
            retained, x, None, None, capturing=capture
        )

    call.runner._forward_impl = forward
    prq._prq_moe_forward_out(
        call.x, call.logits, None, None, "test.layer", call.out, None
    )
    assert [event[0] for event in events] == ["forward", "validate", "run"]
    assert (events[-1][1] is call.out) is eligible
    assert copies == ([] if eligible else [call.out])
    assert torch.all(call.out == 7)
    assert outputs.routed_output(call.runtime, call.x) is None


def test_shared_exact_weight_and_returned_view(call):
    weight = NS(out_features=4096, in_features=5376)
    call.runner.shared_experts._layer = NS(
        down_proj=NS(b12x_nvfp4_packed_weight=weight)
    )
    shared = torch.empty((1024, 4096), dtype=torch.bfloat16)
    intermediate = torch.empty((1024, 5376), dtype=torch.bfloat16)
    with outputs.caller_outputs(
        call.runner, call.x, call.logits, None, None, call.out, shared
    ):
        assert outputs.shared_output(weight, intermediate) is shared
        assert outputs.shared_output(object(), intermediate) is None
        assert outputs.shared_output(weight, intermediate[:8]) is None
        assert outputs.same_output(shared.view_as(shared), shared)
        assert not outputs.same_output(shared[:, :1024], shared)
    assert outputs.shared_output(weight, intermediate) is None


def test_shared_alias_declines_without_disabling_routed(call):
    weight = NS(out_features=4096, in_features=5376)
    call.runner.shared_experts._layer = NS(
        down_proj=NS(b12x_nvfp4_packed_weight=weight)
    )
    shared = torch.empty((1024, 4096), dtype=torch.bfloat16)
    intermediate = torch.empty((1024, 5376), dtype=torch.bfloat16)
    with outputs.caller_outputs(
        call.runner, call.x, call.logits, shared, None, call.out, shared
    ):
        assert outputs.routed_output(call.runtime, call.x) is call.out
        assert outputs.shared_output(weight, intermediate) is None


def test_actual_outer_skips_shared_returned_exact_view(call, monkeypatch):
    weight = NS(out_features=4096, in_features=5376)
    call.runner.shared_experts._layer = NS(
        down_proj=NS(b12x_nvfp4_packed_weight=weight)
    )
    shared = torch.empty((1024, 4096), dtype=torch.bfloat16)
    intermediate = torch.empty((1024, 5376), dtype=torch.bfloat16)
    monkeypatch.setattr(prq, "get_layer_from_name", lambda name: call.runner)
    monkeypatch.setattr(prq, "_resolve_layer_name", lambda name: name)
    count = []

    def forward(x, logits, shared_input, ids):
        count.append(1)
        routed = outputs.routed_output(call.runtime, x).fill_(2)
        result = outputs.shared_output(weight, intermediate).fill_(3)
        return result.view_as(result), routed

    def no_copy(*args, **kwargs):
        raise AssertionError("exact caller outputs must not be copied")

    call.runner._forward_impl = forward
    monkeypatch.setattr(torch.Tensor, "copy_", no_copy)
    prq._prq_moe_forward_out(
        call.x, call.logits, None, None, "test.layer", call.out, shared
    )
    assert count == [1]
    assert torch.all(call.out == 2) and torch.all(shared == 3)


@pytest.mark.parametrize("codec", ["prq2_g16", "prq3_g16", "prq3"])
def test_g32_and_prq_shared_down_use_exact_caller_output(call, codec):
    call.runtime.calibrated_retained_g16 = False
    call.runtime.staged_n_major_g32 = True
    packed = NS(codec=codec, in_features=5376, out_features=4096)
    calls = []

    class DenseRuntime:
        outputs = 4096
        k = 5376

        def __call__(self, x, bias=None, *, out=None):
            calls.append(out)
            return out if out is not None else x.new_empty((1024, 4096))

    dense = DenseRuntime()
    dense.packed = packed
    call.runner.shared_experts._layer = NS(down_proj=NS(quant_method=NS(runtime=dense)))
    source = torch.empty((1024, 5376), dtype=torch.bfloat16)
    destination = torch.empty((1024, 4096), dtype=torch.bfloat16)
    with outputs.caller_outputs(
        call.runner, call.x, call.logits, None, None, call.out, destination
    ):
        assert outputs.routed_output(call.runtime, call.x) is call.out
        assert outputs.shared_output(packed, source) is destination
        assert outputs.shared_output(object(), source) is None
        result = prq.ModelOptPrqLinearMethod.apply(NS(runtime=dense), None, source)
        assert result is destination
        assert calls == [destination]
    assert outputs.shared_output(packed, source) is None
    result = prq.ModelOptPrqLinearMethod.apply(NS(runtime=dense), None, source)
    assert result is not destination
    assert calls[-1] is None


def test_prq_shared_down_rejects_alias(call):
    call.runtime.calibrated_retained_g16 = False
    call.runtime.staged_n_major_g32 = True
    packed = NS(codec="prq3_g16", in_features=5376, out_features=4096)
    dense = NS(packed=packed, outputs=4096, k=5376)
    call.runner.shared_experts._layer = NS(down_proj=NS(quant_method=NS(runtime=dense)))
    # The shared destination aliases the routed destination's backing storage.
    backing = torch.empty((1024, 4096), dtype=torch.bfloat16)
    # Use the same backing via a contiguous prefix view.
    routed = backing.view(-1)[: 1024 * 1024].view(1024, 1024)
    source = torch.empty((1024, 5376), dtype=torch.bfloat16)
    with outputs.caller_outputs(
        call.runner, call.x, call.logits, None, None, routed, backing
    ):
        assert outputs.routed_output(call.runtime, call.x) is None
        assert outputs.shared_output(packed, source) is None


@pytest.mark.parametrize(
    (
        "rows",
        "shared_codec",
        "capturing",
        "aliases_bank",
        "routed_provided",
        "shared_provided",
    ),
    [
        (8192, "prq3_g16", False, False, True, True),
        (8192, "prq3_g16", True, False, True, True),
        (8192, "prq2_g16", False, False, True, False),
        (8192, "prq2_g16", True, False, True, False),
        (8192, "prq3", False, False, True, False),
        (8192, "prq3", True, False, True, False),
        (8192, None, False, False, True, False),
        (8192, None, True, False, True, False),
        (8192, "prq3_g16", True, True, False, False),
        (8192, None, True, True, False, False),
        (1024, "prq3_g16", False, False, False, False),
        (2048, "prq3_g16", False, False, False, False),
        (4096, "prq3_g16", False, False, False, False),
    ],
)
def test_premapped_prq1_direct_caller_destinations(
    monkeypatch,
    rows,
    shared_codec,
    capturing,
    aliases_bank,
    routed_provided,
    shared_provided,
):
    from contextlib import nullcontext

    x = torch.empty((rows, 1024), dtype=torch.bfloat16)
    output = torch.empty_like(x)
    logits = torch.empty((rows, 256))
    shared_source = torch.empty((rows, 5376), dtype=torch.bfloat16)
    shared_output = torch.empty((rows, 4096), dtype=torch.bfloat16)
    topk_ids = torch.empty((rows, 22), dtype=torch.int32)
    topk_weights = torch.empty((rows, 22), dtype=torch.float32)
    scratch = (torch.empty(16, dtype=torch.uint8),)
    role = "calibrated_row_a4_p1_dual32_premapped_fullk_v214"
    bank = NS(
        w1_fp4=torch.empty(1),
        w1_blockscale=torch.empty(1),
        w1_alphas=torch.empty(1),
        a1_gscale=torch.empty(1),
        w2_fp4=torch.empty(1),
        w2_blockscale=output if aliases_bank else torch.empty(1),
        w2_alphas=torch.empty(1),
        a2_gscale=torch.empty(1),
    )
    view = NS(selected_experts=NS(_impl=bank))
    key = (rows, 22, role, id(view))
    plan = NS(
        prepared=NS(closed=False),
        override=NS(prq_row_a4_premapped=True, prq1_paired_atomic_w1=False),
        query=NS(
            prq_w2s=True,
            prq_static_input=True,
            w4a16_scale_format="prq1_r128",
            prq_a4_scale_domain="raw_signed",
        ),
    )
    entry = (NS(state="READY", capture=nullcontext), plan, scratch)
    runtime = NS(hidden=1024, _scratch_current=lambda *args, **kwargs: True)
    prefill = NS(
        runtime=runtime,
        calibration=object(),
        _view=view,
        _view_checked=True,
        _geometry=lambda: (256, 1024, 2048),
        _calibrated_role=lambda count, topk: role,
        _retained_selected=lambda count, topk: False,
        _select=lambda count, topk: (key, None),
        _prepare=lambda *args: entry,
        _executions={key: entry},
    )
    runtime.routed_prefill = prefill
    prefill._run_selected_slice = partial(
        policy.PrqRoutedPrefill._run_selected_slice, prefill
    )
    packed = NS(codec=shared_codec, in_features=5376, out_features=4096)
    dense = NS(packed=packed, outputs=4096, k=5376)
    if shared_codec is None:
        down = NS(b12x_nvfp4_packed_weight=packed)
    else:
        down = NS(quant_method=NS(runtime=dense))
    runner = NS(
        routed_experts=NS(quant_method=NS(runtime=runtime)),
        moe_config=NS(
            experts_per_token=22,
            moe_parallel_config=NS(
                tp_size=1, pcp_size=1, dp_size=1, ep_size=1, sp_size=1
            ),
        ),
        shared_experts=NS(
            on_main_stream=True,
            enable_dbo=False,
            _layer=NS(down_proj=down),
        ),
        do_naive_dispatch_combine=False,
    )
    seen = []

    def bind(
        execution, *, a, topk_ids, topk_weights, output, scratch, input_scales_static
    ):
        assert execution is plan and a is x and input_scales_static
        seen.append(output)
        return output

    runtime.moe = NS(bind=bind, run=lambda *, binding: None)
    monkeypatch.setattr(policy, "pure_prefill_proven", lambda count: count == rows)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    with outputs.caller_outputs(runner, x, logits, None, None, output, shared_output):
        routed = policy.PrqRoutedPrefill.__call__(prefill, x, topk_weights, topk_ids)
        shared = outputs.shared_output(packed, shared_source)
        assert len(seen) == 1 and seen[0] is routed
        assert (routed is output) is routed_provided
        assert shared is (shared_output if shared_provided else None)
    assert outputs.routed_output(runtime, x) is None


@pytest.mark.parametrize(
    ("rows", "family", "capturing", "guard", "provided"),
    [
        (4096, (320, 2048, 32), False, "normal", True),
        (4096, (320, 2048, 32), True, "normal", True),
        (4096, (320, 2048, 32), False, "route_alias", False),
        (4096, (320, 2048, 32), True, "bank_alias", False),
        (4096, (320, 2048, 32), False, "no_ordered_sum", False),
        (4096, (320, 2048, 32), True, "mixed", False),
        (4096, (512, 2304, 32), False, "normal", True),
        (4096, (512, 2304, 32), True, "normal", True),
        (4096, (512, 2304, 32), False, "separate_shared", True),
        (4096, (512, 2304, 32), True, "separate_shared", True),
        (4096, (512, 2304, 32), True, "separate_closed", True),
        (4096, (512, 2304, 32), True, "separate_missing", True),
        (4096, (512, 2304, 32), True, "separate_unselected", True),
        (4096, (512, 2304, 32), True, "separate_shared_alias", True),
        (4096, (512, 2304, 32), True, "separate_arena_alias", True),
        (4096, (512, 2304, 32), True, "separate_transform", True),
        (4096, (512, 2304, 32), True, "separate_output", True),
        (4096, (512, 2304, 32), True, "separate_codec", True),
        (2048, (512, 2304, 32), True, "separate_shared", False),
        (4096, (512, 2304, 32), False, "route_alias", False),
        (4096, (512, 2304, 32), True, "bank_alias", False),
        (2048, (512, 2304, 32), False, "normal", False),
        (4096, (448, 2304, 32), True, "normal", False),
        (2048, (320, 2048, 32), False, "normal", True),
        (2048, (320, 2048, 32), True, "normal", True),
        (2048, (320, 2048, 32), False, "route_alias", False),
        (2048, (320, 2048, 32), False, "bank_alias", False),
        (2048, (320, 2048, 32), False, "no_ordered_sum", False),
        (2048, (320, 2048, 32), False, "mixed", False),
        (4096, (320, 2048, 32), True, "paired_shared", True),
        (2048, (320, 2048, 32), True, "paired_shared", True),
        (1024, (320, 2048, 32), True, "normal", True),
        (8192, (320, 2048, 32), False, "normal", True),
    ],
)
def test_g32_middle_routed_only_ordered_sum_caller_output(
    monkeypatch, rows, family, capturing, guard, provided
):
    source = torch.empty((rows, 1024), dtype=torch.bfloat16)
    output = torch.empty_like(source)
    shared = torch.empty((rows, 4096), dtype=torch.bfloat16)
    logits = torch.empty((rows, family[0]))
    ids = torch.empty((rows, 22), dtype=torch.int32)
    weights = torch.empty((rows, 22), dtype=torch.float32)
    if guard == "route_alias":
        ids = output.view(torch.int32).flatten()[: rows * 22].view(rows, 22)
    bank = output if guard == "bank_alias" else torch.empty(1)
    scratch = (torch.empty(16, dtype=torch.uint8),)
    seen = []

    def run(actual_source, ids_arg, weights_arg, *, out):
        assert actual_source is source and ids_arg is ids and weights_arg is weights
        seen.append(out)
        return out

    owner = NS(
        closed=False,
        family=family,
        spec=NS(rows=rows),
        numerical_recipe=None,
        sum_launcher=None if guard == "no_ordered_sum" else object(),
        weights=NS(tensors=lambda: (bank,)),
        run=run,
    )
    entry = (owner, scratch)
    runtime = NS(
        staged_n_major_g32=True,
        hidden=1024,
        _scratch_current=lambda actual, *, capture: actual is scratch and capture,
    )
    prefill = NS(
        runtime=runtime,
        retained_g32_family=family,
        _retained_selected=lambda count, topk: (count, topk) == (rows, 22),
        _retained_numerical_recipe=lambda count: None,
        _retained_key=lambda count, recipe: (count, recipe),
        _retained_executions={(rows, None): entry},
        _prepare_retained=lambda count, *, numerical_recipe: entry,
        _validate_retained_entry=lambda actual, count, *, numerical_recipe: None,
    )
    runtime.routed_prefill = prefill
    down_weight = NS(out_features=4096, in_features=5376, codec="prq3")
    up = None
    method = None
    if guard == "paired_shared":
        up_weight = NS(codec="prq3_g16")
        up_plan, down_plan, up_ag, down_ag = (object() for _ in range(4))
        up = NS(
            quant_method=NS(
                runtime=NS(
                    capacity=8192,
                    plans={False: up_plan},
                    packed=up_weight,
                    activation_scale=up_ag,
                )
            )
        )
        down = NS(
            runtime=NS(
                plans={False: down_plan}, packed=down_weight, activation_scale=down_ag
            )
        )
        packet = NS(
            rows=4096,
            up=NS(query=NS(recipe="prq3_g16", num_tokens=8192, expected_m=None)),
            down=NS(query=NS(recipe="prq3"), input_transform="identity"),
        )
        down._calibrated_shared_packets = {
            4096: (packet, up_plan, down_plan, up_weight, down_weight, up_ag, down_ag),
        }
        method = down
    shared_input = None
    if guard.startswith("separate_"):
        from vllm.v1.worker import workspace

        shared_input = (
            shared if guard == "separate_shared_alias" else torch.empty_like(shared)
        )
        arena = (
            shared
            if guard == "separate_arena_alias"
            else torch.empty(256, dtype=torch.uint8)
        )
        manager = NS(_get_workspace_id=lambda: 0, _current_workspaces=[arena])
        monkeypatch.setattr(workspace, "is_workspace_manager_initialized", lambda: True)
        monkeypatch.setattr(workspace, "current_workspace_manager", lambda: manager)
        up = NS(
            b12x_nvfp4_packed_weight=NS(
                in_features=4096,
                out_features=5376,
                values=torch.empty(1),
                scale_mma=torch.empty(1),
                global_scale=torch.empty(1),
            )
        )
        down_weight.codec = "prq3_g16" if guard == "separate_codec" else "prq3"
        down_weight.prq_sf_domain = "raw_signed"
        down_weight.w2s_alpha = None
        down_weight.weight_scale_2 = torch.ones(1)
        down_weight.values = torch.empty(1)
        down_weight.metadata = torch.empty(1)
        query = NS(
            activation_mode="quantized",
            output_mode="functional" if guard == "separate_output" else "provided",
            workspace_form="provided",
            activation_scale_available=True,
            global_scale_kind="multiplier",
        )
        resolved = NS(
            query=query,
            input_transform="relu2" if guard == "separate_transform" else "identity",
        )
        prepared = NS(
            closed=guard == "separate_closed", state=NS(resolve_rows=lambda _: resolved)
        )
        plans = {} if guard == "separate_missing" else {False: NS(prepared=prepared)}
        method = NS(
            runtime=NS(
                packed=down_weight,
                activation_scale=torch.ones(1),
                plans=plans,
                _prefill_capture_selected=lambda _: guard != "separate_unselected",
            )
        )
    layer = NS(
        routed_experts=NS(quant_method=NS(runtime=runtime)),
        moe_config=NS(
            experts_per_token=22,
            moe_parallel_config=NS(
                tp_size=1, pcp_size=1, dp_size=1, ep_size=1, sp_size=1
            ),
        ),
        shared_experts=NS(
            on_main_stream=True,
            enable_dbo=False,
            _layer=NS(
                up_proj=up,
                down_proj=NS(b12x_nvfp4_packed_weight=down_weight, quant_method=method),
            ),
        ),
        do_naive_dispatch_combine=False,
    )
    monkeypatch.setattr(policy, "pure_prefill_proven", lambda count: guard != "mixed")
    with outputs.caller_outputs(
        layer, source, logits, shared_input, None, output, shared
    ):
        result = policy.PrqRoutedPrefill._run_retained(
            prefill, source, weights, ids, capturing=capturing
        )
        assert seen == [result]
        assert (result is output) is provided
        intermediate = torch.empty((rows, 5376), dtype=torch.bfloat16)
        shared_direct = guard in ("paired_shared", "separate_shared") and rows == 4096
        if rows in (2048, 4096):
            assert outputs.shared_output(down_weight, intermediate) is (
                shared if shared_direct else None
            )
    assert outputs.routed_output(runtime, source) is None


@pytest.mark.parametrize("rows", (1024, 2048, 4096, 8192))
@pytest.mark.parametrize("capturing", (False, True))
@pytest.mark.parametrize("fault", (
    "normal", "route_alias", "bank_alias", "worker_alias", "native_alias", "closed",
    "not_ready", "atomic", "mixed", "aux_stream", "parent_only",
))
def test_l70_native_packet_caller_owner(rows, capturing, fault):
    from contextlib import nullcontext
    from unittest.mock import patch
    from vllm.model_executor.kernels.linear.nvfp4 import b12x_prefill
    from vllm.v1.worker import workspace

    source = torch.empty((rows, 1024), dtype=torch.bfloat16)
    routed = torch.empty_like(source)
    shared_input = torch.empty((rows, 4096), dtype=torch.bfloat16)
    shared = torch.empty_like(shared_input)
    logical = torch.empty((rows, 5376), dtype=torch.bfloat16)
    logits = torch.empty((rows, 256))
    ids = torch.empty((rows, 22), dtype=torch.int32)
    coefficients = torch.empty_like(ids, dtype=torch.float32)
    if fault == "route_alias":
        ids = routed.view(torch.int32).flatten()[:ids.numel()].reshape(ids.shape)
    scalar = torch.empty(1)
    scratch = (torch.empty(16, dtype=torch.uint8),)
    weights = NS(w1_fp4=scalar, w1_blockscale=scalar, w1_alphas=scalar, a1_gscale=scalar,
                 w2_fp4=routed if fault == "bank_alias" else scalar,
                 w2_blockscale=scalar, w2_alphas=scalar, a2_gscale=scalar)
    view = NS(selected_experts=NS(_impl=weights))
    key = rows, 22, "calibrated_row_a4_p1_dual32_raw_e256_i1536_v50", id(view)
    execution = NS(
        prepared=NS(closed=False),
        override=NS(prq_row_a4_premapped=False, prq1_paired_atomic_w1=fault == "atomic"),
        query=NS(prq_w2s=True, prq_static_input=True, w4a16_scale_format="prq1_r128",
                 prq_a4_scale_domain="raw_signed"),
    )
    owner = NS(state="READY", capture=nullcontext), execution, scratch
    calls = []

    def bind(actual, *, a, topk_ids, topk_weights, output, scratch, input_scales_static):
        assert actual is execution and a is source and topk_ids is ids and topk_weights is coefficients
        assert input_scales_static
        calls.append(output)
        return output

    runtime = NS(hidden=1024, _scratch_current=lambda got, *, capture: got is scratch and capture,
                 moe=NS(bind=bind, run=lambda *, binding: None))
    prefill = runtime.routed_prefill = NS(
        runtime=runtime, calibration=object(), _view=view, _view_checked=True,
        _geometry=lambda: (256, 1024, 1536), _calibrated_role=lambda *_: "calibrated_row_a4_p1_dual32_raw_e256_i1536_v50",
        _retained_selected=lambda *_: False, _select=lambda *_: (key, None),
        _prepare=lambda *_: owner, _executions={key: owner},
    )
    prefill._run_selected_slice = partial(
        policy.PrqRoutedPrefill._run_selected_slice, prefill
    )
    bank = NS(codec="prq3", in_features=5376, out_features=4096, prq_sf_domain="raw_signed",
              w2s_alpha=None, values=scalar, metadata=scalar, weight_scale_2=scalar)
    up_prepared, down_prepared = NS(closed=False), NS(closed=fault == "closed")
    prefix = "model.layers.70.mixer.shared_experts."
    up_proj, plan = NS(prefix=prefix + "up_proj"), NS(prepared=down_prepared)
    up = NS(plan=NS(prepared=up_prepared), activation_scale=scalar,
            weight=NS(values=scalar, scale_mma=scalar, global_scale=scalar))
    middle = rows in (2048, 4096)
    transform = "relu2_cuda_then_bf16_v1"
    down = NS(device=source.device, packed=bank, activation_scale=scalar, plans={False: plan},
              prefill_relu2_roles={(rows, transform): plan}, outputs=4096, k=5376)
    packet = NS(rows=rows, down=NS(input_transform="identity" if middle else transform,
                                  query=NS(output_mode="provided", workspace_form="provided",
                                           activation_mode="quantized", num_tokens=8192, expected_m=None)))
    down_prepared.state = NS(resolve_rows=lambda actual: packet.down if actual == rows else None)
    match = packet, up, plan, up_prepared, down_prepared, bank, scalar
    method = NS(runtime=down, _native_shared_up_proj=lambda: up_proj, prefix=prefix + "down_proj",
                _native_shared_up_packet_middles=(2048, 4096),
                _native_shared_up_ready=fault != "not_ready", _native_shared_up_packets={rows: match})
    shared_layer = NS(up_proj=up_proj, down_proj=NS(quant_method=method, prefix=method.prefix))
    shared_layer.down_proj._prq_relu2_down_prefill = fault != "parent_only"
    if fault == "parent_only":
        shared_layer._prq_relu2_down_prefill = True
    layer = NS(
        routed_experts=NS(quant_method=NS(runtime=runtime)),
        moe_config=NS(experts_per_token=22, moe_parallel_config=NS(
            tp_size=1, pcp_size=1, dp_size=1, ep_size=1, sp_size=1)),
        shared_experts=NS(
            on_main_stream=fault != "aux_stream", enable_dbo=False,
            _layer=shared_layer),
        do_naive_dispatch_combine=False,
    )
    manager = NS(_get_workspace_id=lambda: 0,
                 _current_workspaces=[shared if fault == "worker_alias" else scalar])
    arena = shared if fault == "native_alias" else scalar

    module = outputs._l70_native_packet_shared_bank.__module__
    assert module == outputs.__name__
    with (
        patch.object(policy, "pure_prefill_proven", lambda actual: actual == rows and fault != "mixed"),
        patch.object(torch.cuda, "is_current_stream_capturing", lambda: capturing),
        patch.object(workspace, "is_workspace_manager_initialized", lambda: True),
        patch.object(workspace, "current_workspace_manager", lambda: manager),
        patch.object(b12x_prefill, "_A4_ARENAS", {source.device: [arena, False]}),
    ):
        with outputs.caller_outputs(layer, source, logits, shared_input, None, routed, shared):
            result = policy.PrqRoutedPrefill.__call__(prefill, source, coefficients, ids)
            actual_shared = outputs.shared_output(bank, logical)
        if fault == "mixed":
            assert result is None and not calls
        else:
            assert calls.pop() is result
        assert (result is routed) is (fault not in (
            "atomic", "bank_alias", "route_alias", "mixed", "aux_stream"))
        assert (actual_shared is shared) is (fault in ("normal", "route_alias"))
        if middle and fault == "normal":
            with (
                patch.object(down_prepared.state, "resolve_rows", lambda actual: None),
                outputs.caller_outputs(layer, source, logits, shared_input, None, routed, shared),
            ):
                assert outputs.routed_output(runtime, source) is routed
                assert outputs.shared_output(bank, logical) is None
            with outputs.caller_outputs(layer, source, logits, None, None, routed, shared):
                assert outputs.routed_output(runtime, source) is routed
                assert outputs.shared_output(bank, logical) is None
    assert not calls and outputs.routed_output(runtime, source) is None


@pytest.mark.parametrize(
    ("intermediate", "codec", "legacy_match"),
    [(2048, "prq3", True), (2048, "prq3_g16", False), (2304, "prq3", False)],
)
def test_calibrated_prq_packet_shared_destination(call, monkeypatch, intermediate, codec, legacy_match):
    from vllm.v1.worker import workspace

    rows = 8192
    x = torch.empty((rows, 1024), dtype=torch.bfloat16)
    routed, logits = torch.empty_like(x), torch.empty((rows, 256))
    source = torch.empty((rows, 4096), dtype=torch.bfloat16)
    destination = torch.empty_like(source)
    logical = torch.empty((rows, 5376), dtype=torch.bfloat16)
    scalar = torch.empty(1)
    arena = torch.empty(16, dtype=torch.uint8)
    transform = "relu2_cuda_then_bf16_v1"
    runtime = call.runtime
    call.runner.moe_config.experts_per_token = 22
    runtime.calibrated_retained_g16 = False
    runtime._scratch_current = lambda scratch, capture: capture
    weights = NS(**dict.fromkeys(
        ("w1_fp4", "w1_blockscale", "w1_alphas", "a1_gscale", "w2_fp4", "w2_blockscale", "w2_alphas", "a2_gscale"),
        scalar,
    ))
    view = NS(selected_experts=NS(_impl=weights))
    suffix = "i2048" if intermediate == 2048 else "i2304"
    role = f"calibrated_nmajor_{suffix}_unit_g_drain_v1"
    runtime.routed_prefill = NS(
        _view_checked=True, _view=view, calibration=object(),
        _geometry=lambda: (256, 1024, intermediate), _calibrated_role=lambda *_: role,
        _executions={(rows, 22, role, id(view)): (NS(state="READY"), NS(prepared=NS(closed=False)), (arena,))},
    )

    def projection(recipe, k, n, input_transform):
        bank = NS(codec=recipe, in_features=k, out_features=n, values=scalar, metadata=scalar, weight_scale_2=scalar)
        query = NS(recipe=recipe, in_features=k, padded_in_features=k, out_features=n, num_tokens=rows, expected_m=None,
                   activation_mode="quantized", output_mode="provided", workspace_form="provided",
                   global_scale_kind="multiplier", activation_scale_available=True)
        child = NS(query=query, input_transform=input_transform, prq_sf_domain="raw_signed", dense=NS(lowering=NS(sm_count=48)))
        plan = NS(prepared=NS(closed=False, state=NS(resolve_rows=lambda _: child)))
        owner = NS(device=source.device, k=k, outputs=n, packed=bank, activation_scale=scalar,
                   plans={False: plan}, prefill_relu2_roles={(rows, transform): plan},
                   _prefill_capture_selected=lambda nrows: nrows == rows)
        return owner, child, plan, bank

    up_runtime, up_state, up_plan, up_bank = projection("prq3", 4096, 5376, "identity")
    down_runtime, down_state, down_plan, down_bank = projection(codec, 5376, 4096, transform)
    up = NS(quant_method=NS(runtime=up_runtime))
    method = NS(runtime=down_runtime)
    down = NS(quant_method=method, _prq_relu2_down_prefill=True)
    act = object()
    method._shared_packet_up_proj = lambda: up
    method._shared_relu2_startup_binding = (lambda: down, lambda: act)
    method._calibrated_shared_packets = {rows: (
        NS(rows=rows, up=up_state, down=down_state), up_plan, down_plan, up_bank, down_bank, scalar, scalar
    )}
    call.runner.shared_experts._layer = NS(up_proj=up, down_proj=down)
    manager = NS(_get_workspace_id=lambda: 0, _current_workspaces=[arena])
    monkeypatch.setattr(workspace, "is_workspace_manager_initialized", lambda: True)
    monkeypatch.setattr(workspace, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(policy, "pure_prefill_proven", lambda nrows: nrows == rows)

    def selected():
        with outputs.caller_outputs(call.runner, x, logits, source, None, routed, destination):
            assert outputs.routed_output(runtime, x) is routed
            return outputs.shared_output(down_bank, logical)

    if legacy_match:
        def unexpected_probe(*args):
            raise AssertionError("existing direct caller must bypass the extra packet checks")
        monkeypatch.setattr(outputs, "_calibrated_prq_packet_shared_bank", unexpected_probe)
        assert selected() is destination
    else:
        assert selected() is destination
        with monkeypatch.context() as patch:
            patch.setattr(down_state.query, "output_mode", "functional")
            assert selected() is None
        with monkeypatch.context() as patch:
            patch.setattr(up.quant_method, "runtime", None)
            assert selected() is None
        with monkeypatch.context() as patch:
            patch.setattr(down_bank, "values", destination)
            assert selected() is None
