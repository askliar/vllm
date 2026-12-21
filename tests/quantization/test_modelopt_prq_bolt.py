# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GB10 top-22 Bolt decode schedules for ModelOpt PRQ2 (modelopt_prq_bolt):
qualification, dispatch, the N-major bank, tuned routed calls, and a GB10 GPU
check of the Broad routed launch."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.quantization.modelopt_prq as prq
import vllm.model_executor.layers.quantization.modelopt_prq_bolt as bolt

G128 = prq.PrqRecipe(prq.PRQ2, 128, 128)
N_MAJOR = "prq2_compact_n_major"


def _gb10(monkeypatch, sm_count=48):
    props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=sm_count,
        shared_memory_per_block_optin=101_376,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    return props


def test_bolt_decode_qualification_accepts_multiple_widths_and_eager(monkeypatch):
    from vllm import envs

    ns = SimpleNamespace
    monkeypatch.delenv("PRQ2_GB10_DECODE", raising=False)
    monkeypatch.setattr(bolt, "packed_rows", lambda: range(1, 133))
    monkeypatch.setattr(bolt, "supports_geometry", lambda geometry: True)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    _gb10(monkeypatch)
    hf = ns(
        model_type="nemotron_h_puzzle",
        hidden_size=4096,
        moe_latent_size=1024,
        moe_shared_expert_intermediate_size=5376,
        n_group=1,
        topk_group=1,
        n_shared_experts=1,
    )
    config = ns(
        model_config=ns(enforce_eager=False, hf_text_config=hf),
        compilation_config=ns(
            max_cudagraph_capture_size=None,
            mode=0,
            cudagraph_mode=ns(name="FULL_DECODE_ONLY"),
            cudagraph_capture_sizes=[8, 16],
        ),
        speculative_config=ns(method="dflash", num_speculative_tokens=7),
        scheduler_config=ns(max_num_seqs=1),
        parallel_config=ns(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            enable_dbo=False,
            use_sequence_parallel_moe=False,
        ),
    )
    device = torch.device("cuda")
    geometry = (256, 1024, 2048, 22)

    def qualify(capacity=16, recipe=G128):
        return bolt.qualified_tactics(
            config, recipe, geometry, device, capacity=capacity
        )

    tactics = qualify()
    assert list(tactics) == list(range(1, 17))
    assert tactics[8] == bolt.select_tactic(8, geometry, device)
    assert tactics[16] == bolt.select_tactic(16, geometry, device)
    # The tuned schedules need the PRQ2 G128 recipe.
    assert qualify(recipe=prq.PrqRecipe(prq.PRQ1, 128, 128, "dual32")) == {}
    assert qualify(recipe=prq.PrqRecipe(prq.PRQ2, 32, 32)) == {}
    assert qualify(recipe=prq.PrqRecipe(prq.PRQ2, 128, 64)) == {}
    config.model_config.enforce_eager = True
    config.compilation_config.cudagraph_capture_sizes = []
    config.compilation_config.cudagraph_mode.name = "NONE"
    assert qualify() == tactics
    assert qualify(capacity=7) == {rows: tactics[rows] for rows in range(1, 8)}
    monkeypatch.setenv("PRQ2_GB10_DECODE", "0")
    assert qualify() == {}
    monkeypatch.delenv("PRQ2_GB10_DECODE")
    config.compilation_config.mode = 3
    assert qualify() == {}
    config.compilation_config.mode = 0
    config.lora_config = object()
    assert qualify() == {}


def test_bolt_dispatch_reuses_each_prepared_width_on_decode_steps(monkeypatch):
    capturing = False
    decode = True
    calls = []

    class Execution:
        def __init__(self, dispatcher, rows, *, tactic):
            self.dispatcher = dispatcher
            self.rows = rows
            self.tactic = tactic

        def __call__(self, layer, hidden, residual, captured):
            calls.append((self, captured))
            return self.rows

    monkeypatch.setattr(bolt, "BoltDecode", Execution)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    full = bolt.DecodeTactic("full")
    broad = bolt.DecodeTactic("broad")
    routed = SimpleNamespace(is_decode=lambda rows: decode)
    dispatch = bolt.BoltDecodeDispatch(
        routed, prefix="layer", tactics={8: full, 16: broad}
    )

    def run(rows):
        hidden = SimpleNamespace(
            ndim=2, shape=(rows, 4096), dtype=torch.bfloat16, is_cuda=True
        )
        return dispatch(object(), hidden, object())

    assert run(8) == 8
    assert run(16) == 16
    assert run(24) is None
    capturing = True
    assert run(16) == 16
    assert run(8) == 8
    # A pure prefill (A4) step keeps the ordinary path.
    capturing, decode = False, False
    assert run(8) is None
    assert calls == [
        (dispatch.executions[8], False),
        (dispatch.executions[16], False),
        (dispatch.executions[16], True),
        (dispatch.executions[8], True),
    ]
    assert dispatch.executions[8].tactic == full
    assert dispatch.executions[16].tactic == broad


def test_bolt_decode_tactic_is_qualified_by_sm_shape_and_rows(monkeypatch):
    device = torch.device("cuda")
    shape = (512, 1024, 2560, 22)
    other_shape = (512, 1024, 2304, 22)
    props = _gb10(monkeypatch)
    monkeypatch.setattr(bolt, "supports_geometry", lambda geometry: True)
    full = bolt.DecodeTactic("full")
    prefix = bolt.DecodeTactic("full", prefix=True)
    broad = bolt.DecodeTactic("broad", early_shared=True)
    monkeypatch.setattr(
        bolt,
        "_TUNED_ROW_RANGES",
        {(48, shape): ((1, 7, full), (8, 9, prefix), (11, 12, broad))},
    )
    select = bolt.select_tactic
    assert select(1, shape, device) == full
    assert select(7, shape, device) == full
    assert select(8, shape, device) == prefix
    assert select(9, shape, device) == prefix
    assert select(10, shape, device) is None
    assert select(11, shape, device) == broad
    assert select(12, shape, device) == broad
    assert select(13, shape, device) is None
    assert select(8, other_shape, device) is None
    assert select(None, shape, device) is None
    props.shared_memory_per_block_optin -= 1
    assert select(8, shape, device) is None


@pytest.mark.parametrize("sm_count", [16, 20, 44])
def test_unmeasured_gb10_uses_stock(monkeypatch, sm_count):
    device = torch.device("cuda")
    _gb10(monkeypatch, sm_count)
    shape = (512, 1024, 2560, 22)
    assert not bolt.supports_decode_device(device)
    for rows in (1, 8, 64, 95, 128):
        assert bolt.select_tactic(rows, shape, device) is None


def test_40_sm_uses_ordered_full_with_the_matching_flashinfer(monkeypatch):
    bolt_graph = pytest.importorskip("flashinfer.experimental.bolt._lib.decode_graph")
    device = torch.device("cuda")
    _gb10(monkeypatch, 40)
    monkeypatch.setattr(
        bolt_graph,
        "top22_full_routed_grid",
        lambda sms, ctas: sms * ctas - 16,
        raising=False,
    )
    shape = (256, 1024, 2048, 22)
    assert bolt.supports_decode_device(device)
    full = bolt.DecodeTactic("full")
    for rows in (1, 4, 8, 16):
        assert bolt.select_tactic(rows, shape, device) == full
    for rows in (17, 32, 64):
        assert bolt.select_tactic(rows, shape, device) == full
    broad = bolt.DecodeTactic("broad", early_shared=True)
    for rows in (65, 95, 128):
        assert bolt.select_tactic(rows, shape, device) == broad
    assert bolt.select_tactic(129, shape, device) is None
    assert bolt.select_tactic(8, (256, 1024, 2048, 9), device) is None
    monkeypatch.delattr(bolt_graph, "top22_full_routed_grid")
    assert not bolt.supports_decode_device(device)
    assert bolt.select_tactic(8, shape, device) is None


def test_prq_reserves_the_largest_tuned_workspace(monkeypatch):
    from vllm.v1.worker import workspace

    routed = bolt.TunedRouted.__new__(bolt.TunedRouted)
    routed.hidden, routed.device = 128, torch.device("cpu")
    requests, reservations = [], []

    def plan(rows, top_k, **options):
        requests.append((rows, top_k, options))
        return SimpleNamespace(
            memory_requirements=lambda: SimpleNamespace(
                scratch_nbytes=8192 if rows == 8 else 0
            )
        )

    def reserve(specs, device):
        reservations.append((specs, device))
        return ()

    monkeypatch.setattr(workspace, "is_workspace_manager_initialized", lambda: True)
    monkeypatch.setattr(prq, "_workspace_views", reserve)
    monkeypatch.setattr(routed, "_plan_execution", plan)
    monkeypatch.setattr(routed, "_track_workspace", lambda _: None)
    routed.reserve_tuned_workspace(
        {
            8: bolt.DecodeTactic("full", prefix=True),
            16: bolt.DecodeTactic("broad", early_shared=True),
        },
        top_k=22,
    )
    assert requests == [
        (8, 22, {"top22_full": True, "top22_prefix": True, "event": True}),
        (16, 22, {"top22_full": False, "top22_prefix": False, "event": False}),
    ]
    # Rows 8: 8192 scratch + 2 * (2048 activation + 768 routes) bytes.
    assert reservations == [((((13824,), torch.uint8),), routed.device)]


_PLANES = ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale")


def _fake_b12x_moe(observed):
    """Planning surface of b12x fused MoE: records weight and execution plans."""

    def prepare_weights(*, plan, weights):
        observed["weight_inputs"].append(weights)
        constraints = plan.get("constraints")
        packing = constraints.required_packing if constraints else "prq2_compact"
        if hasattr(weights, "_impl"):
            planes = tuple(getattr(weights._impl, name) for name in _PLANES)
        else:
            planes = (
                weights.w13_seeds,
                weights.w2_seeds,
                weights.w13_scales,
                weights.w2_scales,
            )
        return SimpleNamespace(
            plan=SimpleNamespace(
                geometry=plan["geometry"],
                prepared_format=SimpleNamespace(packing=SimpleNamespace(value=packing)),
            ),
            _impl=SimpleNamespace(**dict(zip(_PLANES, planes))),
        )

    def plan_weights(**plan):
        observed["weight_plans"].append(plan)
        return plan

    def plan_execution(**plan):
        observed["executions"].append(plan)
        return SimpleNamespace(**plan)

    ns = SimpleNamespace
    return ns(
        PRQ2Weights=ns,
        PackedSource=ns,
        ActivationSpec=ns,
        MoEGeometry=ns,
        ExecutionCapacity=ns,
        RoutingSpec=ns,
        MoeDecodeConfig=ns,
        WeightPacking=ns(PRQ2_COMPACT_N_MAJOR=N_MAJOR),
        WeightPlanConstraints=ns,
        plan_weights=plan_weights,
        prepare_weights=prepare_weights,
        plan_execution=plan_execution,
    )


def _fake_runtime(monkeypatch, tactics):
    observed = {"weight_plans": [], "weight_inputs": [], "executions": []}
    monkeypatch.setattr(prq, "get_b12x_fused_moe", lambda: _fake_b12x_moe(observed))
    experts, hidden, inter = 256, 1024, 1280

    def planes(rows, k):
        return (
            torch.zeros(experts, rows, prq.PRQ2.seed_bytes(k), dtype=torch.uint8),
            torch.zeros(experts, rows, k // 128, dtype=torch.float8_e4m3fn),
        )

    runtime = prq.PrqMoERuntime(
        *planes(inter, hidden),
        *planes(hidden, inter),
        graph_sizes=(),
        decode_capacity=16,
        weight_constraints=bolt.n_major_constraints(tactics),
    )
    return runtime, observed


def test_prq_qualified_layer_uses_one_n_major_bank_for_a4_and_a16(monkeypatch):
    runtime, observed = _fake_runtime(monkeypatch, {8: bolt.DecodeTactic("full")})
    assert runtime.experts.plan.prepared_format.packing.value == N_MAJOR
    # The A16 decode handle is prepared from the repacked bank and aliases it.
    assert observed["weight_inputs"][1] is runtime.experts
    assert [p["activation"].a16_max_tokens for p in observed["weight_plans"]] == [
        0,
        16,
    ]
    assert all(
        plan["constraints"].required_packing == N_MAJOR
        for plan in observed["weight_plans"]
    )
    # Tuned launches run on the A16 decode handle.
    bolt.TunedRouted(runtime)._plan_execution(8, 22, top22_full=True, event=True)
    execution = observed["executions"][-1]
    assert execution["experts"] is runtime.decode_experts
    assert execution["invocation"] == {
        "fast_math": False,
        "w4a16_prq2_top22_decode": True,
        "w4a16_prq2_top22_full": True,
        "w4a16_prq2_programmatic_event": True,
    }
    # Without tactics the runtime is the ordinary one.
    runtime, observed = _fake_runtime(monkeypatch, {})
    assert runtime.experts.plan.prepared_format.packing.value == "prq2_compact"
    assert observed["weight_inputs"][1] is not runtime.experts
    assert not any("constraints" in plan for plan in observed["weight_plans"])


def test_prq_tuned_routed_call_requires_a_qualified_schedule(monkeypatch):
    monkeypatch.setattr(bolt, "supports_geometry", lambda geometry: True)
    monkeypatch.setattr(bolt, "packed_rows", lambda: range(1, 133))
    runtime, _ = _fake_runtime(monkeypatch, {})
    routed = bolt.TunedRouted(runtime)
    x = torch.zeros(8, 1024, dtype=torch.bfloat16)
    ids = torch.zeros(8, 22, dtype=torch.int32)
    weights = torch.zeros(8, 22)
    with pytest.raises(ValueError, match="requires the Full schedule"):
        routed(x, weights, ids, top22_prefix=True)
    with pytest.raises(ValueError, match="requires an explicit schedule"):
        routed(x, weights, ids, routed_event=1)
    with pytest.raises(ValueError, match="N-major packed routing"):
        routed(x, weights, ids, top22_full=False)


def _bolt_gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        return False
    try:
        prq._require_prq_b12x(prq.PRQ2)
    except ValueError:
        return False
    return bolt.supports_decode_device(torch.device("cuda"))


@pytest.mark.skipif(not _bolt_gpu(), reason="requires B12X Bolt decode on GB10")
@torch.inference_mode()
def test_prq_bolt_broad_routed_matches_ordinary_and_replays(monkeypatch):
    """The tuned Broad routed launch (N-major bank) matches the ordinary A16
    launch on the same bank, and a CUDA graph replay matches its eager call
    bitwise."""
    import vllm.forward_context as fc
    from vllm.config import CUDAGraphMode

    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 256, 1024, 1280, 22, "cuda"
    if not bolt.supports_geometry((experts, hidden, inter, top_k)):
        pytest.skip("FlashInfer without the Bolt top-22 geometries")
    # A FULL decode step: the ordinary call runs A16.
    context = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.FULL, attn_metadata=None
    )
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc, "get_forward_context", lambda: context)

    def planes(rows, k):
        seeds = torch.randint(0, 65536, (experts, rows, k // 8), dtype=torch.int32)
        signs = torch.randint(0, 2, (experts, rows, k // 128)) * 2 - 1
        scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
        return seeds.to(torch.uint16).view(torch.uint8).to(device), scales.to(device)

    moe = prq.get_b12x_fused_moe()
    runtime = prq.PrqMoERuntime(
        *planes(inter, hidden),
        *planes(hidden, inter),
        graph_sizes=(8, 16),
        decode_capacity=16,
        weight_constraints=moe.WeightPlanConstraints(
            required_packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR
        ),
    )
    routed = bolt.TunedRouted(runtime)
    try:
        assert runtime.experts.plan.prepared_format.packing.value == N_MAJOR
        for rows in (8, 16):
            x = (torch.randn(rows, hidden, device=device) * 0.125).bfloat16()
            ids = torch.stack(
                [torch.randperm(experts, device=device)[:top_k] for _ in range(rows)]
            ).to(torch.int32)
            probs = torch.softmax(torch.randn(rows, top_k, device=device), -1)
            ordinary = runtime(x, probs, ids)
            broad = routed(x, probs, ids, top22_full=False)
            torch.testing.assert_close(broad, ordinary, atol=2e-2, rtol=2e-2)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed = routed(x, probs, ids, top22_full=False)
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(replayed, broad)
    finally:
        routed.close()
        runtime.close()


def test_small_group_common_bank_needs_opt_in_and_g32(monkeypatch):
    """The opt-in common N-major bank serves trained PRQ2 G32 layers, whose
    generic staged A4 prefill is qualified on that bank. A G16 layer gets its
    single N-major bank only through retained G16 (with its own owner)."""
    pytest.importorskip("b12x")
    ns = SimpleNamespace
    parallel = ns(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        enable_dbo=False,
        use_sequence_parallel_moe=False,
    )
    config = ns(
        model_config=ns(hf_text_config=ns(model_type="nemotron_h_puzzle")),
        lora_config=None,
        parallel_config=parallel,
    )
    monkeypatch.setattr(bolt, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(bolt, "supports_decode_device", lambda device: True)
    monkeypatch.setattr(bolt, "supports_geometry", lambda geometry: True)
    monkeypatch.setattr(bolt, "_routed_geometry", lambda *a: (256, 1024, 2048, 22))
    layer = ns(w13_weight=ns(device=torch.device("cpu")))
    scales = (torch.ones(1), torch.ones(1))

    def selected(group, prefill_globals=None):
        method = ns(
            recipe=prq.PrqRecipe(prq.PRQ2, group, group),
            layout=ns(nonlinearity="relu2"),
        )
        return bolt.small_group_n_major_layer(
            method,
            layer,
            prefill_globals=prefill_globals,
            input_scales=scales,
            weight_scales_2=scales,
        )

    # Mixed decode is on by default; an explicit 0 turns it off.
    monkeypatch.setenv("VLLM_B12X_BOLT_MIXED_DECODE", "0")
    assert not selected(32)
    monkeypatch.delenv("VLLM_B12X_BOLT_MIXED_DECODE", raising=False)
    assert selected(32)
    assert not selected(32, prefill_globals=scales)
    assert not selected(128)
    assert not selected(16)
