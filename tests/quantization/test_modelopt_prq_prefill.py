# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GB10 prefill roles of PRQ layers: the host partition proof, the calibrated
B12X routed roles and the dense ReLU2 Down role against the ordinary PRQ
prefill path."""

from types import SimpleNamespace as NS

import pytest
import torch

import vllm.forward_context as fc
import vllm.model_executor.layers.quantization.modelopt_prq as prq
import vllm.model_executor.layers.quantization.modelopt_prq_prefill as prefill
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.quantization.utils.phase_split import (
    HostTokenPartition,
    host_token_partition,
    runner_host_partition,
)


@pytest.mark.parametrize(
    "lengths,decode",
    [((1, 1, 30), 2), ((1024,), 0), ((512, 512), 0), ((1, 8191), 1)],
)
def test_host_partition_counts_leading_decode_rows(lengths, decode):
    rows = sum(lengths)
    proof = host_token_partition(list(lengths), rows, rows + 3, 1)
    assert proof == HostTokenPartition(rows, decode, rows + 3, 1)
    assert proof.prefill_rows == rows - decode and proof.padding_rows == 3


@pytest.mark.parametrize(
    "lengths,logical,physical",
    [
        ((30, 1), 31, 31),  # decode after prefill
        ((4, 4), 9, 9),  # sum mismatch
        ((), 0, 0),
        ((0, 8), 8, 8),
        ((8,), 8, 7),  # physical below logical
    ],
)
def test_host_partition_rejects_unproven_counts(lengths, logical, physical):
    assert host_token_partition(list(lengths), logical, physical, 1) is None


def test_host_partition_rejects_tensor_counts():
    assert host_token_partition(torch.tensor([8]), 8, 8, 1) is None


@pytest.mark.parametrize("multimodal", [False, True])
def test_runner_partition_excludes_multimodal_runners(monkeypatch, multimodal):
    """A runner that accepts multimodal inputs gives no pure-prefill proof."""
    import vllm.v1.attention.backend as backend

    monkeypatch.setattr(backend, "max_decode_query_len", lambda config: 1)
    runner = NS(
        speculative_config=None,
        adaptive_verification=None,
        pcp_manager=None,
        dcp_size=1,
        dp_size=1,
        parallel_config=NS(tensor_parallel_size=1),
        use_pp=False,
        supports_mm_inputs=multimodal,
        is_encoder_decoder=False,
        is_pooling_model=False,
        decode_query_len=1,
        vllm_config=None,
    )
    batch = NS(
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
        num_tokens=1024,
        num_tokens_after_padding=1024,
        num_scheduled_tokens=[1024],
    )
    step = NS(scheduled_spec_decode_tokens={})
    proof = runner_host_partition(runner, step, batch, 1)
    assert (proof is None) is multimodal
    assert multimodal or proof.prefill_rows == 1024


def _context(monkeypatch, proof, mode=CUDAGraphMode.NONE):
    context = NS(
        host_token_partition=proof, cudagraph_runtime_mode=mode, attn_metadata=None
    )
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc, "get_forward_context", lambda: context)


@pytest.mark.parametrize("lengths", [(1024,), (100, 924), (8192,)])
def test_pure_prefill_requires_exact_zero_decode_proof(monkeypatch, lengths):
    rows = sum(lengths)
    _context(monkeypatch, host_token_partition(list(lengths), rows, rows, 1))
    assert prefill.pure_prefill_proven(rows)
    assert not prefill.pure_prefill_proven(rows - 1)


@pytest.mark.parametrize(
    "proof",
    [
        None,
        HostTokenPartition(1024, 1, 1024, 1),  # mixed
        HostTokenPartition(1023, 0, 1024, 1),  # padded
    ],
)
def test_pure_prefill_rejects_mixed_padded_or_missing_proof(monkeypatch, proof):
    _context(monkeypatch, proof)
    assert not prefill.pure_prefill_proven(1024)


def test_pure_prefill_rejects_full_graphs_and_no_context(monkeypatch):
    _context(monkeypatch, HostTokenPartition(1024, 0, 1024, 1), CUDAGraphMode.FULL)
    assert not prefill.pure_prefill_proven(1024)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)
    assert not prefill.pure_prefill_proven(1024)


def _w2s_weights(seeds, scales, codec, group, g):
    """Float weights of one expert as the W2-s A4 kernels read them:
    E2M1(seed) * T_G[SF] * G."""
    from flashinfer.experimental.bolt._lib.prq_codec import w2s_scale_table

    from tests.quantization.test_modelopt_prq import _dequant

    table = w2s_scale_table(g.reshape(1).float()).reshape(128).to(scales.device)
    sf = scales.view(torch.uint8)
    mapped = table[(sf & 0x7F).long()] | (sf & 0x80)
    return _dequant(seeds, mapped.view(torch.float8_e4m3fn), codec, group) * float(g)


def _w2s_a4_reference(x, probs, ids, w13, w2, globals_, scales, codec, group, h_mul):
    """Calibrated W2-s A4 MoE in PyTorch: static-input A4 FC1, ReLU2, BF16 H
    quantized to NVFP4 with the FC2 input multiplier, A4 FC2. `h_mul` picks
    the H payload: x * (1 / scale) as the native FP4 H payload of the fused
    roles, or x / scale as the scalar quantizer of the ordinary path."""
    from tests.quantization.test_modelopt_prq import _nvfp4_quant

    q1 = _nvfp4_quant(x, 1 / float(scales[0]))
    out = torch.zeros(x.shape, device=x.device)
    for e in range(w13[0].shape[0]):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel():
            up = _w2s_weights(w13[0][e], w13[1][e], codec, group, globals_[0][e])
            down = _w2s_weights(w2[0][e], w2[1][e], codec, group, globals_[1][e])
            h = torch.relu(q1[tok] @ up.T) ** 2
            q2 = _nvfp4_quant(h.bfloat16(), 1 / float(scales[1]), divide=not h_mul)
            out.index_add_(0, tok, probs[tok, slot, None] * (q2 @ down.T))
    return out.bfloat16().float()


def _gb10_48():
    if not torch.cuda.is_available():
        return False
    try:
        prq._require_prq_b12x(prq.PRQ2)
        import flashinfer.experimental.bolt.moe.nemotron_h_prefill  # noqa: F401
    except (ImportError, ValueError):
        return False
    return prefill.ordinary_prefill_device(torch.device("cuda"))


def _planes(lead, rows, k, codec, group):
    halves = 2 if codec.seed_dtype == torch.int32 else 1
    cols = codec.seed_columns(k) * halves
    seeds = torch.randint(0, 65536, (*lead, rows, cols), dtype=torch.int32).to(
        torch.uint16
    )
    signs = torch.randint(0, 2, (*lead, rows, k // group)) * 2 - 1
    scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
    return seeds.view(torch.uint8).cuda(), scales.cuda()


@pytest.mark.skipif(not _gb10_48(), reason="requires B12X prefill on a 48-SM GB10")
@torch.inference_mode()
@pytest.mark.parametrize(
    "algo,group,experts,inter,role",
    [
        ("PRQ2", 32, 512, 2304, "calibrated_row"),
        ("PRQ2", 32, 384, 2304, "calibrated_row_a4_p2_g32_raw_l34_v1"),
        ("PRQ2", 32, 320, 2048, "calibrated_row_a4_p2_g32_raw_e320_i2048_v48"),
        ("PRQ2", 32, 448, 2304, "calibrated_row_a4_p2_g32_raw_e448_i2304_v48"),
        ("PRQ2", 16, 256, 2304, "calibrated_row_a4_p2_g16_raw_e256_i2304_v44"),
        ("PRQ1", 128, 256, 2048, "calibrated_row_a4_p1_dual32_premapped_fullk_v214"),
        ("PRQ1", 128, 256, 1280, "calibrated_row_a4_p1_dual32_raw_e256_i1280_v44"),
        ("PRQ1", 128, 256, 1536, "calibrated_row_a4_p1_dual32_raw_e256_i1536_v50"),
        ("PRQ1", 128, 384, 2048, "calibrated_row_a4_p1_dual32_raw_e384_i2048_v50"),
        # N-major P2/G128 bank: the 188 role at 1K, the fused large-8K role at 8K.
        ("PRQ2", 128, 512, 2560, "calibrated_"),
    ],
)
@pytest.mark.parametrize("rows", [1024, 8192])
def test_calibrated_row_prefill_matches_ordinary_path(
    monkeypatch, algo, group, experts, inter, role, rows
):
    """The selected ROW role runs only with a host proof and matches the
    ordinary W2-s PRQ prefill on the same bank and calibration."""
    codec = prq.PRQ_CODECS[algo]
    recipe = prq.PrqRecipe(codec, group, group, codec.default_codebook)
    hidden, top_k = 1024, 22
    torch.manual_seed(0)
    w13 = _planes((experts,), inter, hidden, codec, group)
    w2 = _planes((experts,), hidden, inter, codec, group)
    globals_ = (
        torch.rand(experts) * 0.5 + 0.75,
        torch.rand(experts) * 0.5 + 0.75,
    )
    scales = (torch.tensor([0.25]), torch.tensor([0.5]))
    n_major = None
    if group == 128 and algo == "PRQ2":
        # The N-major bank, as the decode dispatch asks for it.
        moe = prq.get_b12x_fused_moe()
        n_major = moe.WeightPlanConstraints(
            required_packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR
        )

    def make(constraints):
        return prq.PrqMoERuntime(
            *w13,
            *w2,
            recipe=recipe,
            graph_sizes=(),
            decode_capacity=64,
            prefill_globals=globals_,
            input_scales=scales,
            weight_constraints=constraints,
        )

    runtime = make(n_major)
    runtime.prefill_rows = 8192
    runtime.routed_prefill = prefill.make_routed_prefill(runtime, globals_, scales)
    # An N-major bank runs its other prefill A16 (no W2-s readers), so its
    # roles are checked against a PyTorch W2-s A4 reference with the role's
    # H payload; the ordinary W2-s A4 path of a row-major bank checks that
    # reference.
    reference = None if n_major is None else make(None)
    try:
        x = (torch.randn(rows, hidden, device="cuda") * 0.25).bfloat16()
        ids = torch.stack(
            [torch.randperm(experts, device="cuda")[:top_k] for _ in range(rows)]
        ).to(torch.int32)
        probs = torch.softmax(torch.randn(rows, top_k, device="cuda"), -1)

        monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)
        ordinary = runtime(x, probs, ids).float()
        assert not runtime.routed_prefill._executions
        if reference is not None:
            assert runtime.a16_prefill and not runtime.w2s and reference.w2s
            a4 = reference(x, probs, ids).float()
            # A16 against W2-s A4 differs by the A4 activation noise of these
            # synthetic weights (rel L2 about 0.18); a wrong bank is far off.
            assert ((ordinary - a4).norm() / a4.norm()).item() < 0.25
            ordinary = a4

        _context(monkeypatch, host_token_partition([rows], rows, rows, 1))
        selected = runtime(x, probs, ids).float()
        (key,) = runtime.routed_prefill._executions
        assert key[:2] == (rows, top_k) and key[2].startswith(role)
        if (algo, group, experts) == ("PRQ2", 128, 512):
            assert key[2] == (
                "calibrated_nmajor_large8k_fused_v226"
                if rows == 8192
                else "calibrated_188_a4"
            )
        elif (algo, experts) == ("PRQ2", 512):
            hfast = rows == 8192
            assert (key[2] == "calibrated_row_fc12_hfast_v208") is hfast

        def row_error(out, ref):
            err = (out - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
            return err.max().item()

        if reference is not None:

            def torch_ref(h_mul):
                return _w2s_a4_reference(
                    x, probs, ids, w13, w2, globals_, scales, codec, group, h_mul
                )

            # The ordinary W2-s A4 path divides by the H block scale; the
            # fused large-8K role writes the native FP4 H payload (x * 1/scale).
            scalar_h = torch_ref(False)
            assert row_error(ordinary, scalar_h) < 0.05
            fused = key[2] == "calibrated_nmajor_large8k_fused_v226"
            ordinary = torch_ref(True) if fused else scalar_h
        assert row_error(selected, ordinary) < 0.05, row_error(selected, ordinary)

        # A mixed step keeps the ordinary path.
        _context(monkeypatch, host_token_partition([1, rows - 1], rows, rows, 1))
        assert runtime.routed_prefill(x, probs, ids) is None
        assert len(runtime.routed_prefill._executions) == 1
    finally:
        runtime.close()
        if reference is not None:
            reference.close()


@pytest.mark.skipif(not _gb10_48(), reason="requires B12X prefill on a 48-SM GB10")
@torch.inference_mode()
@pytest.mark.parametrize("retained", [False, True])
def test_static_input_scales_select_unit_calibrated_role(monkeypatch, retained):
    """Static input scales and per-expert weight_scale_2 without prefill
    globals select the calibrated role with unit globals; it computes the
    ordinary A4 path. This geometry takes the retained G16 bank (its leaf
    needs the worker workspace manager); the pinned ROW bank keeps the
    fallback role covered."""
    from vllm.v1.worker import workspace

    if not retained:
        monkeypatch.setattr(prq, "retained_g16_packing_supported", lambda *a: False)
    codec = prq.PRQ_CODECS["PRQ2"]
    experts, inter, hidden, top_k, rows = 256, 2304, 1024, 22, 1024
    torch.manual_seed(0)
    w13 = _planes((experts,), inter, hidden, codec, 16)
    w2 = _planes((experts,), hidden, inter, codec, 16)
    scales = (torch.tensor([0.25]), torch.tensor([0.5]))
    runtime = prq.PrqMoERuntime(
        *w13,
        *w2,
        recipe=prq.PrqRecipe(codec, 16, 16),
        graph_sizes=(),
        decode_capacity=64,
        input_scales=scales,
        weight_scales_2=(torch.rand(experts) + 0.5, torch.rand(experts) + 0.5),
    )
    runtime.prefill_rows = rows
    runtime.routed_prefill = prefill.make_routed_prefill(runtime, None, scales)
    assert runtime.calibrated_retained_g16 == retained
    try:
        if retained:
            workspace.init_workspace_manager(torch.device("cuda"))
        x = (torch.randn(rows, hidden, device="cuda") * 0.25).bfloat16()
        ids = torch.stack(
            [torch.randperm(experts, device="cuda")[:top_k] for _ in range(rows)]
        ).to(torch.int32)
        probs = torch.softmax(torch.randn(rows, top_k, device="cuda"), -1)
        monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)
        ordinary = runtime(x, probs, ids).float()
        _context(monkeypatch, host_token_partition([rows], rows, rows, 1))
        selected = runtime(x, probs, ids).float()
        if retained:
            assert not runtime.routed_prefill._executions
            assert rows in runtime.routed_prefill._retained_executions
        else:
            (key,) = runtime.routed_prefill._executions
            assert key[2] == "calibrated_row_a4_p2_g16_raw_e256_i2304_v44"
        err = (selected - ordinary).norm(dim=-1) / ordinary.norm(dim=-1).clamp_min(
            1e-12
        )
        assert err.max().item() < 0.05, err.max().item()
    finally:
        if retained:
            workspace.reset_workspace_manager()
        runtime.close()


@pytest.mark.skipif(not _gb10_48(), reason="requires B12X prefill on a 48-SM GB10")
@torch.inference_mode()
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("rows", [1024, 8192])
def test_relu2_down_input_transform_matches_activation_then_down(
    monkeypatch, rows, native
):
    """Calibrated PRQ2/G16 shared Down (K5376, N4096): in a proven pure-prefill
    step the Down quantizer applies ReLU2 to the raw Up output, exactly as the
    ReLU2 activation followed by the ordinary A4 Down."""
    from flashinfer.experimental.bolt._lib.prq_codec import w2s_global

    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    codec = prq.PRQ2
    torch.manual_seed(0)
    seeds, scales = _planes((), 4096, 5376, codec, 16)
    g = w2s_global((6.0 * scales.float().abs().max() * 2.1).reshape(1).bfloat16().cpu())
    runtime = prq.PrqLinearRuntime(
        seeds,
        scales,
        codec=codec,
        capacity=8192,
        graph_sizes=(),
        decode_capacity=32,
        codebook=codec.default_codebook,
        prefill_global=g,
        input_scale=torch.tensor([0.5]),
        prefill_relu2=True,
    )
    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.runtime = runtime
    layer = NS(_prq_relu2_down_prefill=True)
    act = object.__new__(ReLUSquaredActivation)  # no vLLM config needed
    torch.nn.Module.__init__(act)
    act.op = torch.ops._C.relu_squared  # what __init__ sets on CUDA
    act._forward_method = act.forward_native if native else act.forward_cuda
    raw = (torch.randn(rows, 5376, device="cuda") * 0.5).bfloat16()

    monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)
    assert method.select_relu2_input_transform(layer, raw, act) is None
    reference = runtime(act(raw))

    _context(monkeypatch, host_token_partition([rows], rows, rows, 1))
    transform = method.select_relu2_input_transform(layer, raw, act)
    assert transform == (
        "relu2_native_then_bf16_v1" if native else "relu2_cuda_then_bf16_v1"
    )
    fused = method.apply_with_input_transform(layer, raw, input_transform=transform)
    assert torch.equal(fused, reference)
    assert (rows, transform) in runtime.prefill_relu2_roles

    # A mixed step keeps the activation.
    _context(monkeypatch, host_token_partition([1, rows - 1], rows, rows, 1))
    assert method.select_relu2_input_transform(layer, raw, act) is None


def _paired_atomic_owner(monkeypatch):
    from flashinfer.experimental.bolt.moe import fused_moe as moe
    from flashinfer.experimental.bolt.moe.nemotron_h_prefill import plan_calibrated_routed_prefill
    from flashinfer.experimental.bolt.preparation import DeviceIdentity

    owner = prefill.PrqRoutedPrefill.__new__(prefill.PrqRoutedPrefill)
    owner._identity = DeviceIdentity(
        vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="gb10"
    )
    owner._view = NS(
        generic_experts=NS(
            _impl=NS(representation=NS(value=NS(prq1_paired_seeds=True)))
        )
    )
    owner.runtime = NS(
        device=torch.device("cpu"),
        moe=moe,
        experts=NS(
            plan=NS(prepared_format=NS(packing=moe.WeightPacking.PRQ1_COMPACT_PAIRED))
        ),
    )
    owner._geometry = lambda: (256, 1024, 1280)
    owner._is_row = lambda: True
    owner.view = lambda: owner._view
    owner.row_format = lambda: "p1_dual32_raw_e256_i1280"
    owner.row_role = lambda rows, top_k: "old_ordered_role"
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    monkeypatch.setattr(
        plan_calibrated_routed_prefill, "supports_paired_atomic_w1", True, raising=False
    )
    return owner


def test_paired_atomic_w1_actual_owner_role_and_old_api(monkeypatch):
    from flashinfer.experimental.bolt.moe.nemotron_h_prefill import plan_calibrated_routed_prefill

    owner = _paired_atomic_owner(monkeypatch)
    assert owner._paired_atomic_w1(1024, 22)
    assert (
        owner._calibrated_role(1024, 22) == "calibrated_paired_prq1_atomic_w1_fp32_v1"
    )
    assert owner._calibrated_role(8192, 22) == "old_ordered_role"
    monkeypatch.delattr(plan_calibrated_routed_prefill, "supports_paired_atomic_w1")
    assert not owner._paired_atomic_w1(1024, 22)
    assert owner._calibrated_role(1024, 22) == "old_ordered_role"


@pytest.mark.parametrize(
    "bad",
    ["row", "topk", "geometry", "bank", "paired", "identity", "deterministic", "view"],
)
def test_paired_atomic_w1_actual_owner_declines(monkeypatch, bad):
    owner = _paired_atomic_owner(monkeypatch)
    rows, top_k = 1024, 22
    if bad == "row":
        rows = 2048
    if bad == "topk":
        top_k = 8
    if bad == "geometry":
        owner._geometry = lambda: (256, 1024, 1536)
    if bad == "bank":
        owner.runtime.experts.plan.prepared_format.packing = object()
    if bad == "paired":
        owner._view.generic_experts._impl.representation.value.prq1_paired_seeds = False
    if bad == "identity":
        owner._identity = NS(compute_capability=(12, 1), sm_count=40)
    if bad == "deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    if bad == "view":
        owner._view = None
    assert not owner._paired_atomic_w1(rows, top_k)


def test_paired_atomic_w1_preserves_device_decline(monkeypatch):
    owner = _paired_atomic_owner(monkeypatch)
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: False)
    assert owner._calibrated_role(1024, 22) is None


def test_live_range_row_owner_does_not_depend_on_an_earlier_view_check(monkeypatch):
    # The warm-up compile pass can be the first caller. It must select the same
    # ROW owner as the later no-compilation rebind, which finds the view set.
    owner = prefill.PrqRoutedPrefill.__new__(prefill.PrqRoutedPrefill)
    owner.calibration = object()
    owner.retained_g32_family = None
    owner.runtime = NS(device=torch.device("cpu"), calibrated_retained_g16=False)
    owner._identity = None
    owner._view = None
    row_view = NS(role_kind="row_a4_generic")

    def view():
        owner._view = row_view
        return row_view

    owner.view = view
    owner._nmajor_geometry = lambda: False
    owner._geometry = lambda: (256, 1024, 2048)
    owner.row_format = lambda: "p1_dual32_premapped_fullk"
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    first = owner._select_live_range(8191, 22)
    again = owner._select_live_range(8191, 22)
    assert first is not None and again is not None
    key = (8192, 22, "calibrated_row_paired_live", id(row_view))
    assert first[0] == again[0] == key


@pytest.mark.parametrize("inter", (1280, 2048))
def test_paired_atomic_w1_actual_loader_bank_constraints(monkeypatch, inter):
    import vllm.model_executor.layers.quantization.modelopt_prq_bolt as bolt
    from flashinfer.experimental.bolt.moe import fused_moe as moe

    monkeypatch.setenv("VLLM_B12X_BOLT_MIXED_DECODE", "1")
    config = NS(
        model_config=NS(hf_text_config=NS(model_type="nemotron_h_puzzle")),
        lora_config=None,
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            enable_dbo=False,
            use_sequence_parallel_moe=False,
        ),
    )
    monkeypatch.setattr(bolt, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(bolt, "supports_decode_device", lambda device: True)
    method = NS(
        recipe=NS(
            codec=NS(quant_algo="PRQ1"),
            group_size=128,
            w2_group_size=128,
            codebook="dual32",
        ),
        layout=NS(nonlinearity="relu2", w13_parts=1),
        codec=NS(in_features=lambda size: 1024),
        moe=NS(experts_per_token=22),
    )
    # Shape-only unit-test source; loader guard does not read or expand these weights.
    layer = NS(w13_weight=torch.empty(1, dtype=torch.int16).expand(256, inter, 64))
    kwargs = dict(
        prefill_globals=None,
        input_scales=(torch.ones(256), torch.ones(256)),
        weight_scales_2=(torch.ones(256), torch.ones(256)),
    )
    constraint = bolt.paired_prq1_constraints(method, layer, **kwargs)
    assert constraint.required_packing is moe.WeightPacking.PRQ1_COMPACT_PAIRED
    assert (
        bolt.paired_prq1_constraints(method, layer, **(kwargs | {"input_scales": None}))
        is None
    )
    assert (
        bolt.paired_prq1_constraints(
            method, layer, **(kwargs | {"weight_scales_2": None})
        )
        is None
    )
    assert (
        bolt.paired_prq1_constraints(
            method,
            layer,
            **(kwargs | {"prefill_globals": (torch.ones(256), torch.ones(256))}),
        )
        is None
    )
    method.recipe.group_size = 32
    assert bolt.paired_prq1_constraints(method, layer, **kwargs) is None
    method.recipe.group_size = 128
    # Mixed decode is on by default on this branch; 0 turns it off.
    monkeypatch.setenv("VLLM_B12X_BOLT_MIXED_DECODE", "0")
    assert bolt.paired_prq1_constraints(method, layer, **kwargs) is None


@pytest.mark.parametrize(
    "advertised,enabled",
    [
        ((2048, 4096, 8192), (2048, 4096)),
        ((2048,), (2048,)),
        ((4096,), (4096,)),
        (None, ()),
        ([2048], ()),
        ((2048.0, 4096), ()),
        ((1024, 8192), ()),
    ],
)
def test_calibrated_large_middle_selection(monkeypatch, advertised, enabled):
    moe = pytest.importorskip("flashinfer.experimental.bolt.moe.fused_moe")
    pre = pytest.importorskip("flashinfer.experimental.bolt.moe.nemotron_h_prefill")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    planner = pre.plan_calibrated_routed_prefill
    if advertised is None:
        monkeypatch.delattr(planner, "large_fused_rows", raising=False)
    else:
        monkeypatch.setattr(planner, "large_fused_rows", advertised, raising=False)
    source = NS(prq_codec="p2", prq2_group_size=128)
    bank = NS(packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR)
    experts = NS(
        num_experts=512,
        intermediate_size=2560,
        plan=NS(source=source, prepared_format=bank),
    )
    runtime = NS(moe=moe, experts=experts, hidden=1024, device=torch.device("cpu"))
    owner = prefill.PrqRoutedPrefill(runtime, object())
    owner._view_checked, owner._view = True, object()
    assert owner._select(1024, 22)[0][2] == "calibrated_188_a4"
    assert owner._select(8192, 22)[0][2] == "calibrated_nmajor_large8k_fused_v226"
    for rows in (2048, 4096):
        selected = owner._select(rows, 22)
        if rows in enabled:
            assert selected[0] == (
                rows,
                22,
                "calibrated_nmajor_large_middle_fused_v1",
                id(owner._view),
            )
        else:
            assert selected is None
        assert owner._select(rows, 21) is None
        assert owner._select(float(rows), 22) is None
        assert owner._select(rows + 1, 22) is None
        for target, name, other in (
            (experts, "num_experts", 384),  # E448/I2560 has its own calibrated role.
            (experts, "intermediate_size", 2304),
            (runtime, "hidden", 2048),
            (source, "prq2_group_size", 32),
            (bank, "packing", None),
        ):
            with monkeypatch.context() as guard:
                guard.setattr(target, name, other)
                assert owner._select(rows, 22) is None
        with monkeypatch.context() as guard:
            guard.setattr(prefill, "ordinary_prefill_device", lambda device: False)
            assert owner._select(rows, 22) is None


@pytest.mark.parametrize(
    "advertised,enabled",
    [
        ((2048, 4096, 8192), (2048, 4096)),
        ((2048,), (2048,)),
        ((4096,), (4096,)),
        (None, ()),
        ([2048], ()),
        ((2048.0, 4096), ()),
        ((1024, 8192), ()),
    ],
)
def test_calibrated_l10_nonfused_middle_selection(monkeypatch, advertised, enabled):
    moe = pytest.importorskip("flashinfer.experimental.bolt.moe.fused_moe")
    pre = pytest.importorskip("flashinfer.experimental.bolt.moe.nemotron_h_prefill")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    planner = pre.plan_calibrated_routed_prefill
    if advertised is None:
        monkeypatch.delattr(planner, "nonfused_middle_rows", raising=False)
    else:
        monkeypatch.setattr(planner, "nonfused_middle_rows", advertised, raising=False)
    source = NS(prq_codec="p2", prq2_group_size=128)
    bank = NS(packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR)
    experts = NS(
        num_experts=256,
        intermediate_size=2304,
        plan=NS(source=source, prepared_format=bank),
    )
    runtime = NS(moe=moe, experts=experts, hidden=1024, device=torch.device("cpu"))
    owner = prefill.PrqRoutedPrefill(runtime, object())
    owner._view_checked, owner._view = True, object()
    assert owner._select(1024, 22)[0][2] == "calibrated_nmajor_a4_e256_i2304_v50"
    assert owner._select(8192, 22)[0][2] == "calibrated_nmajor_a4_e256_i2304_v50"
    for rows in (2048, 4096):
        selected = owner._select(rows, 22)
        if rows in enabled:
            assert selected[0] == (
                rows,
                22,
                "calibrated_nmajor_a4_e256_i2304_v50",
                id(owner._view),
            )
        else:
            assert selected is None
        assert owner._select(rows, 21) is None
        assert owner._select(float(rows), 22) is None
        assert owner._select(rows + 1, 22) is None
        for target, name, other in (
            (experts, "num_experts", 448),
            (experts, "intermediate_size", 2560),
            (runtime, "hidden", 2048),
            (source, "prq2_group_size", 32),
            (bank, "packing", None),
        ):
            with monkeypatch.context() as guard:
                guard.setattr(target, name, other)
                assert owner._select(rows, 22) is None
        with monkeypatch.context() as guard:
            guard.setattr(prefill, "ordinary_prefill_device", lambda device: False)
            assert owner._select(rows, 22) is None


@pytest.mark.parametrize(
    "geometry",
    [(256, 1024, 2304), (256, 1024, 2048), (448, 1024, 2560), (320, 1024, 2304)],
)
@pytest.mark.parametrize("rows", [2048, 4096])
def test_calibrated_nonfused_middle_uses_backend_geometry_catalog(geometry, rows):
    owner = object.__new__(prefill.PrqRoutedPrefill)
    owner._nonfused_middle_rows = (2048, 4096)
    owner._nonfused_middle_geometries = (geometry,)
    owner._geometry = lambda: geometry
    owner._nmajor_geometry = lambda: True
    assert owner._nonfused_middle(rows, 22)
    assert not owner._nonfused_middle(rows, 21)
    owner._nmajor_geometry = lambda: False
    assert not owner._nonfused_middle(rows, 22)


@pytest.mark.parametrize(
    "advertised,enabled",
    [
        ((1024, 2048, 4096, 8192), (1024, 2048, 4096, 8192)),
        ((1024, 4096), (1024, 4096)),
        (None, ()),
        ([1024], ()),
        ((8192.0, 2048), ()),
        ((True, 4096), ()),
        ((1536, 3072), ()),
    ],
)
def test_calibrated_large_e448_advertised_fusion(monkeypatch, advertised, enabled):
    moe = pytest.importorskip("flashinfer.experimental.bolt.moe.fused_moe")
    pre = pytest.importorskip("flashinfer.experimental.bolt.moe.nemotron_h_prefill")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    planner = pre.plan_calibrated_routed_prefill
    if advertised is None:
        monkeypatch.delattr(planner, "e448_i2560_fused_rows")
    else:
        monkeypatch.setattr(planner, "e448_i2560_fused_rows", advertised)
    source = NS(prq_codec="p2", prq2_group_size=128)
    bank = NS(packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR)
    experts = NS(
        num_experts=448,
        intermediate_size=2560,
        plan=NS(source=source, prepared_format=bank),
    )
    runtime = NS(moe=moe, experts=experts, hidden=1024, device=torch.device("cpu"))
    owner = prefill.PrqRoutedPrefill(runtime, object())
    owner._view_checked, owner._view = True, object()
    for rows in (1024, 2048, 4096, 8192):
        role = (
            "calibrated_nmajor_e448_i2560_drain_v1"
            if rows in enabled
            else "calibrated_nmajor_a4_e448_i2560_v50"
        )
        assert owner._select(rows, 22)[0] == (rows, 22, role, id(owner._view))
        assert owner._large_fused(rows, 22) is (rows in enabled)
        assert not owner._large_fused(float(rows), 22)
        assert owner._select(rows, 21) is None
        assert owner._select(rows + 1, 22) is None
        with monkeypatch.context() as guard:
            guard.setattr(source, "prq2_group_size", 32)
            assert owner._select(rows, 22) is None
        with monkeypatch.context() as guard:
            guard.setattr(prefill, "ordinary_prefill_device", lambda device: False)
            assert owner._select(rows, 22) is None


@pytest.mark.parametrize(
    ("advertised", "unit", "enabled"),
    [
        ((1024, 2048, 4096, 8192), True, (1024, 2048, 4096, 8192)),
        ((2048, 4096), True, (2048, 4096)),
        ((1024, 2048, 4096, 8192), False, ()),
        (None, True, ()),
        ((True, 4096), True, ()),
        ((1536, 3072), True, ()),
    ],
)
def test_calibrated_e320_unit_g_capability(monkeypatch, advertised, unit, enabled):
    moe = pytest.importorskip("flashinfer.experimental.bolt.moe.fused_moe")
    pre = pytest.importorskip("flashinfer.experimental.bolt.moe.nemotron_h_prefill")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    planner = pre.plan_calibrated_routed_prefill
    if advertised is None:
        monkeypatch.delattr(planner, "e320_i2560_fused_rows", raising=False)
    else:
        monkeypatch.setattr(planner, "e320_i2560_fused_rows", advertised, raising=False)
    source = NS(prq_codec="p2", prq2_group_size=128)
    packing = NS(packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR)
    experts = NS(
        num_experts=320,
        intermediate_size=2560,
        plan=NS(source=source, prepared_format=packing),
    )
    runtime = NS(moe=moe, experts=experts, hidden=1024, device=torch.device("cpu"))
    owner = prefill.PrqRoutedPrefill(runtime, object())
    owner._view_checked = True
    owner._view = NS(e320_unit_g_drain=unit)
    for rows in (1024, 2048, 4096, 8192):
        picked = owner._select(rows, 22)
        if rows in enabled:
            assert picked[0][2] == "calibrated_nmajor_e320_i2560_unit_g_drain_v1"
        elif rows in (1024, 8192):
            assert picked[0][2] == "calibrated_nmajor_a4_e320_i2560_v50"
        else:
            assert picked is None
        assert not owner._large_fused(float(rows), 22)
        assert owner._select(rows, 21) is None
        assert owner._select(rows + 1, 22) is None
    with monkeypatch.context() as guard:
        guard.setattr(prefill, "ordinary_prefill_device", lambda device: False)
        assert owner._select(1024, 22) is None
    with monkeypatch.context() as guard:
        guard.setattr(source, "prq2_group_size", 32)
        assert owner._select(1024, 22) is None


@pytest.mark.parametrize(
    ("advertised", "unit", "enabled"),
    [
        (
            tuple((256, rows) for rows in (1024, 2048, 4096, 8192))
            + ((448, 1024), (448, 8192)),
            True,
            (1024, 2048, 4096, 8192),
        ),
        (((256, 1024),), True, (1024,)),
        (((256, 1024),), False, ()),
        (None, True, ()),
        (((256, True),), True, ()),
        (((256, 1536),), True, ()),
    ],
)
def test_calibrated_i2304_unit_g_capability(monkeypatch, advertised, unit, enabled):
    moe = pytest.importorskip("flashinfer.experimental.bolt.moe.fused_moe")
    pre = pytest.importorskip("flashinfer.experimental.bolt.moe.nemotron_h_prefill")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    planner = pre.plan_calibrated_routed_prefill
    if advertised is None:
        monkeypatch.delattr(planner, "i2304_unit_g_fused_cells", raising=False)
    else:
        monkeypatch.setattr(
            planner, "i2304_unit_g_fused_cells", advertised, raising=False
        )
    source = NS(prq_codec="p2", prq2_group_size=128)
    packing = NS(packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR)
    experts = NS(
        num_experts=256,
        intermediate_size=2304,
        plan=NS(source=source, prepared_format=packing),
    )
    runtime = NS(moe=moe, experts=experts, hidden=1024, device=torch.device("cpu"))
    owner = prefill.PrqRoutedPrefill(runtime, object())
    owner._view_checked = True
    owner._view = NS(i2304_unit_g_drain=unit)
    for rows in (1024, 2048, 4096, 8192):
        expected = (
            "calibrated_nmajor_i2304_unit_g_drain_v1"
            if rows in enabled
            else "calibrated_nmajor_a4_e256_i2304_v50"
        )
        assert owner._select(rows, 22)[0][2] == expected
        assert not owner._large_fused(float(rows), 22)
        assert owner._select(rows, 21) is None
        assert owner._select(rows + 1, 22) is None
    aliased = prefill.PrqRoutedPrefill(
        NS(
            moe=moe,
            experts=NS(num_experts=448, intermediate_size=2304, plan=experts.plan),
            hidden=1024,
            device=torch.device("cpu"),
        ),
        object(),
    )
    aliased._view_checked, aliased._view = True, owner._view
    for rows in (1024, 8192):
        e448_fused = unit and (448, rows) in (advertised or ())
        expected = (
            "calibrated_nmajor_i2304_unit_g_drain_v1"
            if e448_fused
            else "calibrated_nmajor_a4_e448_i2304_v50"
        )
        assert aliased._select(rows, 22)[0][2] == expected
    # FlashInfer may qualify E448/I2304 middle rows for the nonfused role.
    supports = getattr(planner, "supports_nonfused_rows", None)
    for rows in (2048, 4096):
        selected = aliased._select(rows, 22)
        if callable(supports) and supports(448, 1024, 2304, rows):
            assert selected[0][2] == "calibrated_nmajor_a4_e448_i2304_v50"
        else:
            assert selected is None
    with monkeypatch.context() as guard:
        guard.setattr(prefill, "ordinary_prefill_device", lambda device: False)
        assert owner._select(1024, 22) is None
    with monkeypatch.context() as guard:
        guard.setattr(source, "prq2_group_size", 32)
        assert owner._select(1024, 22) is None


@pytest.mark.parametrize(
    ("advertised", "unit", "enabled", "e256_middle"),
    [
        (
            (
                (256, 1024),
                (256, 2048),
                (256, 4096),
                (256, 8192),
                (384, 1024),
                (384, 8192),
            ),
            True,
            (1024, 8192),
            (2048, 4096),
        ),
        (((256, 1024), (384, 1024)), True, (1024,), ()),
        (((256, 1024), (384, 1024)), False, (), ()),
        (None, True, (), ()),
        (((256, True), (384, True)), True, (), ()),
        (((256, 2048), (384, 4096)), True, (), (2048,)),
    ],
)
def test_calibrated_i2048_unit_g_capability(
    monkeypatch, advertised, unit, enabled, e256_middle
):
    moe = pytest.importorskip("flashinfer.experimental.bolt.moe.fused_moe")
    pre = pytest.importorskip("flashinfer.experimental.bolt.moe.nemotron_h_prefill")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    planner = pre.plan_calibrated_routed_prefill
    if advertised is None:
        monkeypatch.delattr(planner, "i2048_unit_g_fused_cells", raising=False)
    else:
        monkeypatch.setattr(
            planner, "i2048_unit_g_fused_cells", advertised, raising=False
        )
    source = NS(prq_codec="p2", prq2_group_size=128)
    packing = NS(packing=moe.WeightPacking.PRQ2_COMPACT_N_MAJOR)
    for experts in (256, 384):
        weight_owner = NS(
            num_experts=experts,
            intermediate_size=2048,
            plan=NS(source=source, prepared_format=packing),
        )
        runtime = NS(
            moe=moe, experts=weight_owner, hidden=1024, device=torch.device("cpu")
        )
        owner = prefill.PrqRoutedPrefill(runtime, object())
        owner._view_checked = True
        owner._view = NS(i2048_unit_g_drain=unit)
        for rows in (1024, 8192):
            expected = (
                "calibrated_nmajor_i2048_unit_g_drain_v1"
                if rows in enabled
                else f"calibrated_nmajor_a4_e{experts}_i2048_v50"
            )
            assert owner._select(rows, 22)[0][2] == expected
            assert not owner._large_fused(float(rows), 22)
            assert owner._select(rows, 21) is None
        for rows in (2048, 4096):
            selected = owner._select(rows, 22)
            if experts == 256:
                expected = (
                    "calibrated_nmajor_i2048_unit_g_drain_v1"
                    if rows in e256_middle
                    else "calibrated_nmajor_a4_e256_i2048_v50"
                )
                assert selected[0][2] == expected
            else:
                # FlashInfer may qualify E384/I2048 middle rows for the
                # nonfused role; the drain stays at 1K/8K for E384.
                supports = getattr(planner, "supports_nonfused_rows", None)
                if callable(supports) and supports(384, 1024, 2048, rows):
                    assert selected[0][2] == "calibrated_nmajor_a4_e384_i2048_v50"
                else:
                    assert selected is None
                assert not owner._large_fused(rows, 22)
        with monkeypatch.context() as guard:
            guard.setattr(prefill, "ordinary_prefill_device", lambda device: False)
            assert owner._select(1024, 22) is None
        with monkeypatch.context() as guard:
            guard.setattr(source, "prq2_group_size", 32)
            assert owner._select(1024, 22) is None
