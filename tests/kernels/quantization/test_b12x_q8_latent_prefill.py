# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real Q8 Plan/phase contracts with explicitly CPU-only publication services."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.quantization import modelopt_block_quant as consumer
from vllm.model_executor.layers.quantization import (
    modelopt_block_quant_prefill as support,
)


@pytest.fixture
def services(monkeypatch):
    import flashinfer.experimental.bolt.preparation as preparation
    import flashinfer.experimental.bolt.preparation.device as device
    from flashinfer.experimental.bolt.gemm import blockscaled as api
    from flashinfer.experimental.bolt.preparation.types import DeviceIdentity

    import vllm.model_executor.layers.quantization.modelopt_prq_prefill as policy

    s = NS(
        capturing=False,
        proof=True,
        resource=(48, 48, 0),
        bodies=[],
        sessions=[],
        prepared=[],
        phase_rows=[],
        primed=[],
        actual_phase=policy.pure_prefill_proven,
    )
    identity = DeviceIdentity(
        vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="gb10"
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: s.capturing)

    def proof(rows):
        s.phase_rows.append(rows)
        return s.proof

    monkeypatch.setattr(policy, "pure_prefill_proven", proof)
    monkeypatch.setattr(
        policy, "ordinary_prefill_device", lambda dev: s.resource == (48, 48, 0)
    )
    # The Q8 owner reads the device resource itself (ordinary 40 or 48 SMs).
    monkeypatch.setattr(policy, "prefill_device_resource", lambda dev: s.resource)
    monkeypatch.setattr(device, "detect_device", lambda dev: NS(identity=identity))

    class CPUSession:
        def __init__(self, **kw):
            assert kw["reclaim_programs"] is False and kw["compile_workers"] == 0
            self.state = "READY"
            self.plans = []
            self.owners = []
            s.sessions.append(self)

        def prepare(self, requests):
            for request in requests:
                plan = request.plan
                cfg = plan.contract.configure(
                    plan.query, device=identity, override=plan.override, search=False
                )
                assert cfg.default.to_dict() == dict(
                    mode="a16", tile_m=64, tile_n=128, tile_k=64, split_k=1
                )
                # Qualified packed Q8 SW32 atom18 role on 48 SMs
                # (FI test_q8_sw32_prefill.py).
                expected = {
                    "q8_b_smem_layout": "sw32_v1",
                    "private_q8_math_warps_v258": (1, 8, 1),
                }
                q = plan.query
                if q.num_tokens in (4096, 8192) and q.out_features == 1024:
                    expected["private_a16_n_fast_v185"] = True
                assert dict(plan.invocation) == expected

                def run(source, values, metadata, global_scale):
                    assert global_scale is None
                    s.primed.append((weakref.ref(source), id(values), id(metadata)))

                state = NS(run=run)
                call = request.prepare_call(state)
                call.invoke()
                self.owners.extend(call.owners)
                # Real scalar Plan slot; payload publication/body are CPU services.
                plan._install(NS(closed=False, scratch=(), state=state, programs=()))
                self.plans.append(plan)
                s.prepared.append(plan)

        def capture(self):
            return nullcontext()

        def close(self):
            self.state = "CLOSED"
            for plan in self.plans:
                plan._clear()

    monkeypatch.setattr(preparation, "PreparationSession", CPUSession)

    def mm(source, weight, **kw):
        s.bodies.append((id(weight), kw))
        return torch.empty((source.shape[0], weight.out_features), dtype=torch.bfloat16)

    monkeypatch.setattr(api, "mm", mm)
    monkeypatch.setattr(consumer, "get_b12x_blockscaled", lambda: api)
    return s, api


def layer_source(rows=8192, *, codec="q8_0", up=False):
    from flashinfer.experimental.bolt.gemm.blockscaled import BlockQuantLinearWeight

    n, k = (4096, 1024) if up else (1024, 4096)
    weight = BlockQuantLinearWeight(
        torch.empty((n, k), dtype=torch.uint8),
        torch.empty((k // 32, n, 2), dtype=torch.uint8),
        k,
        n,
        codec,
    )
    layer = NS(
        prefix="model.layers.85.mixer."
        + ("fc2_latent_proj" if up else "fc1_latent_proj"),
        b12x_block_weight=weight,
        b12x_block_plan=object(),
    )
    return layer, torch.empty((rows, k), dtype=torch.bfloat16)


def test_normal_apply_same_packed_bank_plan_and_warm_capture(services):
    s, api = services
    layer, x = layer_source()
    old = layer.b12x_block_plan
    method = object.__new__(consumer.ModelOptBlockQuantLinearMethod)
    result = method.apply(layer, x)
    (owner,) = layer._b12x_q8_prefill_owners.values()
    assert result.shape == (8192, 1024) and layer.b12x_block_plan is old
    assert owner.weight is layer.b12x_block_weight
    assert owner.plan.query.global_scale_kind == "none"
    assert owner.plan.query.q8_latent_gain is None and not owner.plan.query.q8_raw_copy
    assert s.primed[0][1:] == (id(owner.weight.values), id(owner.weight.metadata))
    assert s.bodies[-1] == (id(owner.weight), dict(plan=owner.plan))
    assert s.phase_rows[-1] == 8192
    s.capturing = True
    method.apply(layer, x)
    assert owner.captured and len(s.sessions) == 1
    assert tuple(layer._b12x_q8_prefill_owners.values()) == (owner,)
    support.close_q8_latent_prefill(layer)
    assert owner.closed and owner.plan.prepared is None
    assert layer.b12x_block_plan is old


# 1024-4096 rows and the Up shape now plan SW32 roles (test_b12x_q8_sw32_prefill.py).
@pytest.mark.parametrize("case", ["iq2", "bias", "mixed", "unknown", "green"])
def test_declines_keep_original_regime_and_normal_call(services, case):
    s, api = services
    layer, x = layer_source(codec="iq2_xs" if case == "iq2" else "q8_0")
    if case in ("mixed", "unknown"):
        s.proof = False
    if case == "green":
        s.resource = (48, 40, 1)
    bias = torch.ones(layer.b12x_block_weight.out_features) if case == "bias" else None
    method = object.__new__(consumer.ModelOptBlockQuantLinearMethod)
    method.apply(layer, x, bias=bias)
    assert not s.sessions and not hasattr(layer, "_b12x_q8_prefill_owners")
    assert s.bodies[-1][1] == dict(plan=layer.b12x_block_plan, bias=bias)


def test_cold_capture_and_stale_weight_or_prepared_slot_reject(services):
    s, api = services
    layer, x = layer_source()
    s.capturing = True
    with pytest.raises(RuntimeError, match="exact eager"):
        support.q8_latent_prefill_owner(layer, x, api)
    assert not s.sessions and not s.bodies
    s.capturing = False
    owner = support.q8_latent_prefill_owner(layer, x, api)
    layer.b12x_block_weight.metadata.add_(1)
    with pytest.raises(RuntimeError, match="owner changed"):
        owner.run(x, api)
    support.close_q8_latent_prefill(layer)
    layer, x = layer_source()
    owner = support.q8_latent_prefill_owner(layer, x, api)
    owner.plan._clear()
    with pytest.raises(RuntimeError, match="owner changed"):
        owner.run(x, api)
    support.close_q8_latent_prefill(layer)


def test_exact_host_partition_proof_is_not_a_rowcount_inference(services, monkeypatch):
    s, api = services
    import vllm.forward_context as context
    import vllm.model_executor.layers.quantization.modelopt_prq_prefill as policy
    from vllm.config import CUDAGraphMode
    from vllm.model_executor.layers.quantization.utils.phase_split import (
        host_token_partition,
    )

    proof = host_token_partition([4096, 4096], 8192, 8192, 1)
    current = NS(host_token_partition=proof, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(context, "get_forward_context", lambda: current)
    monkeypatch.setattr(policy, "pure_prefill_proven", s.actual_phase)
    layer, x = layer_source()
    assert support.q8_latent_prefill_owner(layer, x, api) is not None
    assert not s.actual_phase(1024)
    current.host_token_partition = host_token_partition([1, 8191], 8192, 8192, 1)
    assert support.q8_latent_prefill_owner(layer, x, api) is None
    assert len(s.sessions) == 1 and not s.bodies
    support.close_q8_latent_prefill(layer)
