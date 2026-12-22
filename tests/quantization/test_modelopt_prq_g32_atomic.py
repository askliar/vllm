"""CPU selection, capture and borrowed-owner contracts; native math is separate."""

from types import SimpleNamespace as NS

import pytest
import torch
from flashinfer.experimental.bolt._lib import prq2_calibrated_retained as retained
from vllm.model_executor.layers.quantization import modelopt_prq as prq
from vllm.model_executor.layers.quantization import modelopt_prq_prefill as prefill

RECIPE = "g32_local_h_fp32_unordered_v1"


@pytest.fixture
def role(monkeypatch):
    owner = prefill.PrqRoutedPrefill.__new__(prefill.PrqRoutedPrefill)
    owner.retained_g32_family = (320, 2048, 32)
    owner.runtime = NS(device=torch.device("cpu"), decode_capacity=0)
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    return owner


@pytest.mark.parametrize("family", [(320, 2048, 32), (512, 2304, 32)])
def test_selected_g32_atomic_recipe_and_keys(role, family):
    role.retained_g32_family = family
    assert role._retained_numerical_recipe(1024) == RECIPE
    assert role._retained_numerical_recipe(8192) is None
    assert role._retained_key(1024, None) == 1024
    assert role._retained_key(1024, RECIPE) == (1024, RECIPE)


@pytest.mark.parametrize(
    "bad", ["rows", "family", "resource", "deterministic", "old_api"]
)
def test_g32_atomic_selection_declines(role, monkeypatch, bad):
    rows = 1024
    if bad == "rows":
        rows = 2048
    if bad == "family":
        role.retained_g32_family = (384, 2304, 32)
    if bad == "resource":
        monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: False)
    if bad == "deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    if bad == "old_api":
        monkeypatch.delattr(retained, "G32_ATOMIC_API_CONTRACT")
    assert role._retained_numerical_recipe(rows) is None


def test_unknown_retained_recipe_rejected(role):
    with pytest.raises(ValueError, match="unknown"):
        role._retained_key(1024, "other")


@pytest.fixture
def prepared_role(role, monkeypatch):
    from vllm.model_executor.layers.quantization.utils import prq_caller_outputs

    scratch = tuple(torch.empty(1) for _ in range(10))
    scales = (torch.tensor(0.25), torch.tensor(0.5))
    experts = object()
    role.runtime.experts = experts
    role.runtime._scratch_current = lambda actual, **kw: actual is scratch
    role.calibration = NS(w13_input_scale=scales[0], w2_input_scale=scales[1])
    role._retained_executions = {}
    calls, owners = [], []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        retained,
        "scratch_specs",
        lambda *a, **kw: [(str(i), (1,), "float32") for i in range(10)],
    )
    monkeypatch.setattr(prq, "_workspace_views", lambda specs, device: scratch)
    monkeypatch.setattr(prq, "_workspace_lane_state", lambda: None)
    monkeypatch.setattr(prq, "_storage", lambda tensors: 7)
    out = torch.empty((1024, 1024), dtype=torch.bfloat16)
    monkeypatch.setattr(prq_caller_outputs, "routed_output", lambda runtime, x: out)

    def prepare(
        actual_experts,
        *,
        rows,
        scratch: tuple,
        input_scales,
        family,
        numerical_recipe=None,
    ):
        assert actual_experts is experts and input_scales == scales
        assert family == role.retained_g32_family
        state = NS(
            numerical_recipe=numerical_recipe,
            closed=False,
            scratch=scratch,
            experts=actual_experts,
        )

        def validate_binding(actual, **kwargs):
            assert actual is experts and kwargs["scratch"] is state.scratch
            if "numerical_recipe" in kwargs:
                assert kwargs["numerical_recipe"] == numerical_recipe
            else:
                assert numerical_recipe is None
            assert kwargs["rows"] == rows

        def run(x, ids, weights, *, out):
            assert not state.closed
            calls.append(("run", numerical_recipe))
            return out

        def close():
            state.closed = True
            calls.append(("close", numerical_recipe))

        state.validate_binding, state.run, state.close = validate_binding, run, close
        calls.append(("prepare", numerical_recipe))
        owners.append(state)
        return state

    monkeypatch.setattr(retained, "prepare", prepare)
    return role, scratch, calls, owners, out


def test_mode_toggle_selects_ordered_owner_without_retiring_atomic(
    prepared_role, monkeypatch
):
    role, scratch, calls, owners, out = prepared_role
    atomic = role._prepare_retained(1024)
    ordered = role._prepare_retained(1024, numerical_recipe=None)
    assert atomic is not ordered and atomic[1] is ordered[1] is scratch
    assert atomic[0].experts is ordered[0].experts
    assert set(role._retained_executions) == {1024, (1024, RECIPE)}
    x = torch.empty_like(out)
    ids = torch.zeros((1024, 22), dtype=torch.int32)
    coefficients = torch.ones((1024, 22))
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert role._run_retained(x, coefficients, ids, capturing=True) is out
    assert calls[-1] == ("run", None)
    assert not atomic[0].closed and not ordered[0].closed
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    assert role._run_retained(x, coefficients, ids, capturing=True) is out
    assert calls[-1] == ("run", RECIPE)
    assert len(owners) == 2 and not any(s.closed for s in owners)
    role._executions = {}
    role.close()
    assert all(s.closed for s in owners) and role._retained_executions == {}


def test_atomic_capture_requires_its_exact_warmed_key(prepared_role):
    role, _, calls, _, out = prepared_role
    role._prepare_retained(1024, numerical_recipe=None)
    x = torch.empty_like(out)
    with pytest.raises(RuntimeError, match="capture requires"):
        role._run_retained(
            x, torch.ones((1024, 22)), torch.zeros((1024, 22)), capturing=True
        )
    assert calls == [("prepare", None)]


def test_actual_warm_prepares_both_recipes_offclock_in_one_lane(
    prepared_role, monkeypatch
):
    role, scratch, calls, owners, out = prepared_role
    monkeypatch.setattr(prefill, "_PUBLIC_ROWS", (1024,))
    role._retained_selected = lambda rows, topk: True
    role.runtime._inputs = lambda rows, topk: (
        torch.empty_like(out),
        torch.ones((rows, topk)),
        torch.zeros((rows, topk), dtype=torch.int32),
    )
    role.warmup(22, 1024)
    assert calls == [
        ("prepare", RECIPE),
        ("run", RECIPE),
        ("prepare", None),
        ("run", None),
    ]
    assert owners[0].scratch is owners[1].scratch is scratch
    assert not any(s.closed for s in owners)


def test_stale_workspace_rebind_preserves_each_recipe(prepared_role, monkeypatch):
    role, _, calls, owners, _ = prepared_role
    role._prepare_retained(1024)
    role._prepare_retained(1024, numerical_recipe=None)
    role._executions = {}
    role.runtime._scratch_current = lambda *a, **kw: False
    rebound = []
    role._prepare_retained = lambda rows, *, numerical_recipe: rebound.append(
        (rows, numerical_recipe)
    )
    role.drop_stale()
    assert all(o.closed for o in owners)
    assert set(rebound) == {(1024, RECIPE), (1024, None)}
    assert role._retained_executions == {}
