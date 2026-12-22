"""CPU genuine loader selection/warm/fallback contract; native math is separate."""

from types import SimpleNamespace as NS
import copy
import pytest
import torch
from flashinfer.experimental.bolt._lib import prq2_calibrated_retained as retained
from vllm.model_executor.layers.quantization import modelopt_prq_prefill as prefill


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setenv("BOLT_PREFILL_RETAINED_G32", "1")
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: True)

    def make(family, layer):
        runtime = NS(
            device=torch.device("cpu"),
            staged_n_major_g32=True,
            hidden=1024,
            decode_capacity=0,
            experts=NS(
                plan=NS(geometry=NS(num_experts=family[0], intermediate_size=family[1]))
            ),
        )
        role = prefill.PrqRoutedPrefill.__new__(prefill.PrqRoutedPrefill)
        role.runtime = runtime
        role.calibration = None
        role.retained_g32_family = None
        role.retained_g32_middle_rows = ()
        role._retained_executions = {}
        monkeypatch.setattr(prefill, "make_routed_prefill", lambda *a, **k: role)
        result = prefill.make_retained_g32_prefill(
            runtime, f"model.layers.{layer}.mixer.experts", (object(), object())
        )
        return result, role

    return make


@pytest.mark.parametrize(
    "family,layer",
    [
        ((320, 2048, 32), 12),
        ((512, 2304, 32), 21),
        ((384, 2304, 32), 34),
        ((448, 2304, 32), 23),
    ],
)
def test_actual_loader_records_both_middle_capabilities(factory, family, layer):
    result, role = factory(family, layer)
    assert result is role and role.retained_g32_middle_rows == (2048, 4096)
    for rows in (1024, 2048, 4096, 8192):
        assert role._retained_geometry(rows, 22)
    for rows in (2048, 4096):
        assert role._retained_numerical_recipe(rows) is None
        assert role._retained_key(rows, None) == rows
    assert (
        role._select(4096, 22) is None
    )  # Generic fallback when middle is deliberately declined.


@pytest.mark.parametrize("family,layer", [((384, 2304, 32), 34), ((448, 2304, 32), 23)])
def test_new_middle_families_keep_ordinary_integer_keys(factory, family, layer):
    result, role = factory(family, layer)
    assert result is role and role.retained_g32_middle_rows == (2048, 4096)
    for m in (1024, 2048, 4096, 8192):
        assert role._retained_geometry(m, 22)
        assert role._retained_numerical_recipe(m) is None
        assert role._retained_key(m, None) == m


@pytest.mark.parametrize(
    "bad", ["old_api", "rows_none", "families_none", "cases_none", "unmeasured_case"]
)
def test_old_or_malformed_optional_api_keeps_staged_middle(factory, monkeypatch, bad):
    if bad == "old_api":
        monkeypatch.delattr(retained, "G32_MIDDLE_API_CONTRACT")
    elif bad == "rows_none":
        monkeypatch.setattr(retained, "G32_MIDDLE_ROWS", None)
    elif bad == "families_none":
        monkeypatch.setattr(retained, "G32_MIDDLE_FAMILIES", None)
    elif bad == "cases_none":
        monkeypatch.setattr(retained, "G32_MIDDLE_CASES", None)
    else:
        monkeypatch.setattr(retained, "G32_MIDDLE_CASES", (((384, 2304, 32), 2048),))
    result, role = factory((320, 2048, 32), 12)
    assert result is role and role.retained_g32_middle_rows == ()
    assert role._retained_geometry(1024, 22) and role._retained_geometry(8192, 22)
    assert not role._retained_geometry(2048, 22) and not role._retained_geometry(
        4096, 22
    )


def test_wrong_layer_or_reduced_resource_declines(factory, monkeypatch):
    result, _ = factory((320, 2048, 32), 21)
    assert result is None
    monkeypatch.setattr(prefill, "ordinary_prefill_device", lambda device: False)
    result, _ = factory((320, 2048, 32), 12)
    assert result is None


@pytest.mark.parametrize(
    "family,layer",
    [
        ((320, 2048, 32), 12),
        ((512, 2304, 32), 21),
        ((384, 2304, 32), 34),
        ((448, 2304, 32), 23),
    ],
)
def test_actual_warm_order_includes_middle_and_both_one_k_modes(
    factory, monkeypatch, family, layer
):
    _, role = factory(family, layer)
    events = []
    role._retained_selected = lambda rows, topk: role._retained_geometry(rows, topk)
    role.runtime._inputs = lambda rows, topk: (NS(shape=(rows, 1024)), None, None)
    role._run_retained = lambda x, *a, **kw: events.append(
        (x.shape[0], kw.get("numerical_recipe", "auto"))
    )
    role.warmup(22, 8192)
    expected = [(8192, "auto"), (4096, "auto"), (2048, "auto"), (1024, "auto")]
    if family in ((320, 2048, 32), (512, 2304, 32)):
        assert role._retained_numerical_recipe(1024) == prefill._G32_LOCAL_ATOMIC_RECIPE
        expected.append((1024, None))
    else:
        assert role._retained_numerical_recipe(1024) is None
    assert events == expected


def test_generic_whole_counterfactual_clone_is_borrowed_and_does_not_change_public(
    factory,
):
    _, role = factory((320, 2048, 32), 12)
    role._retained_selected = lambda rows, topk: role._retained_geometry(rows, topk)
    reference = copy.copy(role)
    reference._retained_selected = lambda rows, topk: False
    assert (
        reference.runtime is role.runtime
        and reference._retained_executions is role._retained_executions
    )
    assert role._retained_selected(4096, 22) and not reference._retained_selected(
        4096, 22
    )
    assert reference._select(4096, 22) is None
